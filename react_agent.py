"""LangChain's agent loop with a plan-only phase and application evidence checks."""
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import threading
from typing import Annotated, Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelResponse, after_model, before_model, wrap_model_call, wrap_tool_call
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from agent import Intent, IntentError, ModelBudgetExceeded, ModelError, Reply, ToolTrace, public_data_error
from agent_tools import (CASE_CHECK, FINISH, MY_WAYBILLS, PLAN, ROUTE, SECTION_READ, SUPPORT_SEARCH, WAYBILL,
                         WIKI_INDEX, WIKI_LOOKUP, ReportDraft, ReportReview, RequestTools, ToolState,
                         requests_sales)
from data_tool.sales import SourceCapabilityError
from rag_tool.models import RAGSetupError
from session import render_trace, safe_tool_arguments
import tool_results as receipts


ERROR_VALIDATOR = receipts.validator(receipts.ERROR_FEEDBACK)
REPORT_FEEDBACK_VALIDATOR = receipts.validator(receipts.REPORT_FEEDBACK)
SUPPORT_EVIDENCE_TOOLS = {MY_WAYBILLS, WAYBILL, SUPPORT_SEARCH, SECTION_READ, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK}
UNSENT_DRAFT = "（未发布候选内容不参与后续作答。）"


def reported_usage(response: object) -> tuple[int | None, int]:
    """Return (budget tokens, cache-read tokens) from the proxy's Messages usage."""
    usage = getattr(response, "usage", None)
    counts = (getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
              getattr(usage, "cache_creation_input_tokens", None), getattr(usage, "cache_read_input_tokens", None))
    if any(type(value) is not int or value < 0 for value in counts[:2]):
        return None, 0
    if any(value is not None and (type(value) is not int or value < 0) for value in counts[2:]):
        return None, 0
    # The Messages counters for uncached input, cache writes and cache reads are disjoint.
    return sum(value for value in counts[:3] if value is not None), counts[3] or 0


@dataclass(frozen=True)
class MeteredReview:
    review: ReportReview | None
    tokens: int | None
    cache_read_tokens: int = 0


class MessagesModel(BaseChatModel):
    """Translate LangChain messages at the already authorized local proxy boundary."""

    request_model: Callable[[str, list[dict], list[dict]], object]
    decode_calls: Callable[[list], list[tuple[str, str, dict]]]
    definitions: dict[str, dict]

    @property
    def _llm_type(self) -> str:
        return "local-messages-proxy"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tool_definitions=[self.definitions[tool.name] for tool in tools], **kwargs)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system = "\n".join(message.text for message in messages if isinstance(message, SystemMessage))
        wire: list[dict] = []
        for message in messages:
            if isinstance(message, SystemMessage):
                continue
            if isinstance(message, ToolMessage):
                result = {"type": "tool_result", "tool_use_id": message.tool_call_id,
                          "content": message.content, "is_error": message.status == "error"}
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(result)
                else:
                    wire.append({"role": "user", "content": [result]})
            elif isinstance(message, AIMessage):
                wire.append({"role": "assistant", "content": message.additional_kwargs["wire_content"]})
            elif isinstance(message, HumanMessage):
                content = message.content
                if isinstance(content, str) and '"_customer"' in content:
                    try:
                        payload = json.loads(content)
                    except ValueError:
                        payload = None
                    if isinstance(payload, dict) and "_customer" in payload:
                        payload.pop("_customer")
                        content = json.dumps(payload, ensure_ascii=False)
                wire.append({"role": "user", "content": content})
            else:
                raise ModelError("代理收到不支持的消息类型。")
        result = self.request_model(system, wire, kwargs.get("tool_definitions", []))
        tokens, cache_reads = reported_usage(result)
        usage = {"reported_tokens": tokens, "reported_cache_reads": cache_reads}
        try:
            stop_reason, content = getattr(result, "stop_reason", None), getattr(result, "content", None)
            if stop_reason not in ("end_turn", "tool_use") or not isinstance(content, list):
                raise ModelError("模型未返回完整回复，本轮没有新的工具被执行。", True)
            calls = self.decode_calls(content) if stop_reason == "tool_use" else []
            text = "\n".join(block.text for block in content if getattr(block, "type", None) == "text").strip()
            # Preserve the wire form, but keep token accounting local to graph state.
            wire_content = [block.model_dump(mode="json", exclude_none=True) if hasattr(block, "model_dump")
                            else vars(block).copy() for block in content]
            message = AIMessage(content=text, additional_kwargs={"wire_content": wire_content, **usage},
                                tool_calls=[{"name": name, "id": call_id, "args": args}
                                            for name, call_id, args in calls])
        except ModelError as exc:
            # Malformed responses still consumed tokens; save the receipt, not their tool requests.
            text = "模型未返回可执行结果。"
            message = AIMessage(content=text, additional_kwargs={
                "wire_content": [{"type": "text", "text": text}], **usage,
                "response_error": str(exc), "error_status": "error",
            })
        return ChatResult(generations=[ChatGeneration(message=message)])


@dataclass(frozen=True)
class Ledger:
    version: int = 0
    value: ToolState = field(default_factory=ToolState)


def latest_ledger(left: Ledger, right: Ledger) -> Ledger:
    # ToolNode may commit both results from the independent lookup batch in one step.
    return right if right.version >= left.version else left


class ReActState(AgentState):
    ledger: Annotated[Ledger, latest_ledger]
    turn: int
    reviews: int
    report_reviews: int
    model_tokens: int
    cache_read_tokens: int
    model_token_limit: int
    rejected_scope: frozenset[str]
    unconfirmed_scope: frozenset[str]
    verified_scope: frozenset[str]
    direct_repair: str | None
    published_direct_replies: dict[str, str]
    published_evidence: frozenset[str]
    published_continuation: Intent | None
    reply: Reply | None
    approved_calls: frozenset[str]
    requires_approval: bool


def reviewed_reply(reply: Reply, review: ReportReview) -> Reply:
    if reply.status == "complete" and review.answer_complete is False:
        return Reply("partial", reply.text)
    return reply


def run_react(
    *,
    question: str,
    system: str,
    initial_message: str,
    request_model: Callable[[str, list[dict], list[dict]], object],
    decode_calls: Callable[[list], list[tuple[str, str, dict]]],
    review_report: Callable[[ReportDraft], MeteredReview],
    tools: RequestTools,
    trace_tools: ToolTrace,
    max_rounds: int,
    model_token_limit: int,
    checkpoint: BaseCheckpointSaver | None = None,
    session_id: str | None = None,
    resume: bool = False,
    decision: bool | None = None,
    requires_approval: bool = False,
    legacy_resume: bool = False,
    trace_history: bool = False,
    on_continuation: Callable[[Intent | None], None] | None = None,
) -> Reply:
    def error_message(call, reason: str, *, failed: bool = False) -> ToolMessage:
        content = receipts.validated_json(ERROR_VALIDATOR, {
            "status": "error" if failed else "not_executed", "reason": reason or "工具未能完成调用。",
        })
        return ToolMessage(content, name=call["name"], tool_call_id=call["id"], status="error")

    def unfinished_case(ledger: ToolState) -> str:
        if tools.awaiting_case_selection(ledger) and ledger.support_list_evidence is None:
            return "本轮未能列出你名下的运单，尚未核查。请重试，或提供要核查的运单号。"
        return "个案尚未完成核查或审核，暂不出具结论或赔付金额。建议由人工继续核查。"

    def fallback_evidence(state: ReActState, ledger: ToolState):
        key = ledger.latest
        if key is None:
            return None, "未取得可用于回答的证据。可以缩小查询范围，或用 /retry 重试。"
        if key in state["rejected_scope"]:
            return None, "已查询的数据范围未通过报告核对，未用其他范围的数字作答。"
        report = ledger.evidence[key]
        try:
            tools.validate_evidence({key: report}, ledger=ledger)
        except ValueError:
            return None, "此前依据已失效，需重新查证；未发布旧内容。"
        if key in state.get("unconfirmed_scope", ()) or key not in state.get("verified_scope", ()):
            return None, "尚未确认查询范围是否符合原问，未发布这些结果。"
        return report, ""

    def fallback(state: ReActState, ledger: ToolState) -> Reply:
        if tools.is_case_request(ledger):
            return Reply("needs_input", unfinished_case(ledger))
        report, reason = fallback_evidence(state, ledger)
        if report is None:
            if ledger.latest is None:
                raise IntentError(reason)
            return Reply("needs_input", reason)
        status = "partial" if report.status == "complete" else report.status
        return Reply(status, "模型未完成报告。以下仅为范围已经核验的结果，并非完整报告。\n" + report.render())

    def stopped(state: ReActState, ledger: ToolState, status: str, reason: str) -> Reply:
        if tools.is_case_request(ledger):
            return Reply(status, reason + " " + unfinished_case(ledger))
        if ledger.latest is None:
            return Reply(status, reason)
        report, gap = fallback_evidence(state, ledger)
        if report is None:
            return Reply(status, reason + " " + gap)
        return Reply(status, reason + "\n\n中断前已核验（不是完整报告）：\n" + report.render())

    def stop_for_tokens(state: ReActState, ledger: ToolState, used: int | None) -> Reply:
        if used is None:
            return stopped(state, ledger, "error", "代理未返回可用的 token 用量，本次未完成。")
        return stopped(state, ledger, "budget_exhausted",
                       f"已达到模型 token 上限（{used:,} / {state['model_token_limit']:,}），本轮已结束。")

    def reserves_report_review(ledger: ToolState) -> bool:
        return tools.is_case_request(ledger) or ledger.request_intent in ("waybill", "support_info")

    def offered_tools(state: ReActState) -> set[str]:
        ledger = state["ledger"].value
        allowed = tools.available(ledger)
        if reserves_report_review(ledger) and state["turn"] + state["reviews"] >= max_rounds - 1:
            return allowed & {FINISH}
        return allowed

    @before_model(state_schema=ReActState, can_jump_to=["end"])
    def budget(state: ReActState, runtime):
        if state["reply"] is not None:
            return {"jump_to": "end"}
        if state["model_tokens"] >= state["model_token_limit"]:
            return {"reply": stop_for_tokens(state, state["ledger"].value, state["model_tokens"]), "jump_to": "end"}
        used_rounds = state["turn"] + state["reviews"]
        ledger = state["ledger"].value
        if used_rounds >= max_rounds:
            reply = stopped(state, ledger, "budget_exhausted",
                            f"已达到模型轮次上限（{used_rounds} / {max_rounds}），本轮已结束。")
            return {"reply": reply, "jump_to": "end"}
        if reserves_report_review(ledger) and (used_rounds >= max_rounds - 1
                or (used_rounds == max_rounds - 2 and FINISH not in tools.available(ledger))):
            reply = stopped(state, ledger, "budget_exhausted", "剩余预算不足以提交并审核有效报告。")
            return {"reply": reply, "jump_to": "end"}
        return {"turn": state["turn"] + 1}

    def user_request(message) -> dict:
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            try:
                payload = json.loads(message.content)
            except ValueError:
                return {}
            if isinstance(payload, dict) and isinstance(payload.get("question"), str):
                return payload
        return {}

    def model_messages(messages, state: ReActState):
        """Project history onto the model wire without changing the graph's saved messages."""
        ledger = state["ledger"].value
        start = next((i for i in range(len(messages) - 1, -1, -1) if user_request(messages[i])), 0)
        latest_route = next((i for i in range(len(messages) - 1, start, -1)
                             if isinstance(messages[i], ToolMessage) and messages[i].name == ROUTE
                             and messages[i].status != "error"), None)
        current_checks: dict[str, bool] = {}

        def valid_current_evidence(key: str) -> bool:
            if key not in current_checks:
                report = ledger.evidence.get(key)
                valid = (report is not None and key not in ledger.invalid_evidence
                         and key not in state["rejected_scope"])
                if valid and tools.is_case_request(ledger) and (policy := report.wiki_policy or report.wiki_index):
                    valid = policy["as_of"] == str(tools.case_policy_day)
                if valid and report.domain == "support":
                    try:
                        tools.validate_evidence({key: report}, ledger=ledger)
                    except ValueError:
                        valid = False
                current_checks[key] = valid
            return current_checks[key]

        result = []
        for i, message in enumerate(messages):
            current = i >= start
            if isinstance(message, AIMessage):
                # The Messages adapter sends wire_content, not AIMessage.text or .tool_calls.
                wire = []
                for call in message.tool_calls:
                    name, args = call["name"], call["args"]
                    if not current and name in SUPPORT_EVIDENCE_TOOLS | {PLAN, ROUTE}:
                        args = {}
                    elif name in (FINISH, CASE_CHECK):
                        args = safe_tool_arguments(name, args)
                    wire.append({"type": "tool_use", "id": call["id"], "name": name, "input": args})
                approved = state.get("published_direct_replies", {}).get(message.id)
                if approved is not None or not wire:
                    wire.insert(0, {"type": "text", "text": approved or UNSENT_DRAFT})
                message = message.model_copy(update={"additional_kwargs": {**message.additional_kwargs,
                                                                           "wire_content": wire}})
            elif isinstance(message, ToolMessage):
                payload = json.loads(message.content)
                key = payload.get("evidence_id")
                if not current:
                    stale = key is not None or message.name in SUPPORT_EVIDENCE_TOOLS | {FINISH, ROUTE}
                else:
                    stale = (key is not None and not valid_current_evidence(key)) or (
                        message.name == ROUTE and message.status != "error" and i != latest_route)
                if stale:
                    reason = "该个案依据已被替换，请用当前计划和核查日的新回执。" if current and tools.is_case_request(
                        ledger) else "该回执不能作为本轮依据，请重新查证。"
                    message = message.model_copy(update={"status": "error", "content": receipts.validated_json(
                        ERROR_VALIDATOR, {"status": "not_executed", "reason": reason})})
            elif isinstance(message, HumanMessage) and not current and not user_request(message):
                # Internal feedback can refer to drafts and receipts that were never published.
                message = message.model_copy(update={"content": "（上一轮的内部反馈已省略。）"})
            result.append(message)
        return result

    @wrap_model_call(state_schema=ReActState)
    def stage(request, handler):
        allowed = offered_tools(request.state)
        offered = [tool for tool in request.tools if tool.name in allowed]
        try:
            return handler(request.override(tools=offered, messages=model_messages(request.messages, request.state)))
        except ModelError as exc:
            # A handled failure completes this turn even before its first evidence receipt.
            status = "budget_exhausted" if isinstance(exc, ModelBudgetExceeded) else "error"
            text = "模型调用未完成。"
            return ModelResponse(result=[AIMessage(content=text, additional_kwargs={
                "wire_content": [{"type": "text", "text": text}],
                "response_error": str(exc), "error_status": status,
            })])

    # One worker per request serializes the independent lookups within their model round.
    # Each successful call publishes a new ledger snapshot to the agent state.
    revision = 0
    batch_key: tuple[int, frozenset[str]] | None = None
    resumed_batch: tuple[int, frozenset[str]] | None = None
    resumed_ledger: Ledger | None = None
    resumed_approval: dict | None = None
    batch_terminated = False
    tool_lock = threading.Lock()

    def review_direct_reply(state: ReActState, reply: Reply, intent: str) -> dict:
        versioned_ledger = state["ledger"]
        ledger = versioned_ledger.value
        used_rounds = state["turn"] + state["reviews"]
        update = {"jump_to": "end"}
        if used_rounds >= max_rounds:
            return {**update, "reply": stopped(state, ledger, "budget_exhausted", "没有剩余轮次审核直接答复。")}
        update["reviews"] = state["reviews"] + 1
        try:
            audited = review_report(ReportDraft(reply, {}))
        except ModelBudgetExceeded as exc:
            return {**update, "reply": stopped(state, ledger, "budget_exhausted", str(exc))}
        except ModelError as exc:
            return {**update, "reply": stopped(state, ledger, "error", f"答复审核失败：{exc}")}
        used = state["model_tokens"] + (audited.tokens or 0)
        update["model_tokens"] = used
        update["cache_read_tokens"] = state.get("cache_read_tokens", 0) + audited.cache_read_tokens
        if audited.tokens is None or used >= state["model_token_limit"]:
            return {**update, "reply": stop_for_tokens(state, ledger, None if audited.tokens is None else used)}
        review = audited.review
        if review is None:
            return {**update, "reply": Reply("error", "答复审核未返回有效结果，未发布。")}
        message = state["messages"][-1]
        if review.approved and review.scope_matches:
            published = reviewed_reply(reply, review)
            return {**update, "reply": published, "published_direct_replies": {
                **state.get("published_direct_replies", {}), message.id: published.text,
            }}
        if state.get("direct_repair") is not None or used_rounds + 2 >= max_rounds:
            return {**update, "reply": Reply("needs_input", "候选答复未通过审核，未发布。可重新提问。")}
        if ledger.request_intent is not None:
            # A rejected direct route is tentative. Reopen tool selection, not the underlying request.
            original = next((payload for item in reversed(state["messages"]) if (payload := user_request(item))), {})
            update["ledger"] = Ledger(versioned_ledger.version + 1, replace(
                ledger, request_intent=None, pending_case=original.get("pending_case")))
        issue = review.issue.strip().replace(message.text.strip(), "（候选正文已省略）")
        feedback = "直接答复未通过审核。请按原问修正，或使用本轮可用工具取得所需依据后再作答。"
        if issue:
            feedback += f"审核反馈：{issue}"
        return {**update, "direct_repair": intent, "messages": [HumanMessage(feedback)], "jump_to": "model"}

    def safe_actions(actions: dict[str, dict]) -> dict[str, dict]:
        return {name: deepcopy(safe_tool_arguments(name, args)) for name, args in actions.items()}

    def dispatch(state: ReActState):
        message = state["messages"][-1]
        ledger = state["ledger"].value
        if not message.tool_calls:
            text = message.text.strip()
            instruction = "请依据本轮回执和当前可用工具选择下一步：继续执行、调整计划，或说明缺口。"
            if tools.support is not None:
                intent = ledger.request_intent
                if intent is None:
                    intent = state.get("direct_repair")
                if intent is None:
                    instruction = "请先调用 route_request，用结构化字段声明本轮意图。"
                elif intent in ("general", "unmatched_business", "clarify"):
                    if not text:
                        if state.get("direct_repair") is not None:
                            return {"reply": Reply("needs_input", "未取得可发布的答复，可重新提问。"), "jump_to": "end"}
                        return {"reply": Reply("error", "模型未生成可用答复。可直接提问，或用 /retry 重试。"),
                                "jump_to": "end"}
                    if intent == "unmatched_business":
                        reply = Reply("draft", "本轮未匹配到已登记的业务规则。以下仅为待审核草案，未登记、未执行。\n\n" + text)
                    else:
                        reply = Reply("complete" if intent == "general" else "needs_input", text)
                    return review_direct_reply(state, reply, intent)
                elif prerequisite := tools.pending_prerequisite(ledger):
                    instruction = prerequisite["detail"] + " 路由回执不是查证结果；不要把未核实的内容作为答复。"
            else:
                if not text and not (ledger.planned_tools and ledger.latest is None):
                    if state.get("direct_repair") is not None and ledger.latest is None:
                        return {"reply": Reply("needs_input", "未取得可发布的答复，可重新提问。"), "jump_to": "end"}
                    return {"reply": fallback(state, ledger), "jump_to": "end"}
                used_tools = False
                for item in reversed(state["messages"]):
                    if user_request(item):
                        break
                    if isinstance(item, ToolMessage):
                        used_tools = True
                        break
                if text and not used_tools:
                    return review_direct_reply(state, Reply("complete", text), "general")
            if ledger.latest is None and ledger.planned_tools:
                instruction = "计划已展示，无需确认，请继续执行查证。"
            previous = state["messages"][-2]
            if isinstance(previous, HumanMessage) and previous.content == instruction:
                if ledger.latest is not None or tools.is_case_request(ledger):
                    reply = fallback(state, ledger)
                else:
                    reply = Reply("needs_input", "本轮未取得可核验证据。请补充查询条件或重新提问。")
                return {"reply": reply, "jump_to": "end"}
            return {"messages": [HumanMessage(instruction)], "jump_to": "model"}

        batch = [(call["name"], call["args"]) for call in message.tool_calls]
        # Preserve same-name calls for preflight and tracing. Approval still only accepts a single protected read.
        actions = {name: args for name, args in batch if name != PLAN}
        traced = {}
        for index, (name, args) in enumerate(batch, 1):
            if name != PLAN:
                label = name if name not in traced else f"{name}[{index}]"
                traced[label] = safe_tool_arguments(name, args)
        tools.state = deepcopy(ledger)
        needs_approval = state["requires_approval"] and requests_sales(actions)
        try:
            tools.prepare_batch(batch)
            if {name for name, _ in batch} - offered_tools(state):
                raise ValueError("本轮工具未开放，或已进入只允许提交报告的收尾轮。")
            scope = tools.approval_scope(actions) if needs_approval else None
        except SourceCapabilityError as exc:
            # The daily contract failed before approval or any sales read. Return the same typed gap as the tool.
            trace_tools(state["turn"], traced, True)
            result = tools.record_daily_failure(exc)
            call, = message.tool_calls
            feedback = ToolMessage(json.dumps(result, ensure_ascii=False, allow_nan=False),
                                   name=call["name"], tool_call_id=call["id"])
            return {"messages": [feedback], "ledger": Ledger(state["ledger"].version + 1, deepcopy(tools.state)),
                    "jump_to": "model"}
        except ValueError as exc:
            if actions:
                trace_tools(state["turn"], traced, True)
            feedback = [error_message(call, public_data_error(tools.data, exc)) for call in message.tool_calls]
            return {"messages": feedback, "jump_to": "model"}
        pause = {"question": question, "calls": actions, "turn": state["turn"]}
        if (resumed_approval is not None and resumed_approval["turn"] == state["turn"]
                and resumed_approval.get("scope") != scope):
            raise IntentError("待批的查数范围已变化，原审批不再有效。请用 /new 重新提问。")
        # Re-enter an existing interrupt even if this exact batch is exempt under the current policy.
        if needs_approval or pause == resumed_approval:
            if scope is not None:
                pause["scope"] = scope
            decision = interrupt(pause)
            if decision is not True:
                feedback = [error_message(call, "用户拒绝执行该批工具。") for call in message.tool_calls]
                return {"messages": feedback, "reply": Reply("cancelled", "已拒绝本次工具执行，未读取该批业务数据。"),
                        "jump_to": "end"}
        if actions:
            trace_tools(state["turn"], traced, False)
        return {"approved_calls": frozenset(call["id"] for call in message.tool_calls)}

    @after_model(state_schema=ReActState, can_jump_to=["model", "end"])
    def preflight(state: ReActState, runtime):
        message = state["messages"][-1]
        ledger = state["ledger"].value
        # The model message is durable before approval; replay recomputes this charge until the node commits it.
        charged = message.additional_kwargs.get("reported_tokens", 0)
        used = state["model_tokens"] + (charged or 0)
        usage = {"model_tokens": used, "cache_read_tokens": (
            state.get("cache_read_tokens", 0) + message.additional_kwargs.get("reported_cache_reads", 0)
        )}
        if problem := message.additional_kwargs.get("response_error"):
            status = message.additional_kwargs["error_status"]
            reason = (f"模型调用异常，本次未完成：{problem} 可直接提问，或用 /retry 重试。"
                      if status == "error" else problem)
            return {**usage, "reply": stopped(state, ledger, status, reason), "jump_to": "end"}
        if charged is None or used >= state["model_token_limit"]:
            reply = stop_for_tokens(state, ledger, used if charged is not None else None)
            return {**usage, "reply": reply, "jump_to": "end", "messages": [
                error_message(call, "无法继续本轮模型调用，未执行此工具。") for call in message.tool_calls
            ]}
        return {**usage, **dispatch({**state, **usage})}

    def execute_approved(request):
        nonlocal revision, batch_key, batch_terminated
        call = request.tool_call
        state = request.state
        approved = state["approved_calls"]
        if call["id"] not in approved:
            return error_message(call, "没有已保存的批次校验结果，未执行工具。")
        key = (state["turn"], approved)
        if batch_key != key:
            ledger = state["ledger"]
            if key == resumed_batch and resumed_ledger is not None:
                ledger = latest_ledger(ledger, resumed_ledger)
            tools.state = deepcopy(ledger.value)
            revision = ledger.version
            batch_key = key
            batch_terminated = False
        if batch_terminated:
            return error_message(call, "本批已结束，未执行此工具。")
        update = {}
        try:
            result = tools.invoke(call["name"], call["args"])
            if isinstance(result, ReportDraft):
                published = False
                state = request.state
                if state["rejected_scope"].intersection(result.evidence):
                    raise ValueError("报告引用了已判定不符合原问的数据；请按原范围重新取数。")
                used_rounds = state["turn"] + state["reviews"]
                if used_rounds >= max_rounds:
                    update["reply"] = stopped(state, tools.state, "budget_exhausted",
                                              f"已达到模型轮次上限（{used_rounds} / {max_rounds}），未执行报告审核。")
                else:
                    update["reviews"] = state["reviews"] + 1
                    update["report_reviews"] = state.get("report_reviews", 0) + 1
                    try:
                        audited = review_report(result)
                    except ModelBudgetExceeded as exc:
                        update["reply"] = stopped(state, tools.state, "budget_exhausted", str(exc))
                    except ModelError as exc:
                        update["reply"] = stopped(state, tools.state, "error", f"报告审核异常，本次未完成：{exc}")
                    else:
                        used = state["model_tokens"] + (audited.tokens or 0)
                        update["model_tokens"] = used
                        update["cache_read_tokens"] = state.get("cache_read_tokens", 0) + audited.cache_read_tokens
                        review = audited.review
                        pending = frozenset(state.get("unconfirmed_scope", ()))
                        verified = frozenset(state.get("verified_scope", ()))
                        if review is not None and not review.scope_matches:
                            # A new negative verdict revokes any prior fallback permission, even at the budget limit.
                            update["unconfirmed_scope"] = pending.union(result.evidence)
                            update["verified_scope"] = verified.difference(result.evidence)
                            mismatched = {conflict.evidence_id for conflict in review.scope_conflicts}
                            if mismatched and mismatched <= result.evidence.keys():
                                update["rejected_scope"] = state["rejected_scope"].union(mismatched)
                        if audited.tokens is None:
                            update["reply"] = stop_for_tokens({**state, **update}, tools.state, None)
                        elif review is None:
                            update["reply"] = stopped(state, tools.state, "error", "报告审核未返回有效结果，本次未完成。")
                        elif used >= state["model_token_limit"]:
                            update["reply"] = stop_for_tokens({**state, **update}, tools.state, used)
                        else:
                            if review.scope_matches:
                                update["unconfirmed_scope"] = pending.difference(result.evidence)
                                # A report-level verdict over several receipts does not authorize a raw subset.
                                if len(result.evidence) == 1:
                                    update["verified_scope"] = verified.union(result.evidence)
                            if review.approved and review.scope_matches:
                                tools.validate_draft(result)
                                reply = reviewed_reply(result.reply, review)
                                tools.remember_case_selection(reply, draft=result)
                                continuations = [report.continuation for report in result.evidence.values()
                                                 if report.continuation is not None]
                                if continuations and all(intent == continuations[0] for intent in continuations):
                                    update["published_continuation"] = continuations[0]
                                update["published_evidence"] = frozenset(result.evidence)
                                update["reply"] = reply
                                published = True
                            elif update["report_reviews"] >= 2:
                                update["reply"] = fallback({**state, **update}, tools.state)
                            else:
                                raise ValueError(review.issue or "报告未通过范围或证据审核，请修正后再提交。")
                result = {"status": "report_reviewed" if published else "report_not_published"}
            elif call["name"] in (WAYBILL, MY_WAYBILLS) and result["status"] == "needs_input":
                clarification = tools.state.evidence[result["evidence_id"]]
                if not clarification.facts:
                    update["reply"] = Reply("needs_input", clarification.render())
            content = (receipts.validated_json(REPORT_FEEDBACK_VALIDATOR, result) if call["name"] == FINISH
                       else json.dumps(result, ensure_ascii=False, allow_nan=False))
            message = ToolMessage(content, name=call["name"], tool_call_id=call["id"])
        except (IntentError, ValueError) as exc:
            message = error_message(call, public_data_error(tools.data, exc))
        except GraphBubbleUp:
            raise
        except Exception as exc:
            detail = (str(exc) if isinstance(exc, (receipts.ToolResultError, RAGSetupError))
                      else f"执行异常（{type(exc).__name__}）。")
            reason = f"工具 {call['name']}：{detail} 本次未完成。"
            update["reply"] = stopped(state, tools.state, "error", reason)
            message = error_message(call, reason, failed=True)
        batch_terminated = update.get("reply") is not None
        revision += 1
        update.update(messages=[message], ledger=Ledger(revision, deepcopy(tools.state)))
        return Command(update=update)

    @wrap_tool_call(state_schema=ReActState)
    def execute(request, _handler):
        # On a resumed tools node the preflight closure may never have been run in this process.
        with tool_lock:
            return execute_approved(request)

    model = MessagesModel(request_model=request_model, decode_calls=decode_calls,
                          definitions={item["name"]: item for item in tools.definitions()})
    agent = create_agent(model, tools=list(tools.tools.values()), system_prompt=system, checkpointer=checkpoint,
                         middleware=[budget, stage, preflight, execute], state_schema=ReActState)
    config = {"max_concurrency": 1, "recursion_limit": max_rounds * 4 + 4}
    if checkpoint is not None:
        config["configurable"] = {"thread_id": session_id}
    if trace_history:
        return render_trace(agent.get_state_history(config), question)

    def approval_reply(pause: dict) -> Reply:
        actions = safe_actions(pause["calls"])
        details = {"calls": actions, "scope": pause["scope"]} if "scope" in pause else actions
        displayed = json.dumps(details, ensure_ascii=False, indent=2)
        return Reply("awaiting_approval", f"待审批的读取操作：\n{displayed}\n请用 /approve 批准，/deny 拒绝，或 /quit 保留待批状态。")

    if resume:
        saved = agent.get_state(config)
        if saved.next or saved.interrupts:
            if legacy_resume:
                raise IntentError("旧工具版本的未完成请求无法安全续跑，请用 /new 重新提问。")
            if "model_tokens" in saved.values and "cache_read_tokens" not in saved.values:
                raise IntentError("旧请求的用量未区分缓存读取，无法按新预算续跑，请用 /new 重新提问。")
        if saved.interrupts and decision is None:
            return approval_reply(saved.interrupts[0].value)
        if decision is not None and not saved.interrupts:
            raise IntentError("此会话没有待审批操作。")
        if saved.interrupts:
            resumed_approval = saved.interrupts[0].value
        if not saved.next and not saved.interrupts:
            return Reply("complete", "会话已恢复，可以继续提问。")
        if "tools" in saved.next:
            # Include completed sibling writes only when resuming an already approved tool batch.
            resumed_batch = (saved.values["turn"], saved.values["approved_calls"])
            resumed_ledger = saved.values["ledger"]
        input_state = Command(resume=decision) if decision is not None else None
    else:
        version = 0
        previous_fiscal = None
        pending_case = None
        published_direct_replies = {}
        if checkpoint is not None:
            saved = agent.get_state(config)
            if saved.next:
                raise IntentError("该会话有未完成的执行，请先 /resume。")
            published_direct_replies = saved.values.get("published_direct_replies", {})
            if old_ledger := saved.values.get("ledger"):
                version = old_ledger.version + 1
                old = old_ledger.value
                reply = saved.values.get("reply")
                if reply is not None and reply.status == "needs_input":
                    scoped = saved.values.get("verified_scope", frozenset()) | saved.values.get("published_evidence", frozenset())
                    if old.latest in scoped and old.fiscal_pending and old.fiscal_pending.get("evidence_id") == old.latest:
                        previous_fiscal = old.fiscal_pending
                    pending_case = tools.resume_case_selection(old)
        if pending_case is not None:
            payload = json.loads(initial_message)
            payload["pending_case"] = pending_case
            initial_message = json.dumps(payload, ensure_ascii=False)
        input_state = {"messages": [HumanMessage(initial_message)],
                       "ledger": Ledger(version, ToolState(fiscal_pending=previous_fiscal, pending_case=pending_case)), "turn": 0,
                       "reviews": 0, "report_reviews": 0, "model_tokens": 0, "cache_read_tokens": 0,
                       "model_token_limit": model_token_limit, "rejected_scope": frozenset(), "unconfirmed_scope": frozenset(),
                       "verified_scope": frozenset(), "direct_repair": None, "published_direct_replies": published_direct_replies,
                       "published_evidence": frozenset(), "published_continuation": None, "reply": None, "approved_calls": frozenset(),
                       "requires_approval": requires_approval}
    with tracing_context(enabled=False):
        result = agent.invoke(input_state, config=config, durability="sync" if checkpoint is not None else None)
    if result.get("__interrupt__"):
        return approval_reply(result["__interrupt__"][0].value)
    reply = result.get("reply") or fallback(result, result["ledger"].value)
    if on_continuation is not None:
        on_continuation(result.get("published_continuation"))
    return reply
