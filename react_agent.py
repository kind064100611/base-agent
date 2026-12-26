"""LangChain's agent loop with a plan-only phase and application evidence checks."""
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
import json
import threading
from typing import Annotated, Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelResponse, after_model, before_model, wrap_model_call, wrap_tool_call
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from agent import IntentError, ModelError, Reply, ToolTrace, public_data_error
from agent_tools import (FINISH, MONTHLY, PLAN, SALES, WINDOW, ReportDraft, ReportReview, RequestTools, ToolState,
                         requests_sales)


class MessagesModel(BaseChatModel):
    """Translate LangChain messages at the already authorized local proxy boundary."""

    request_model: Callable[[str, list[dict], list[dict]], object]
    decode_calls: Callable[[list], dict[str, tuple[str, dict]]]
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
                wire.append({"role": "user", "content": message.content})
            else:
                raise ModelError("代理收到不支持的消息类型。")
        result = self.request_model(system, wire, kwargs.get("tool_definitions", []))
        stop_reason, content = getattr(result, "stop_reason", None), getattr(result, "content", None)
        if stop_reason not in ("end_turn", "tool_use") or not isinstance(content, list):
            raise ModelError("模型未返回完整回复，本轮没有新的工具被执行。", True)
        calls = self.decode_calls(content) if stop_reason == "tool_use" else {}
        text = "\n".join(block.text for block in content if getattr(block, "type", None) == "text").strip()
        # SDK response objects are not durable state. Retain their public wire representation for replay.
        wire_content = [block.model_dump(mode="json", exclude_none=True) if hasattr(block, "model_dump")
                        else vars(block).copy() for block in content]
        message = AIMessage(content=text, additional_kwargs={"wire_content": wire_content},
                            tool_calls=[{"name": name, "id": call_id, "args": args}
                                        for name, (call_id, args) in calls.items()])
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
    rejected_scope: frozenset[str]
    reply: Reply | None
    approved_calls: frozenset[str]
    requires_approval: bool


def _fallback(ledger: ToolState) -> Reply:
    if ledger.latest is None:
        raise IntentError("未取得可用于回答的证据。可以缩小查询范围，或用 /retry 重试。")
    report = ledger.evidence[ledger.latest]
    status = "partial" if report.status == "complete" else report.status
    return Reply(status, "模型未完成报告。以下仅为实际查证的结果，未确认是否完整回答原问。\n" + report.render())


def _available(ledger: ToolState) -> set[str]:
    allowed = {PLAN, MONTHLY, WINDOW, SALES} | ledger.planned_tools
    if ledger.latest is None or ledger.pending_report:
        allowed.discard(FINISH)
    else:
        allowed.add(FINISH)
    return allowed


def run_react(
    *,
    question: str,
    system: str,
    initial_message: str,
    request_model: Callable[[str, list[dict], list[dict]], object],
    decode_calls: Callable[[list], dict[str, tuple[str, dict]]],
    business_text: Callable[[str], bool],
    review_report: Callable[[ReportDraft], ReportReview],
    tools: RequestTools,
    trace_tools: ToolTrace,
    max_rounds: int,
    checkpoint: BaseCheckpointSaver | None = None,
    session_id: str | None = None,
    resume: bool = False,
    decision: bool | None = None,
    requires_approval: bool = False,
    legacy_resume: bool = False,
) -> Reply:
    def error_message(call, message: str) -> ToolMessage:
        return ToolMessage(json.dumps({"status": "not_executed", "reason": message}, ensure_ascii=False),
                           name=call["name"], tool_call_id=call["id"], status="error")

    def fallback(state: ReActState, ledger: ToolState) -> Reply:
        if ledger.latest in state["rejected_scope"]:
            return Reply("needs_input", "已查询的数据范围未通过报告核对，未用其他范围的数字作答。")
        return _fallback(ledger)

    @before_model(state_schema=ReActState, can_jump_to=["end"])
    def budget(state: ReActState, runtime):
        if state["reply"] is not None:
            return {"jump_to": "end"}
        if state["turn"] + state["reviews"] >= max_rounds:
            ledger = state["ledger"].value
            reply = (Reply("needs_input", "已达到处理轮次上限，未取得可用证据。本轮已结束，可以重新提问。")
                     if ledger.latest is None else fallback(state, ledger))
            return {"reply": reply, "jump_to": "end"}
        return {"turn": state["turn"] + 1}

    @wrap_model_call(state_schema=ReActState)
    def stage(request, handler):
        ledger = request.state["ledger"].value
        allowed = _available(ledger)
        offered = [tool for tool in request.tools if tool.name in allowed]
        last = request.messages[-1]
        if ledger.planned_tools and isinstance(last, ToolMessage) and last.name == PLAN and last.status != "error":
            system = request.system_message.text if request.system_message else ""
            request = request.override(system_message=SystemMessage(
                system + "\n公开执行计划已展示，不需要用户确认。本轮请调用计划的第一批查证工具。"))
        try:
            return handler(request.override(tools=offered))
        except (ModelError, IntentError):
            if ledger.latest is None:
                raise
            return ModelResponse(result=[AIMessage(content="")])

    # One worker per request serializes the independent lookups within their model round.
    # Each successful call publishes a new ledger snapshot to the agent state.
    revision = 0
    batch_key: tuple[int, frozenset[str]] | None = None
    resumed_batch: tuple[int, frozenset[str]] | None = None
    resumed_ledger: Ledger | None = None
    resumed_approval: dict | None = None
    tool_lock = threading.Lock()

    @after_model(state_schema=ReActState, can_jump_to=["model", "end"])
    def preflight(state: ReActState, runtime):
        message = state["messages"][-1]
        ledger = state["ledger"].value
        if not message.tool_calls:
            text = message.text.strip()
            if not text:
                if ledger.planned_tools and ledger.latest is None:
                    return {"messages": [HumanMessage("计划已展示，无需确认，请继续执行查证。")], "jump_to": "model"}
                return {"reply": fallback(state, ledger), "jump_to": "end"}
            actuals = any(ch.isdecimal() for ch in text) and business_text(text)
            used_tools = False
            for item in reversed(state["messages"]):
                if isinstance(item, HumanMessage) and item.content == initial_message:
                    break  # Earlier turns' tool calls do not prevent a direct answer in this turn.
                if isinstance(item, ToolMessage):
                    used_tools = True
                    break
            if not used_tools and not (business_text(question) or actuals):
                return {"reply": Reply("complete", text), "jump_to": "end"}
            instruction = ("业务问题不直接交付自由文本。多步查询先单独展示计划；先按原问或合理默认确定比较关系，"
                           "确实无法确定才澄清。已查证的结论通过报告工具提交。")
            previous = state["messages"][-2]
            if isinstance(previous, HumanMessage) and previous.content == instruction:
                reply = (fallback(state, ledger) if ledger.latest is not None
                         else Reply("needs_input", "未能确认查证步骤，尚未读取实绩。若要比较，请明确本期及比较基期。"))
                return {"reply": reply, "jump_to": "end"}
            return {"messages": [HumanMessage(instruction)], "jump_to": "model"}

        arguments = {call["name"]: call["args"] for call in message.tool_calls}
        actions = {name: args for name, args in arguments.items() if name != PLAN}
        tools.state = deepcopy(ledger)
        needs_approval = state["requires_approval"] and requests_sales(actions)
        try:
            tools.prepare_batch(arguments)
            if arguments.keys() - _available(ledger):
                raise ValueError("本轮工具尚未开放；请先展示计划或取得所需证据。")
            scope = tools.approval_scope(actions) if needs_approval else None
        except ValueError as exc:
            if actions:
                trace_tools(state["turn"], actions, True)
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
            trace_tools(state["turn"], actions, False)
        return {"approved_calls": frozenset(call["id"] for call in message.tool_calls)}

    def execute_approved(request):
        nonlocal revision, batch_key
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
        update = {}
        try:
            result = tools.invoke(call["name"], call["args"])
            if isinstance(result, ReportDraft):
                state = request.state
                if state["rejected_scope"].intersection(result.evidence):
                    raise ValueError("报告引用了已判定不符合原问的数据；请按原范围重新取数。")
                if state["turn"] + state["reviews"] >= max_rounds:
                    update["reply"] = fallback(state, tools.state)
                else:
                    update["reviews"] = state["reviews"] + 1
                    try:
                        review = review_report(result)
                    except ModelError:
                        update["reply"] = fallback(state, tools.state)
                    else:
                        if review.approved and review.scope_matches:
                            update["reply"] = result.reply
                        else:
                            if not review.scope_matches:
                                update["rejected_scope"] = state["rejected_scope"].union(result.evidence)
                            if update["reviews"] >= 2:
                                update["reply"] = fallback({**state, **update}, tools.state)
                            else:
                                raise ValueError(review.issue or "报告未通过范围或证据审核，请修正后再提交。")
                result = {"status": "report_reviewed" if update.get("reply") == result.reply else "report_not_published"}
            elif call["name"] == WINDOW and result["status"] == "needs_input":
                clarification = tools.state.evidence[result["evidence_id"]]
                update["reply"] = Reply("needs_input", clarification.render())
            message = ToolMessage(json.dumps(result, ensure_ascii=False), name=call["name"], tool_call_id=call["id"])
        except (IntentError, ValueError) as exc:
            message = error_message(call, public_data_error(tools.data, exc))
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
    def approval_reply(pause: dict) -> Reply:
        details = {"calls": pause["calls"], "scope": pause["scope"]} if "scope" in pause else pause["calls"]
        displayed = json.dumps(details, ensure_ascii=False, indent=2)
        return Reply("awaiting_approval", f"待审批的读取操作：\n{displayed}\n请用 /approve 批准，/deny 拒绝，或 /quit 保留待批状态。")

    if resume:
        saved = agent.get_state(config)
        if legacy_resume and (saved.next or saved.interrupts):
            raise IntentError("旧工具版本的未完成请求无法安全续跑，请用 /new 重新提问。")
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
        if checkpoint is not None:
            saved = agent.get_state(config)
            if saved.next:
                raise IntentError("该会话有未完成的执行，请先 /resume。")
            if old_ledger := saved.values.get("ledger"):
                version = old_ledger.version + 1
                old = old_ledger.value
                reply = saved.values.get("reply")
                if (reply is not None and reply.status == "needs_input" and old.fiscal_pending
                        and old.fiscal_pending.get("evidence_id") == old.latest):
                    previous_fiscal = old.fiscal_pending
        input_state = {"messages": [HumanMessage(initial_message)],
                       "ledger": Ledger(version, ToolState(fiscal_pending=previous_fiscal)), "turn": 0,
                       "reviews": 0, "rejected_scope": frozenset(), "reply": None,
                       "approved_calls": frozenset(), "requires_approval": requires_approval}
    with tracing_context(enabled=False):
        result = agent.invoke(input_state, config=config, durability="sync" if checkpoint is not None else None)
    if result.get("__interrupt__"):
        return approval_reply(result["__interrupt__"][0].value)
    return result.get("reply") or fallback(result, result["ledger"].value)
