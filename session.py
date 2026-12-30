"""Local, durable LangGraph checkpoints for named CLI conversations."""
from datetime import date
import json
import os
from pathlib import Path
import sqlite3
from collections.abc import Iterable

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import StateSnapshot

from agent import Intent, Reply

DEFAULT_SESSION_DB = Path(__file__).with_name(".business-state") / "sessions.sqlite3"
# No pickle or unrestricted imports from a database. Only the application's checkpoint records.
CHECKPOINT_TYPES = [
    ("react_agent", "Ledger"), ("agent_tools", "ToolState"),
    *(("agent", name) for name in ("Intent", "Report", "Reply", "MetricValue", "SalesEvidence", "ChannelEvidence", "CampaignSales")),
    *(("data", name) for name in ("Metric", "Sales")),
]


class SessionStore:
    def __init__(self, path: Path):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        self.connection = sqlite3.connect(path, check_same_thread=False, timeout=5)
        self.checkpoint = SqliteSaver(self.connection, serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))

    def close(self) -> None:
        self.connection.close()

    def get(self, session_id: str):
        return self.checkpoint.get_tuple({"configurable": {"thread_id": session_id}})

    @staticmethod
    def request(saved) -> dict:
        # An input checkpoint can hold a newer request in __start__ before it joins the conversation.
        values = saved.checkpoint["channel_values"]
        messages = [*values.get("messages", ()), *values.get("__start__", {}).get("messages", ())]
        for message in reversed(messages):
            if message.type == "human":
                try:
                    payload = json.loads(message.content)
                except (TypeError, ValueError):
                    continue
                if isinstance(payload, dict) and isinstance(payload.get("question"), str):
                    return payload
        raise ValueError("会话检查点缺少原始请求。")

    @staticmethod
    def previous(saved) -> Intent | None:
        values = saved.checkpoint["channel_values"]
        ledger = values["ledger"].value
        if ledger.latest in values.get("rejected_scope", ()) or ledger.latest in values.get("unconfirmed_scope", ()):
            return None
        if ledger.latest:
            report = ledger.evidence[ledger.latest]
            if report.continuation:
                return Intent.parse(vars(report.continuation))
            if any(result["evidence_id"] == ledger.latest for result in ledger.monthly_cache.values()):
                return None
        if ledger.planned_tools or ledger.window or ledger.daily_result or ledger.fiscal_pending:
            return None
        payload = SessionStore.request(saved)
        return Intent.parse(payload["previous"]) if payload.get("previous") else None

    @staticmethod
    def timestamp(payload: dict) -> date:
        return date.fromisoformat(payload["today"])

    def history(self, saved) -> list[tuple[str, Reply | None]]:
        records = []
        last_request = None
        config = {"configurable": {"thread_id": saved.config["configurable"]["thread_id"]}}
        for item in self.checkpoint.list(config):
            try:
                payload = self.request(item)
            except ValueError:
                continue
            key = payload.get("submitted_at", payload["question"])
            if key != last_request:
                values = item.checkpoint["channel_values"]
                # Until the input is committed, the previous turn's reply may still be in state.
                reply = None if "__start__" in values else values.get("reply")
                records.append((payload["question"], reply))
                last_request = key
        return records[::-1]

    def latest(self):
        return next(self.checkpoint.list(None, limit=1), None)


def render_trace(history: Iterable[StateSnapshot], question: str) -> Reply:
    """Render saved graph steps for the latest input, without replaying execution."""
    snapshots = []
    for snapshot in history:
        snapshots.append(snapshot)
        if (snapshot.metadata or {}).get("source") == "input":
            break
    if not snapshots:
        return Reply("needs_input", "当前会话没有已保存的执行记录。")

    def inline(value) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = [f"[执行轨迹] {inline(question)}"]
    # The input snapshot still contains earlier conversation messages and state.
    before = snapshots[-1].values if (snapshots[-1].metadata or {}).get("source") == "input" else {}
    for snapshot in reversed(snapshots):
        metadata, values = snapshot.metadata or {}, snapshot.values
        entry = metadata.get("source") == "input"
        messages = [] if entry else values.get("messages", ())[len(before.get("messages", ())):]
        details = []
        for message in messages:
            if message.type == "ai":
                if message.tool_calls:
                    for call in message.tool_calls:
                        details.append(f"请求 {call['name']} ({call['id']}) {inline(call['args'])}")
                else:
                    details.append("模型未请求工具。")
            elif message.type == "tool":
                result = json.loads(message.content)
                report = result.get("report") or {}
                fields = ("status", "reason", "window_id", "current", "baseline", "scope_id", "skus", "evidence_id", "source",
                          "intent", "waybill_number", "rule_id", "rule_source", "rule", "policy_evidence_ids")
                summary = {field: result[field] for field in fields if field in result}
                summary.update({field: report[field] for field in ("facts", "notes", "source", "source_selection",
                                "case_check", "cursor_from", "wiki_from", "wiki_index") if report.get(field)})
                if page := report.get("wiki_policy"):
                    summary["wiki_policy"] = {key: value for key, value in page.items() if key != "text"}
                if retrieval := report.get("retrieval"):
                    summary["retrieval"] = {**retrieval, "matches": [
                        {key: value for key, value in match.items() if key != "text"} for match in retrieval["matches"]
                    ]}
                details.append(f"回执 {message.name} ({message.tool_call_id}) {inline(summary)}")
        step = metadata.get("step", "?")
        following = "、".join(snapshot.next) or "结束"
        if entry:
            lines.append(f"步骤 {step}｜提交问题｜下一步：{following}")
        else:
            ledger = values.get("ledger")
            evidence = "、".join(ledger.value.evidence) if ledger else ""
            tokens = values.get("model_tokens", "未记录")
            usage = (f"预算 Token {tokens}｜缓存读取 Token {values['cache_read_tokens']}"
                     if "cache_read_tokens" in values else f"Token {tokens}（旧口径）")
            lines.append(f"步骤 {step}｜模型轮 {values.get('turn', 0)}｜审核 {values.get('reviews', 0)}"
                         f"｜{usage}｜证据 {evidence or '无'}｜下一步：{following}")
        lines.extend(f"  {detail}" for detail in details)
        before = values

    latest = snapshots[0]
    reply = latest.values.get("reply") if (latest.metadata or {}).get("source") != "input" else None
    status = "awaiting_approval" if latest.interrupts else reply.status if reply else "未完成"
    lines.append(f"本轮状态：[{status}]")
    for task in latest.tasks:
        if task.error:
            lines.append(f"  节点 {task.name} 异常；执行未完成。")
    return Reply("complete", "\n".join(lines))
