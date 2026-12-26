"""Local, durable LangGraph checkpoints for named CLI conversations."""
from datetime import date
import json
import os
from pathlib import Path
import sqlite3

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from agent import Intent

DEFAULT_SESSION_DB = Path(__file__).with_name(".demo-state") / "sessions.sqlite3"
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
        if ledger.latest in values.get("rejected_scope", ()):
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

    def history(self, saved) -> list[tuple[str, str | None]]:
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
                records.append((payload["question"], reply.text if reply else None))
                last_request = key
        return records[::-1]

    def latest(self):
        return next(self.checkpoint.list(None, limit=1), None)
