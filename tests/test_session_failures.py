"""A handled error ends one turn, not the active conversation."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import anthropic

from agent import Agent
from agent_tools import MONTHLY
from data_tool.sales import BusinessData
from main import session_command
from session import SessionStore
from tests.test_agent import FixtureGateway, finish, plan_call, text_message, tool_message


class SessionFailureTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = directory / "sessions.sqlite3"
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create

    def agent(self, store):
        gateway = FixtureGateway("test-model", self.client, clock=lambda: 0, sleep=lambda _: None, jitter=lambda: 0)
        gateway.sessions, gateway.session_id = store, "same-session"
        return Agent(gateway, self.data), gateway

    def test_connection_failure_is_terminal_and_next_turn_has_its_own_budget(self):
        plan = tool_message(plan_call())
        plan.usage.cache_creation_input_tokens = 1
        plan.usage.cache_read_input_tokens = 4096
        for before_failure in ([], [plan]):
            with self.subTest(planned=bool(before_failure)):
                path = self.path.with_name(f"planned-{bool(before_failure)}.sqlite3")
                first_store = SessionStore(path)
                try:
                    agent, gateway = self.agent(first_store)
                    gateway.model_token_limit = 5
                    self.send.reset_mock()
                    self.send.side_effect = before_failure + [anthropic.APIConnectionError(request=None) for _ in range(3)]
                    failed = agent.ask("第一问：查销售。")
                    self.assertEqual(failed.status, "error", failed.text)
                    self.assertIn("模型连接超时", failed.text)
                    state = first_store.latest().checkpoint["channel_values"]
                    self.assertEqual(state["reply"], failed)
                    self.assertEqual((state["model_tokens"], state["cache_read_tokens"]),
                                     (3, 4096) if before_failure else (0, 0))
                    self.assertIsNone(state["published_continuation"])
                    self.assertFalse(state["ledger"].value.evidence)
                    self.assertEqual(self.send.call_count, len(before_failure) + 3)
                finally:
                    first_store.close()

                reopened = SessionStore(path)
                try:
                    agent, gateway = self.agent(reopened)
                    gateway.model_token_limit = 5
                    self.send.reset_mock()
                    self.send.side_effect = [text_message("第二问已回答。")]
                    with redirect_stdout(StringIO()) as history:
                        resumed = session_command(agent, gateway, "/resume")
                    self.assertEqual(resumed.status, "complete", resumed.text)
                    self.assertIn("[error]", history.getvalue())
                    self.send.assert_not_called()
                    with patch.object(self.data, "sales") as sales:
                        answer = agent.ask("第二问：你好。")
                    sales.assert_not_called()
                    self.assertEqual(answer.text, "第二问已回答。")
                    self.send.assert_called_once()
                    state = reopened.latest().checkpoint["channel_values"]
                    self.assertEqual((state["model_tokens"], state["cache_read_tokens"]), (4, 0))
                    wire = self.send.call_args.kwargs["messages"]
                    self.assertEqual(json.loads(wire[-1]["content"])["question"], "第二问：你好。")
                    self.assertNotIn("模型连接超时", json.dumps(wire, ensure_ascii=False))
                    blocks = [block for message in wire if isinstance(message["content"], list)
                              for block in message["content"]]
                    self.assertEqual([b["id"] for b in blocks if b["type"] == "tool_use"],
                                     [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"])
                finally:
                    reopened.close()

    def test_retry_terminal_failure_is_explicit_and_requires_fresh_approval(self):
        store = SessionStore(self.path)
        self.addCleanup(store.close)
        agent, gateway = self.agent(store)
        gateway.requires_approval = True
        first = "6 月晨光卖了多少？"
        self.send.side_effect = [anthropic.APIConnectionError(request=None) for _ in range(3)]
        self.assertEqual(agent.ask(first).status, "error")
        self.send.side_effect = [tool_message((MONTHLY, {"kind": "actuals", "product": "A01", "period": "2026-06"})),
                                 finish("e1", narrative="6 月晨光净销量 16 件。")]
        with patch.object(self.data, "sales", wraps=self.data.sales) as sales:
            retry = session_command(agent, gateway, "/retry")
            self.assertEqual(retry.status, "awaiting_approval", retry.text)
            sales.assert_not_called()
            request = json.loads(self.send.call_args.kwargs["messages"][-1]["content"])
            self.assertEqual(request["question"], first)
            approved = session_command(agent, gateway, "/approve")
            self.assertEqual(approved.status, "complete", approved.text)
            sales.assert_called_once()

    def test_genuine_interrupt_is_not_replaced_by_new_input(self):
        store = SessionStore(self.path)
        self.addCleanup(store.close)
        agent, gateway = self.agent(store)
        self.send.side_effect = [KeyboardInterrupt(), text_message("已恢复第一问。")]
        with self.assertRaises(KeyboardInterrupt):
            agent.ask("第一问：你好。")
        blocked = agent.ask("第二问：不能覆盖第一问。")
        self.assertIn("有未完成的执行", blocked.text)
        self.send.assert_called_once()
        retried = session_command(agent, gateway, "/retry")
        self.assertEqual(retried.text, "已恢复第一问。")
        request = json.loads(self.send.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(request["question"], "第一问：你好。")
