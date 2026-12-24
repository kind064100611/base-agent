from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import anthropic

from agent import Agent, Intent, ModelError
from data import DemoData
from gateway import Gateway
from main import main

CASES = [json.loads(line) for line in Path(__file__).with_name("golden.jsonl").read_text(encoding="utf-8").splitlines()]


def check_case(test, model, case):
    data = DemoData()
    try:
        reply = Agent(model, data).ask(case["question"])
    finally:
        data.db.close()
    test.assertEqual(reply.status, case["status"], reply.text)
    for text in case["contains"]:
        test.assertIn(text, reply.text)
    for text in case.get("excludes", []):
        test.assertNotIn(text, reply.text)


class GoldenTests(unittest.TestCase):
    def test_all_30_cases(self):
        self.assertEqual(len(CASES), 30)
        for case in CASES:
            with self.subTest(question=case["question"]):
                model = Mock()
                model.interpret.side_effect = lambda q, _: Intent.parse(case["intent"], q)
                model.choose_focus.return_value = None
                check_case(self, model, case)

    @unittest.skipUnless(os.environ.get("BASE_AGENT_LIVE_EVAL") == "1", "requires explicit opt-in to model usage")
    def test_live_model_on_same_questions(self):
        model = Gateway(os.environ["BASE_AGENT_MODEL"])
        for case in CASES:
            with self.subTest(question=case["question"]):
                check_case(self, model, case)


class DemoCLITest(unittest.TestCase):
    def test_unsupported_question_shows_progress_and_allows_next_question(self):
        data = DemoData()
        self.addCleanup(data.db.close)
        output = StringIO()
        model = Mock()

        def interpret(question, _):
            self.assertTrue(output.getvalue().endswith("正在处理，可按 Ctrl+C 中断。\n"))
            if question == "今年秋奶卖得怎么样？":
                return Intent("unsupported", unsupported="今年")
            return Intent("definition", term="净销量")

        model.interpret.side_effect = interpret
        with (patch("sys.argv", ["main.py", "--model", "test-model"]),
              patch("main.Gateway", return_value=model),
              patch("main.DemoData", return_value=data),
              patch("builtins.input", side_effect=["今年秋奶卖得怎么样？", "净销量是什么意思？", "/quit"]),
              redirect_stdout(output)):
            main()

        text = output.getvalue()
        self.assertIn("[unsupported]", text)
        self.assertIn("选择一个完整自然月（YYYY-MM）", text)
        self.assertIn("[complete]\n净销量：", text)


class MonthlyDataTests(unittest.TestCase):
    def test_new_month_loads_and_keeps_zero_unlisted_and_missing_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "stores.csv").write_text("store_id,region\nE1,华东\nS1,华北\n", encoding="utf-8-sig")
            (root / "regions.csv").write_text("region\n华东\n华北\n", encoding="utf-8")
            (root / "definitions.csv").write_text("term,definition\n新品,商品目录中的上市商品。\n", encoding="utf-8")
            (root / "products.csv").write_text(
                "sku,name,aliases,launch_month\nA01,晨光拿铁,晨光,2025-06\nB01,薄荷冷萃,,2026-06\n"
                "TEST01,夏日美式,夏日|夏美,2026-07\n", encoding="utf-8-sig")
            (root / "sales").mkdir()
            month_file = root / "sales" / "2026-07.csv"
            month_file.write_text("sku,store_id,listed,units,cents\nA01,E1,1,0,0\nB01,E1,0,0,0\nTEST01,S1,1,9,18000\n", encoding="utf-8")
            data = DemoData(root)
            self.addCleanup(data.db.close)
            zero = data.sales("A01", "2026-07", "华东")
            self.assertEqual((zero.status, zero.units), ("ok", 0))
            self.assertEqual(data.sales("B01", "2026-07", "华东").status, "not_listed")
            self.assertEqual(data.sales("A01", "2026-07", None).missing, ("S1",))
            model = Mock()
            model.interpret.return_value = Intent("actuals", product="A01", period="2026-07", region="华东")
            reply = Agent(model, data).ask("A01 2026-07 华东卖了多少？")
            self.assertIn("data/sales/2026-07.csv", reply.text)
            self.assertEqual(data.sales("TEST01", "2026-06", "华东").status, "not_launched")
            model.interpret.return_value = Intent("actuals", product="夏美", period="2026-07", region="华北")
            reply = Agent(model, data).ask("夏美 2026-07 华北卖了多少？")
            self.assertIn("夏日美式（TEST01）｜华北", reply.text)
            self.assertIn("净销量 9 件；净销售额 180.00 元", reply.text)
            model.interpret.return_value = Intent("definition", term="新品")
            reply = Agent(model, data).ask("新品是什么意思？")
            self.assertIn("新品：商品目录中的上市商品。", reply.text)
            self.assertIn("data/definitions.csv", reply.text)
            month_file.write_text("sku,store_id,listed,units,cents\nA01,E1,1,0,0\nA01,E1,1,1,1000\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"2026-07\.csv:3: .*重复"):
                DemoData(root)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.choose_focus.return_value = None
        self.data = DemoData()
        self.addCleanup(self.data.db.close)
        self.agent = Agent(self.model, self.data)

    def test_actuals_then_comparison(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="晨光拿铁", period="上月"),
            Intent("actuals", follow_up=True, comparison="去年同期"),
        ]
        self.assertEqual(self.agent.ask("晨光拿铁上月卖得怎么样？").status, "needs_input")
        result = self.agent.ask("和去年同期比")
        self.assertEqual(result.status, "complete")
        self.assertIn("2025-06", result.text)
        self.assertIn("+60.00%", result.text)

    def test_new_period_does_not_inherit_comparison(self):
        self.model.interpret.side_effect = [
            Intent("actuals", product="A01", period="2026-06", comparison="环比"),
            Intent("actuals", follow_up=True, period="2026-05"),
        ]
        self.assertEqual(self.agent.ask("A01 2026-06 环比情况").status, "complete")
        self.assertEqual(self.agent.ask("换成 2026-05").status, "needs_input")

    def test_retry_generation_reuses_verified_snapshot(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.return_value = Intent("why", product="A01", period="2026-06", comparison="环比")
        self.model.choose_focus.side_effect = [ModelError("连接中断", True), 2]
        failed = self.agent.ask("A01 2026-06 环比为什么变化？")
        self.assertEqual(failed.status, "model_unavailable")
        self.assertIn("分析未完成", failed.text)
        self.assertIn("合成营业数据", failed.text)
        self.assertEqual(self.agent.retry().status, "partial")
        self.assertEqual(self.data.sales.call_count, 2)
        self.assertEqual(self.model.interpret.call_count, 1)
        self.assertEqual(self.agent.retry().status, "needs_input")

    def test_retry_interpretation_has_not_queried(self):
        self.data.sales = Mock(wraps=self.data.sales)
        self.model.interpret.side_effect = [ModelError("余额不足"), Intent("actuals", product="A01", period="2026-06")]
        self.assertEqual(self.agent.ask("A01 2026-06").status, "model_unavailable")
        self.data.sales.assert_not_called()
        self.assertEqual(self.agent.retry().status, "needs_input")
        self.data.sales.assert_called_once()

    def test_invalid_focus_never_publishes_model_text(self):
        self.model.interpret.return_value = Intent("actuals", product="A01", period="2026-06", comparison="环比")
        self.model.choose_focus.return_value = "供应商涨价导致下跌"
        result = self.agent.ask("A01 2026-06 环比")
        self.assertEqual(result.status, "model_unavailable")
        self.assertNotIn("供应商涨价", result.text)

    def test_intent_cannot_inject_a_product_not_in_query(self):
        with self.assertRaises(ModelError):
            Intent.parse({"kind": "actuals", "product": "晨光拿铁"}, "某个新品卖得如何？")


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.send = self.client.with_options.return_value.messages.create
        self.delays = []
        self.gateway = Gateway("test-model", self.client, clock=lambda: 0, sleep=self.delays.append, jitter=lambda: 0)

    @staticmethod
    def message(content='{"kind":"actuals"}', stop="end_turn"):
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=content)])

    @staticmethod
    def rate_limit(code=None, delay=None):
        body = {"error": {"code": code}}
        response = SimpleNamespace(status_code=429, headers={"retry-after": delay}, request=None)
        return anthropic.RateLimitError("fixture", response=response, body=body)

    def test_soft_429_retries_once_with_same_model(self):
        self.send.side_effect = [self.rate_limit(delay="2"), self.message()]
        self.gateway.interpret("新品卖得怎么样？", None)
        self.assertEqual(self.delays, [2])
        self.assertEqual(self.send.call_count, 2)
        self.assertTrue(all(c.kwargs["model"] == "test-model" for c in self.send.call_args_list))
        self.assertTrue(all(c.kwargs["max_retries"] == 0 for c in self.client.with_options.call_args_list))

    def test_hard_quota_unknown_429_and_long_delay_do_not_replay(self):
        for code, delay in [("insufficient_quota", "1"), (None, None), (None, "120")]:
            with self.subTest(code=code, delay=delay):
                self.send.reset_mock()
                self.send.side_effect = self.rate_limit(code, delay)
                with self.assertRaises(ModelError):
                    self.gateway.interpret("新品卖得怎么样？", None)
                self.send.assert_called_once()
                self.assertEqual(self.delays, [])

    def test_connection_drop_is_retried_only_up_to_budget(self):
        self.send.side_effect = anthropic.APIConnectionError(request=None)
        with self.assertRaises(ModelError):
            self.gateway.interpret("新品卖得怎么样？", None)
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.delays, [1, 2])

    def test_incomplete_response_is_not_a_decision(self):
        for message in (self.message(stop="max_tokens"), self.message('{"kind":')):
            self.send.return_value = message
            with self.assertRaises(ModelError):
                self.gateway.interpret("新品卖得怎么样？", None)
        self.assertEqual(self.send.call_count, 2)


class MessagesProtocolTest(unittest.TestCase):
    def test_sdk_and_agent_exchange_messages_over_loopback(self):
        requests = []
        answers = iter([
            '{"kind":"actuals","product":"A01","period":"2026-06","comparison":"环比"}',
            '{"focus":3}',
        ])

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body, self.headers.get("Authorization"), self.headers.get("X-Api-Key")))
                wire = json.dumps({
                    "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
                    "content": [{"type": "text", "text": next(answers)}], "stop_reason": "end_turn",
                    "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(wire)))
                self.end_headers()
                self.wfile.write(wire)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            data = DemoData()
            try:
                with (patch("gateway.PROXY_URL", f"http://127.0.0.1:{server.server_port}"),
                      patch.dict(os.environ, {"BASE_AGENT_PROXY_KEY": "test-only",
                                              "ANTHROPIC_AUTH_TOKEN": "must-not-forward"})):
                    model = Gateway("test-model")
                    with model.client:
                        reply = Agent(model, data).ask("A01 2026-06 环比怎么样？")
            finally:
                data.db.close()
                server.shutdown()
                thread.join()
        self.assertEqual([(path, auth, key) for path, _, auth, key in requests],
                         [("/v1/messages", "Bearer test-only", "test-only")] * 2)
        self.assertIn("重点：与 2026-05 相比", reply.text)
        self.assertIn("净销量 16 件", reply.text)
        self.assertEqual(reply.status, "complete")


if __name__ == "__main__":
    unittest.main()
