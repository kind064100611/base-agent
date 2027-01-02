from datetime import date
import unittest
from unittest.mock import Mock, patch

from agent_tools import BUSINESS_RULE, ROUTE, RequestTools, SALES, WINDOW
from data_tool.sales import BusinessData


def span(label, start, end):
    return {"label": label, "start": start, "end": end}


class FiscalWindowToolTests(unittest.TestCase):
    def setUp(self):
        self.data = BusinessData()
        self.addCleanup(self.data.db.close)

    def tools(self, today, **kwargs):
        return RequestTools("核对指定的财务周期。", today.year, self.data, Mock(), today=today, **kwargs)

    def test_time_rule_is_loaded_before_binding_dates_in_the_sales_route(self):
        tools = self.tools(date(2027, 1, 11), support=Mock())
        tools.invoke(ROUTE, {"intent": "sales"})
        args = {"kind": "fiscal_week", "current": span("2027-W01", "2027-01-04", "2027-01-10")}
        with self.assertRaisesRegex(ValueError, "业务规则"):
            tools.invoke(WINDOW, args)
        rule = tools.invoke(BUSINESS_RULE, {"rule_id": "sales"})
        text = "\n".join(rule["rule"]["requirements"])
        self.assertIn("包含该年 1 月 4 日的一周", text)
        self.assertIn("Q3 为次年 1–3 月", text)
        result = tools.invoke(WINDOW, args)
        self.assertEqual(result["current"], ["2027-W01", "2027-01-04", "2027-01-10"])
        self.assertEqual(result["sources"], [rule["source"]])

    def test_complete_fiscal_weeks_report_channel_change_without_claiming_cause(self):
        tools = self.tools(date(2027, 1, 1))
        previous = span("2026-W51", "2026-12-14", "2026-12-20")
        with patch.object(self.data, "daily_by_channel", wraps=self.data.daily_by_channel) as sales:
            window = tools.invoke(WINDOW, {"kind": "fiscal_week", "comparison": "previous_period",
                                          "current": span("2026-W52", "2026-12-21", "2026-12-27"),
                                          "baseline": previous})
            sales.assert_not_called()
            self.assertEqual(window["current"], ["2026-W52", "2026-12-21", "2026-12-27"])
            self.assertEqual(window["baseline"], ["2026-W51", "2026-12-14", "2026-12-20"])
            result = tools.invoke(SALES, {"window_id": window["window_id"], "channel": "all", "region": "华东", "breakdown": True})
        self.assertEqual([call.args[:2] for call in sales.call_args_list],
                         [(date(2026, 12, 21), date(2026, 12, 27)), (date(2026, 12, 14), date(2026, 12, 20))])
        self.assertEqual(result["status"], "partial")
        report = result["report"]
        self.assertIn("无法确认经营原因", "".join(report["notes"]))
        self.assertIn("data/facts/daily_sales/2026-12-27.csv", report["source"])
        evidence = report["sales"]
        self.assertEqual({m["name"]: m["integer"] for m in evidence["current"]}, {"净销量": 898, "净销售额": 898000})
        self.assertEqual({m["name"]: m["integer"] for m in evidence["baseline"]}, {"净销量": 944, "净销售额": 944000})
        self.assertEqual(evidence["by_channel"]["delivery"]["contribution_pp"]["净销售额"], "-6.67")
        self.assertEqual(evidence["by_channel"]["store"]["contribution_pp"]["净销售额"], "+1.80")

    def test_quarter_window_and_sales_receipt_use_model_dates_and_quarter_grain(self):
        tools = self.tools(date(2027, 1, 1))
        window = tools.invoke(WINDOW, {"kind": "fiscal_quarter", "comparison": "previous_period",
                                      "current": span("2026-Q2", "2026-10-01", "2026-12-31"),
                                      "baseline": span("2026-Q1", "2026-07-01", "2026-09-30")})
        self.assertEqual(window["current"], ["2026-Q2", "2026-10-01", "2026-12-31"])
        self.assertEqual(window["baseline"], ["2026-Q1", "2026-07-01", "2026-09-30"])
        # Supply simulated totals without changing the project's daily files.
        channels, paths = self.data.daily_by_channel(date(2026, 6, 7), date(2026, 6, 7), tuple(self.data.products))
        with patch.object(self.data, "daily_by_channel", return_value=(channels, paths)) as sales:
            report = tools.invoke(SALES, {"window_id": window["window_id"], "channel": "all", "breakdown": True})["report"]
        self.assertEqual([call.args[:2] for call in sales.call_args_list],
                         [(date(2026, 10, 1), date(2026, 12, 31)), (date(2026, 7, 1), date(2026, 9, 30))])
        self.assertEqual(report["sales"]["grain"], "fiscal_quarter")
        self.assertEqual(report["sales"]["by_channel"]["delivery"]["contribution_pp"]["净销量"], "0.00")

    def test_no_substitute_when_model_does_not_supply_a_baseline(self):
        tools = self.tools(date(2027, 1, 4))
        current = span("2026-W53", "2026-12-28", "2027-01-03")
        with patch.object(self.data, "daily_by_channel") as sales:
            result = tools.invoke(WINDOW, {"kind": "fiscal_week", "current": current, "require_comparison": True})
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("尚未提供可用的比较窗口", result["report"]["notes"][0])
        self.assertIsNone(tools.state.window)
        self.assertEqual(tools.state.fiscal_pending["current"], ["2026-W53", "2026-12-28", "2027-01-03"])
        sales.assert_not_called()

    def test_rejects_invalid_dates_and_incomplete_comparison_args(self):
        tools = self.tools(date(2027, 4, 1))
        for start, end in (("2027-01-01", "2027-02-29"), ("2027-03-31", "2027-01-01"),
                           ("20270101", "2027-03-31")):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
                tools.invoke(WINDOW, {"kind": "fiscal_quarter", "current": span("2026-Q3", start, end)})
        with self.assertRaisesRegex(ValueError, "比较关系及基期"):
            tools.invoke(WINDOW, {"kind": "fiscal_quarter", "current": span("2026-Q3", "2027-01-01", "2027-03-31"),
                                  "comparison": "previous_period"})
        self.assertIsNone(tools.state.window)
