"""LangChain tools and the verified state of one online request."""
from dataclasses import asdict, dataclass, field
from datetime import date
import csv
import json
from typing import Annotated, Callable, Literal
from uuid import uuid4

from langchain_core.tools import StructuredTool
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agent import (INHERIT_FIELDS, CampaignIssue, CampaignSales, Intent, PlanPreview, Report, Reply, campaign_event,
                   campaign_failure, campaign_metrics, campaign_sales, campaign_skus, campaign_window, mentions_store)
from campaign import CAMPAIGN_TOOLS, COMPARE, PRODUCTS, SALES, WINDOW, activity_reference, campaign_years
from data import DemoData
from query_scope import NEEDS_BASELINE

MONTHLY = "query_demo_data"
FINISH = "finish_report"
PLAN = "submit_plan"
DELIVERY_TOOLS = frozenset({PRODUCTS, SALES, COMPARE})
DeliveryRef = Literal["外卖", "外送"]
Labels = Annotated[list[str], Field(min_length=1)]


def requests_sales(calls: dict[str, dict]) -> bool:
    if SALES in calls or COMPARE in calls:
        return True
    query = calls.get(MONTHLY, {})
    return query.get("kind") in ("actuals", "why") and not query.get("unsupported")


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MonthlyArgs(Args):
    kind: Literal["definition", "actuals", "why", "unsupported", "clarify"] = Field(
        description="问销量或销售如何用 actuals；问变化原因用 why。只缺比较基期时仍用 actuals 或 why，不用 clarify。")
    product: str | None = Field(None, description="原话中的商品、品类、SKU 或别名。")
    event: str | None = Field(None, description="查活动时段的全渠道实绩时摘录活动名；不能改查整月。")
    event_year: str | None = Field(None, description="活动年份 YYYY；不填为当前年。")
    day: str | None = Field(None, description="明确问某一天时填写 YYYY-MM-DD，不得降为自然月。只说月份时不填写。")
    period: str | None = Field(None, description="整月 YYYY-MM；与 day 和 event 互斥。‘这个月’用当前年月，未指定年份按今年。")
    comparison: str | None = Field(None, description=f"没要求对比就省略，即只报本期；明确不比用 none。同比 yoy、环比 mom、指定基期 YYYY-MM；明确要比但未说明基期时用 {NEEDS_BASELINE}。")
    region: str | None = Field(None, description="明示的地区或 all；只提门店则留空。")
    store: str | None = Field(None, description="原话中的单个门店编号，如 E1；包括未知编号，不可放宽为全区。")
    metrics: Labels | None = Field(None, description="明确指定的指标，如净销量或净销售额；保留未知指标。")
    term: str | None = Field(None, description="原话中要解释的业务术语。")
    unsupported: str | None = Field(None, description="摘录不支持的限制，如多店、排除项、渠道或财务周期。")
    inherit: list[Literal[*INHERIT_FIELDS]] | None = Field(None, description="只列出明确沿用且本轮未重新指定的字段。")


class WindowArgs(Args):
    event: str = Field(description="原话中的活动叫法，例如秋奶。")
    year_ref: str | None = Field(None, description="本期年份的原话，例如今年；省略则用当前年。")
    comparison_ref: str | None = Field(None, description="仅在要求比较时，摘录基期年份、去年同期或同比，不能和本期混用。")


class ProductsArgs(Args):
    products: Labels | None = Field(None, description="只摘录本轮原话中明确限定的商品；未限定就省略，使用整个外卖目录，不沿用历史商品。")


class SalesArgs(Args):
    window_id: str = Field(description="活动日历工具已回传的窗口句柄，不是活动名或日期。")
    scope_id: str = Field(description="商品目录工具已回传的商品范围句柄，不是 SKU。")
    metrics: Labels | None = Field(None, description="仅在明确指定时填写指标名称。")


class CompareArgs(Args):
    sales_id: str = Field(description="已回传的本期销售句柄；必须已在查活动窗口时保留基期。")


class FinishArgs(Args):
    evidence_ids: Labels = Field(description="按顺序提交已回传的证据 ID，必须含最新证据。")
    narrative: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)] = Field(
        description="写给用户的报告正文，解释结论与缺口；不要另编数字、改变时段或渠道。系统会附上核验数据和来源。")


@dataclass(frozen=True)
class ReportDraft:
    reply: Reply
    evidence: dict[str, Report]


class ReportReview(Args):
    approved: bool
    scope_matches: bool
    issue: str = Field(description="不通过时说明具体的范围、数值、单位、证据或遗漏；通过时留空。")


class PlanStep(Args):
    tools: Annotated[list[Literal[MONTHLY, WINDOW, PRODUCTS, SALES, COMPARE, FINISH]], Field(min_length=1, max_length=2)]
    action: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160,
                                             pattern=r"^[^\x00-\x1f\x7f-\x9f]+$")]


class PlanArgs(Args):
    steps: Annotated[list[PlanStep], Field(min_length=1, max_length=6,
                                          description="按预计执行顺序写给用户看；同批的独立工具可放在同一步。只写行动，不写推理或未查证的数字。")]
    delivery_ref: DeliveryRef | None = Field(None, description="若计划包含外卖工具，摘录本轮原话中明确限定渠道的‘外卖’或‘外送’。未限定外卖则省略，不使用外卖工具。")


@dataclass
class ToolState:
    """Committed business observations carried between graph nodes, not tool or DB objects."""
    planned_tools: set[str] = field(default_factory=set)
    evidence: dict[str, Report] = field(default_factory=dict)
    latest: str | None = None
    serial: int = 0
    monthly_cache: dict[str, dict] = field(default_factory=dict)
    campaign_evidence: set[str] = field(default_factory=set)
    prerequisite_errors: dict[str, str] = field(default_factory=dict)
    window_id: str | None = None
    window_key: tuple[str, int, int | None] | None = None
    window_dates: tuple[date, date] | None = None
    scope_id: str | None = None
    skus: tuple[str, ...] | None = None
    catalogue: tuple[str, ...] | None = None
    sales_id: str | None = None
    actuals: CampaignSales | None = None
    sales_result: dict | None = None
    comparison_result: dict | None = None
    pending_comparison: bool = False

    @property
    def pending_report(self) -> bool:
        prerequisites_started = self.window_id is not None or self.scope_id is not None
        campaign_has_result = self.latest in self.campaign_evidence or self.latest in self.prerequisite_errors.values()
        delivery_planned = self.scope_id is not None or bool(self.planned_tools & DELIVERY_TOOLS)
        return self.pending_comparison or (delivery_planned and prerequisites_started
                                           and self.sales_result is None and not campaign_has_result)


class RequestTools:
    def __init__(self, question: str, year: int, data: DemoData, monthly: Callable[[Intent], Report],
                 show_model_plan: PlanPreview = lambda steps, updated: None):
        self.question, self.year, self.data = question, year, data
        self.monthly, self.show_model_plan = monthly, show_model_plan
        self.state = ToolState()
        self.tools = {tool.name: tool for tool in (
            StructuredTool.from_function(self.submit_plan, args_schema=PlanArgs,
                                         description="多步查证先单独提交公开计划，不与查数工具同批。活动外卖计划先查日历与外卖商品，再查日销量并报告；有明确比较时保留比较步骤。"),
            StructuredTool.from_function(self.query_demo_data, args_schema=MonthlyArgs,
                                         description="按问题的时间粒度查销售：整月用 period，具体一天用 day，活动全渠道用 event。保留商品和范围；也可查定义。"),
            StructuredTool.from_function(self.get_campaign_window, args_schema=WindowArgs,
                                         description="查活动日历并返回窗口句柄；只确定时段，不限定商品或渠道。"),
            StructuredTool.from_function(self.get_delivery_products, args_schema=ProductsArgs,
                                         description="本轮明确限定外卖时，独立查外卖商品目录。查活动外卖实绩时，可和查日历同批执行。"),
            StructuredTool.from_function(self.query_delivery_sales, args_schema=SalesArgs,
                                         description="查活动期间的外卖日实绩，不代表其他渠道。须已有窗口和外卖商品范围句柄；不支持地区、门店、排除项或日期子集。"),
            StructuredTool.from_function(self.compare_campaign_delivery, args_schema=CompareArgs,
                                         description="持本期销售句柄查已登记基期；与本期使用相同商品和指标。"),
            StructuredTool.from_function(self.finish_report, args_schema=FinishArgs,
                                         description="根据工具证据撰写并提交用户报告。程序附上核验数据，并另行用模型审核正文的时段、渠道、事实和缺口。"),
        )}
    def definitions(self) -> list[dict]:
        return [{"name": tool.name, "description": tool.description,
                 "input_schema": tool.get_input_schema().model_json_schema()} for tool in self.tools.values()]

    def prepare_batch(self, calls: dict[str, dict]) -> None:
        actions = calls.keys()
        if PLAN in actions and len(actions) != 1:
            raise ValueError("计划必须单独一轮提交；本批未读取业务数据。")
        if len(actions) > 1 and actions != {WINDOW, PRODUCTS}:
            raise ValueError("本批未执行：只有查活动日历和查外卖商品可以同批；销量查询须等待两项工具结果。")
        planned = self.state.planned_tools
        if actions & CAMPAIGN_TOOLS and not actions <= planned:
            raise ValueError("请先在单独一轮提交并展示覆盖这些活动工具的计划。")
        if WINDOW in actions:
            window = WindowArgs.model_validate(calls[WINDOW])
            if window.comparison_ref and COMPARE not in planned:
                raise ValueError("计划未包含所请求的比较，请先更新计划。")
            if PRODUCTS in actions:
                products = ProductsArgs.model_validate(calls[PRODUCTS])
                self._window_target(window.event, window.year_ref, window.comparison_ref)
                self._product_labels(products.products)

    def _plan_tools(self, steps: list[PlanStep], delivery_ref: DeliveryRef | None) -> set[str]:
        planned = {name for step in steps for name in step.tools}
        if planned & DELIVERY_TOOLS:
            if delivery_ref is None or delivery_ref not in self.question:
                raise ValueError("外卖计划需要本轮明确的渠道依据。活动名不能代替渠道；未限定外卖时保留商品与活动时段。")
            if not self.state.planned_tools & DELIVERY_TOOLS and not {WINDOW, PRODUCTS, SALES, FINISH} <= planned:
                raise ValueError("初次活动外卖计划须包含日历、商品、销量和报告。")
        return planned

    def submit_plan(self, steps: list[PlanStep], delivery_ref: DeliveryRef | None = None) -> dict:
        planned = self._plan_tools(steps, delivery_ref)
        self.show_model_plan(tuple(step.action for step in steps), bool(self.state.planned_tools))
        self.state.planned_tools = planned
        return {"status": "plan_displayed", "requires_confirmation": False,
                "steps": [step.model_dump() for step in steps]}

    def invoke(self, name: str, arguments: dict) -> dict | ReportDraft:
        with tracing_context(enabled=False):
            try:
                result = self.tools[name].invoke(arguments)
            except (CampaignIssue, OSError, csv.Error) as exc:
                report = campaign_failure(self.data, exc)
                if name not in (WINDOW, PRODUCTS):
                    return self._record(report, campaign=True)
                # The other prerequisite can still succeed; don't discard this failure with old sales evidence.
                self._clear_prerequisite_error(name)
                result = self._record(report)
                self.state.prerequisite_errors[name] = result["evidence_id"]
                return result
            self._clear_prerequisite_error(name)
            return result

    def _clear_prerequisite_error(self, name: str) -> None:
        state = self.state
        if key := state.prerequisite_errors.pop(name, None):
            del state.evidence[key]
            if state.latest == key:
                state.latest = next(reversed(state.evidence), None)

    def _record(self, report: Report, *, campaign: bool = False) -> dict:
        state = self.state
        state.serial += 1
        key = f"e{state.serial}"
        state.evidence[key] = report
        state.latest = key
        if campaign:
            state.campaign_evidence.add(key)
        payload = asdict(report)
        payload.pop("continuation")
        return {"status": report.status, "evidence_id": key, "report": payload}

    def _discard_campaign_sales(self) -> None:
        state = self.state
        for key in state.campaign_evidence:
            del state.evidence[key]
        state.campaign_evidence.clear()
        state.latest = next(reversed(state.evidence), None)
        state.sales_id = state.actuals = state.sales_result = state.comparison_result = None
        state.pending_comparison = False

    def query_demo_data(self, **params) -> dict:
        if params.get("event") and params.get("event_year") is None:
            params["event_year"] = f"{self.year:04d}"
        intent = Intent.parse(params, self.question)
        if intent.kind in ("actuals", "why") and not intent.unsupported:
            stores = {store.casefold() for store in self.data.stores if mentions_store(self.question, store)}
            if stores and stores != {(intent.store or "").casefold()}:
                raise ValueError("查询没有保留原话的单店范围，请在 store 中明确指定门店，不能放宽范围。")
        cache = self.state.monthly_cache
        key = json.dumps(asdict(intent), ensure_ascii=False, sort_keys=True)
        if key not in cache:
            cache[key] = self._record(self.monthly(intent))
        return cache[key]

    def _window_target(self, event: str, year_ref: str | None, comparison_ref: str | None) -> tuple[str, int, int | None]:
        event = campaign_event(self.data, activity_reference(event, self.question))
        if any(mentions_store(self.question, store) for store in self.data.stores):
            raise ValueError("活动外卖不支持按门店筛选，不会改查全部门店。")
        year, base = campaign_years(self.question, self.year, year_ref, comparison_ref)
        return event, year, base

    def _product_labels(self, products: list[str] | None) -> tuple[str, ...] | None:
        return tuple(activity_reference(product, self.question) for product in products) if products else None

    def get_campaign_window(self, event: str, year_ref: str | None = None, comparison_ref: str | None = None) -> dict:
        state = self.state
        key = self._window_target(event, year_ref, comparison_ref)
        event, year, base = key
        if state.window_id is None or key != tuple(state.window_key):
            self._discard_campaign_sales()
            state.window_id = None
            state.window_dates = campaign_window(self.data, event, year)
            state.window_key, state.window_id = key, f"window_{uuid4().hex}"
        first, last = state.window_dates
        return {"status": "ok", "window_id": state.window_id, "event": event, "start_date": first.isoformat(),
                "end_date": last.isoformat(), "comparison_year": base, "source": "data/campaign_windows.csv"}

    def get_delivery_products(self, products: list[str] | None = None) -> dict:
        state = self.state
        labels = self._product_labels(products)
        if state.catalogue is None:
            state.catalogue = self.data.delivery_products()
        try:
            skus = campaign_skus(self.data, state.catalogue, labels)
        except CampaignIssue:
            self._discard_campaign_sales()
            state.scope_id = state.skus = None
            raise
        if state.scope_id is None or skus != tuple(state.skus):
            self._discard_campaign_sales()
            state.skus, state.scope_id = skus, f"scope_{uuid4().hex}"
        return {"status": "ok", "scope_id": state.scope_id, "skus": state.skus, "source": "data/delivery_products.csv"}

    def query_delivery_sales(self, window_id: str, scope_id: str, metrics: list[str] | None = None) -> dict:
        state = self.state
        if window_id != state.window_id or scope_id != state.scope_id:
            raise ValueError("查询销量需要本次已回传且仍有效的活动窗口和外卖商品范围两个句柄。")
        try:
            selected = campaign_metrics(self.data, tuple(metrics) if metrics else None)
        except CampaignIssue:
            self._discard_campaign_sales()
            raise
        if state.actuals is None or tuple(state.actuals.metrics) != selected:
            self._discard_campaign_sales()
            event, _, base = state.window_key
            state.actuals = campaign_sales(self.data, event, state.window_dates, state.skus, selected, base)
            state.sales_id = f"sales_{uuid4().hex}"
            state.pending_comparison = base is not None
            state.sales_result = self._record(state.actuals.report(self.data), campaign=True)
            state.sales_result["sales_id"] = state.sales_id
        return state.comparison_result or state.sales_result

    def compare_campaign_delivery(self, sales_id: str) -> dict:
        state = self.state
        if sales_id != state.sales_id:
            raise ValueError("需要本次已回传且仍有效的本期外卖销售句柄。")
        if state.actuals.comparison_year is None:
            raise ValueError("没有已核验的比较基期，不执行对比。")
        if state.comparison_result is None:
            report = state.actuals.report(self.data, compare=True)
            for key in state.campaign_evidence:
                del state.evidence[key]
            state.campaign_evidence.clear()
            state.pending_comparison = False
            state.comparison_result = self._record(report, campaign=True)
        return state.comparison_result

    def finish_report(self, evidence_ids: list[str], narrative: str) -> ReportDraft:
        state = self.state
        if state.pending_comparison:
            raise ValueError("请求的对比尚未执行，请使用本期销售句柄查询基期。")
        if state.pending_report:
            raise ValueError("活动尚未取到销售实绩，请继续查证。")
        if state.latest is None or state.latest not in evidence_ids or any(key not in state.evidence for key in evidence_ids):
            raise ValueError("请只引用已回传的有效证据 ID，并包含最新查询的 ID。")
        reports = {key: state.evidence[key] for key in dict.fromkeys(evidence_ids)}
        status = state.evidence[state.latest].status
        if status == "complete" and any(report.status != "complete" for report in reports.values()):
            status = "partial"
        # Only the narrative is authored by the model; the evidence appendix is authoritative.
        verified = "\n\n".join(report.render() for report in reports.values())
        return ReportDraft(Reply(status, f"{narrative}\n\n核验数据与来源：\n{verified}"), reports)
