"""LangChain tools and the verified state of one online request."""
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass, field
from datetime import date, timedelta
import csv
import json
import re
from typing import Annotated, Callable, Literal
from uuid import uuid4

from langchain_core.tools import StructuredTool
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agent import (INHERIT_FIELDS, CampaignIssue, Intent, PlanPreview, Report, Reply, campaign_event,
                   campaign_failure, campaign_metrics, campaign_skus, campaign_window, mentions_store,
                   public_data_error, window_sales_report)
from campaign import PRODUCTS, activity_reference, campaign_years
from data import DemoData, SourceCapabilityError
from query_scope import NEEDS_BASELINE
import tool_results as receipts

MONTHLY = "query_demo_data"
FINISH = "finish_report"
PLAN = "submit_plan"
WINDOW = "resolve_sales_window"
SALES = "query_daily_sales"
DeliveryRef = Literal["外卖", "外送"]
Labels = Annotated[list[str], Field(min_length=1)]


def requests_sales(calls: dict[str, dict]) -> bool:
    if SALES in calls:
        return not calls[SALES].get("unsupported")
    query = calls.get(MONTHLY, {})
    return query.get("kind") in ("actuals", "why") and not query.get("unsupported")


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MonthlyArgs(Args):
    kind: Literal["definition", "actuals", "why", "unsupported", "clarify"] = Field(
        description="问整月销量用 actuals；问月度变化原因用 why。只缺比较基期时仍用 actuals 或 why。")
    product: str | None = Field(None, description="原话中的商品、品类、SKU 或别名。")
    period: str | None = Field(None, description="整月 YYYY-MM；‘这个月’用当前年月，未指定年份按今年。")
    comparison: str | None = Field(None, description=f"同比 yoy、环比 mom、指定基期 YYYY-MM；有比较意图但基期无法确定用 {NEEDS_BASELINE}，无比较可省略。")
    region: str | None = Field(None, description="明示地区或 all；只提门店则留空。")
    store: str | None = Field(None, description="原话中的一个门店编号，包括未知编号；不可放宽为全区。")
    metrics: Labels | None = Field(None, description="明确指定的指标，保留未知指标。")
    term: str | None = Field(None, description="原话中要解释的术语。")
    unsupported: str | None = Field(None, description="摘录不支持的限制，例如多店或排除项。")
    inherit: list[Literal[*INHERIT_FIELDS]] | None = Field(None, description="只列出明确沿用且本轮未重新指定的字段。")


class WindowArgs(Args):
    kind: Literal["campaign", "fiscal_week"] = Field(description="活动日历或财务日历。本工具只绑定时间，不传地区、商品、渠道或指标。")
    event: str | None = Field(None, description="campaign 专用：用户说的活动名，例如秋奶。")
    year_ref: str | None = Field(None, description="campaign 专用：用户原话中的本期年份；省略用当前年。")
    period: str | None = Field(None, description="fiscal_week 专用：原话中的‘上个财务周’或周编号；补充上一问基期时可省略。")
    comparison: Literal["previous_period", "previous_year", "explicit"] | None = Field(
        None, description="相对本期的比较关系：前一个同类周期、去年可比周期或指定基期。可由意图推断；无比较则省略。")
    baseline: str | None = Field(None, description="仅 explicit 使用：财务周编号，或活动场次的四位年份。")
    comparison_inferred: bool = Field(False, description="比较关系来自合理默认而非用户明确指定时为 true。")
    require_comparison: bool = Field(False, description="此次需要基期而比较关系仍未确定时，返回待澄清。")

    @model_validator(mode="after")
    def time_kind(self):
        if self.kind == "campaign" and (not self.event or self.period is not None):
            raise ValueError("活动窗口需要 event，不能同时指定财务周。")
        if self.kind == "fiscal_week" and (self.event is not None or self.year_ref is not None):
            raise ValueError("财务周不能同时指定活动或活动年份。")
        if (self.comparison == "explicit") != (self.baseline is not None):
            raise ValueError("仅指定基期时填写 baseline，且必须填写周编号或场次年份。")
        if self.comparison is None and self.comparison_inferred:
            raise ValueError("只有提供比较关系才能标记为推断。")
        return self


class ProductsArgs(Args):
    products: Labels | None = Field(None, description="只摘录本轮明确限定的适售商品；未限定使用整个外卖目录，不沿用历史商品。")


class DailyArgs(Args):
    day: str | None = Field(None, description="明确的单日 YYYY-MM-DD，可直接查；活动和财务周用 window_id，不在这里猜日期。")
    window_id: str | None = Field(None, description="本次时间工具已回传的句柄，不是周编号或活动名。")
    scope_id: str | None = Field(None, description="活动外卖适售商品句柄，活动外卖必须使用；不可代替成交渠道。")
    product: str | None = Field(None, description="原话中的商品、品类、SKU 或别名；未指定为全部商品。")
    region: str | None = Field(None, description="明确指定的已登记地区；不指定为全区。")
    store: str | None = Field(None, description="明确指定的单店编号；保留需求，由数据源能力目录判断是否支持。")
    channel: Literal["all", "delivery", "store"] = Field("all", description="实际成交渠道；all 包含所有渠道。")
    metrics: Labels | None = Field(None, description="明确指定指标则保留；默认净销售额和净销量。")
    breakdown: bool = Field(False, description="对两期全渠道变化按渠道拆贡献。需要已经核验的两个时间窗口。")
    unsupported: str | None = Field(None, description="用户要求但当前不支持的条件，例如单店、排除项或无法绑定的比较。")

    @model_validator(mode="after")
    def one_time(self):
        if (self.day is None) == (self.window_id is None):
            raise ValueError("单日和已核验窗口必须且只能指定一个。")
        if self.day is not None and date.fromisoformat(self.day).isoformat() != self.day:
            raise ValueError("day 应为有效的 YYYY-MM-DD。")
        return self


class FinishArgs(Args):
    evidence_ids: Labels = Field(description="按顺序提交已回传的证据 ID，必须含最新证据。")
    narrative: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)] = Field(
        description="给用户的报告正文，说明结论与缺口，不另编数字或改变口径。系统附上证据和来源。")


@dataclass(frozen=True)
class ReportDraft:
    reply: Reply
    evidence: dict[str, Report]


class ReportReview(Args):
    approved: bool
    scope_matches: bool
    issue: str = Field(description="不通过时说明具体的范围、数值、单位、证据或遗漏；通过时留空。")


class PlanStep(Args):
    tools: Annotated[list[Literal[MONTHLY, WINDOW, PRODUCTS, SALES, FINISH]], Field(min_length=1, max_length=2)]
    action: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160,
                                             pattern=r"^[^\x00-\x1f\x7f-\x9f]+$")]


class PlanArgs(Args):
    steps: Annotated[list[PlanStep], Field(min_length=1, max_length=6,
                                          description="向用户展示的有序行动；不含未核验数字。")]
    delivery_ref: DeliveryRef | None = Field(None, description="计划使用适售目录时，提供用户明确限定外卖渠道的原话依据。")


EVIDENCE_VALIDATOR = receipts.validator(receipts.EVIDENCE)
DRAFT_VALIDATOR = receipts.validator(receipts.DRAFT)
RESULT_VALIDATORS = {
    PLAN: receipts.validator(receipts.obj(status={"const": "plan_displayed"}, requires_confirmation={"const": False},
                                          steps={**receipts.array(PlanStep.model_json_schema(), 1), "maxItems": 6})),
    MONTHLY: EVIDENCE_VALIDATOR,
    SALES: receipts.validator(receipts.SALES_RESULT),
    WINDOW: receipts.validator({"anyOf": [receipts.WINDOW, receipts.LIMITED_EVIDENCE]}),
    PRODUCTS: receipts.validator({"anyOf": [receipts.PRODUCTS, receipts.LIMITED_EVIDENCE]}),
}


def report_payload(report: Report) -> dict:
    payload = asdict(report)
    payload.pop("continuation")
    return payload


@dataclass
class ToolState:
    """Committed business observations carried between graph nodes, not tool or DB objects."""
    planned_tools: set[str] = field(default_factory=set)
    evidence: dict[str, Report] = field(default_factory=dict)
    latest: str | None = None
    serial: int = 0
    monthly_cache: dict[str, dict] = field(default_factory=dict)
    prerequisite_errors: dict[str, str] = field(default_factory=dict)
    scope_id: str | None = None
    skus: tuple[str, ...] | None = None
    catalogue: tuple[str, ...] | None = None
    window: dict | None = None
    daily_result: dict | None = None
    daily_key: str | None = None
    fiscal_pending: dict | None = None
    # Decode completed histories from before the tool cutover without restoring old receipts.
    campaign_evidence: InitVar[object | None] = None
    window_id: InitVar[object | None] = None
    window_key: InitVar[object | None] = None
    window_dates: InitVar[object | None] = None
    sales_id: InitVar[object | None] = None
    actuals: InitVar[object | None] = None
    sales_result: InitVar[object | None] = None
    comparison_result: InitVar[object | None] = None
    pending_comparison: InitVar[object | None] = None
    fiscal_window: InitVar[object | None] = None
    fiscal_result: InitVar[object | None] = None

    @property
    def pending_report(self) -> bool:
        return ((self.window is not None or self.scope_id is not None) and self.daily_result is None
                and self.latest not in self.prerequisite_errors.values())


class RequestTools:
    def __init__(self, question: str, year: int, data: DemoData, monthly: Callable[[Intent], Report],
                 show_model_plan: PlanPreview = lambda steps, updated: None, *, today: date | None = None,
                 aliases: dict[str, str] | None = None):
        self.question, self.year, self.data = question, year, data
        self.today, self.aliases = today or date.today(), aliases or {}
        self.monthly, self.show_model_plan = monthly, show_model_plan
        self.state = ToolState()
        self.tools = {tool.name: tool for tool in (
            StructuredTool.from_function(self.submit_plan, args_schema=PlanArgs,
                                         description="展示并记录执行计划，不查数。"),
            StructuredTool.from_function(self.query_demo_data, args_schema=MonthlyArgs,
                                         description="返回自然月销售汇总或已登记术语的定义。"),
            StructuredTool.from_function(self.resolve_sales_window, args_schema=WindowArgs,
                                         description="按业务日历解析本期和可选基期，返回日期、来源及窗口句柄，不读取销售。"),
            StructuredTool.from_function(self.get_delivery_products, args_schema=ProductsArgs,
                                         description="查询外卖适售商品范围，返回商品列表和范围句柄，不读取成交实绩。"),
            StructuredTool.from_function(self.query_daily_sales, args_schema=DailyArgs,
                                         description="按单日或已核验窗口及地区、商品、渠道、指标汇总日销售，返回实绩及可选对比。"),
            StructuredTool.from_function(self.finish_report, args_schema=FinishArgs,
                                         description="用正文与证据 ID 提交报告；系统附上事实和来源并核验正文。"),
        )}

    def definitions(self) -> list[dict]:
        return [{"name": tool.name, "description": tool.description,
                 "input_schema": tool.get_input_schema().model_json_schema()} for tool in self.tools.values()]

    def prepare_batch(self, calls: dict[str, dict]) -> None:
        actions = calls.keys()
        if PLAN in actions and len(actions) != 1:
            raise ValueError("计划必须单独一轮提交；本批未读取业务数据。")
        if len(actions) > 1 and actions != {WINDOW, PRODUCTS}:
            raise ValueError("本批未执行：只有活动窗口和外卖商品可以同批；销量须等待句柄。")
        window = WindowArgs.model_validate(calls[WINDOW]) if WINDOW in actions else None
        if (window is not None and window.kind == "fiscal_week" and (window.require_comparison or window.comparison)
                and WINDOW not in self.state.planned_tools):
            raise ValueError("财务周对比须先单独提交并展示计划；基期未确认也先展示计划，再核验时间条件。")
        if PRODUCTS in actions:
            if not actions <= self.state.planned_tools:
                raise ValueError("请先单独提交并展示覆盖适售目录的计划。")
            products = ProductsArgs.model_validate(calls[PRODUCTS])
            self._product_labels(products.products)
            if window is not None:
                if window.kind != "campaign":
                    raise ValueError("只有活动窗口可以和外卖适售目录同批。")
                self._campaign_reference(window)
        if MONTHLY in actions:
            MonthlyArgs.model_validate(calls[MONTHLY])
        if SALES in actions:
            args = DailyArgs.model_validate(calls[SALES])
            if args.window_id is not None:
                self._get_window(args.window_id)
            if args.scope_id is not None and args.scope_id != self.state.scope_id:
                raise ValueError("不接受已失效或不属于本次请求的商品范围句柄。")

    def submit_plan(self, steps: list[PlanStep], delivery_ref: DeliveryRef | None = None) -> dict:
        planned = {name for step in steps for name in step.tools}
        if PRODUCTS in planned:
            if delivery_ref is None or delivery_ref not in self.question:
                raise ValueError("外卖适售计划需要本轮明确的渠道依据；活动名不能代替渠道。")
            if not {WINDOW, SALES, FINISH} <= planned:
                raise ValueError("活动外卖计划须覆盖活动窗口、适售商品、销量和报告。")
        self.show_model_plan(tuple(step.action for step in steps), bool(self.state.planned_tools))
        self.state.planned_tools = planned
        return {"status": "plan_displayed", "requires_confirmation": False,
                "steps": [step.model_dump() for step in steps]}

    def invoke(self, name: str, arguments: dict) -> dict | ReportDraft:
        before = deepcopy(self.state)
        try:
            result = self._invoke(name, arguments)
            if name == FINISH:
                if not isinstance(result, ReportDraft):
                    raise receipts.ToolResultError("报告工具没有返回草稿。")
                receipts.validated_json(DRAFT_VALIDATOR, {"reply": asdict(result.reply), "evidence": {
                    key: report_payload(report) for key, report in result.evidence.items()
                }})
            else:
                receipts.validated_json(RESULT_VALIDATORS[name], result)
            return result
        except receipts.ToolResultError:
            # Do not publish evidence, cached results or handles written by an invalid tool call.
            self.state = before
            raise

    def _invoke(self, name: str, arguments: dict) -> dict | ReportDraft:
        try:
            with tracing_context(enabled=False):
                result = self.tools[name].invoke(arguments)
        except (CampaignIssue, SourceCapabilityError) as exc:
            report = campaign_failure(self.data, exc)
            if name == SALES:
                self._discard_daily()
                result = self._record(report)
                self.state.daily_result = result
            else:
                self._clear_error(name)
                result = self._record(report)
                if name in (WINDOW, PRODUCTS):
                    self.state.prerequisite_errors[name] = result["evidence_id"]
            return result
        self._clear_error(name)
        return result

    def _clear_error(self, name: str) -> None:
        if key := self.state.prerequisite_errors.pop(name, None):
            self._forget(key)

    def _forget(self, key: str) -> None:
        self.state.evidence.pop(key, None)
        if self.state.latest == key:
            self.state.latest = next(reversed(self.state.evidence), None)

    def _record(self, report: Report) -> dict:
        state = self.state
        key = f"e{state.serial + 1}"
        result = {"status": report.status, "evidence_id": key, "report": report_payload(report)}
        receipts.validated_json(EVIDENCE_VALIDATOR, result)
        state.serial += 1
        state.evidence[key] = report
        state.latest = key
        return result

    def _discard_daily(self) -> None:
        if self.state.daily_result is not None:
            self._forget(self.state.daily_result["evidence_id"])
        self.state.daily_key = self.state.daily_result = None

    def query_demo_data(self, **params) -> dict:
        intent = Intent.parse(params, self.question)
        if intent.kind in ("actuals", "why") and not intent.unsupported:
            if intent.product and intent.product.casefold() in self.data.event_names and not intent.period:
                raise ValueError("活动不是月报对象，请先解析活动窗口再查日销售。")
            stores = {store.casefold() for store in self.data.stores if mentions_store(self.question, store)}
            if stores and stores != {(intent.store or "").casefold()}:
                raise ValueError("查询没有保留原话的单店范围，请在 store 中明确指定门店，不能放宽范围。")
        cache = self.state.monthly_cache
        key = json.dumps(asdict(intent), ensure_ascii=False, sort_keys=True)
        if key not in cache:
            cache[key] = self._record(self.monthly(intent))
        return cache[key]

    def _campaign_reference(self, args: WindowArgs) -> tuple[str, int, int | None]:
        event = campaign_event(self.data, activity_reference(args.event, self.question))
        year, base = campaign_years(self.question, self.year, args.year_ref, args.comparison, args.baseline)
        return event, year, base

    def _product_labels(self, products: list[str] | None) -> tuple[str, ...] | None:
        return tuple(activity_reference(product, self.question) for product in products) if products else None

    def get_delivery_products(self, products: list[str] | None = None) -> dict:
        state = self.state
        labels = self._product_labels(products)
        try:
            if state.catalogue is None:
                state.catalogue = self.data.delivery_products()
            skus = campaign_skus(self.data, state.catalogue, labels)
        except (CampaignIssue, OSError, ValueError, csv.Error):
            self._discard_daily()
            state.scope_id = state.skus = None
            raise
        if state.scope_id is None or skus != tuple(state.skus):
            self._discard_daily()
            state.skus, state.scope_id = skus, f"scope_{uuid4().hex}"
        return {"status": "ok", "scope_id": state.scope_id, "skus": state.skus, "source": "data/delivery_products.csv"}

    def _save_window(self, contract: dict, args: WindowArgs) -> dict:
        state = self.state
        contract["comparison"] = ({"relation": args.comparison, "inferred": args.comparison_inferred}
                                  if args.comparison is not None else None)
        if state.window is None or any(state.window.get(key) != value for key, value in contract.items()):
            self._discard_daily()
            state.window = {"window_id": f"window_{uuid4().hex}", **contract}
        state.fiscal_pending = None
        return {key: value for key, value in state.window.items() if key != "inherited_question"} | {"status": "ok"}

    def resolve_sales_window(self, **params) -> dict:
        args = WindowArgs.model_validate(params)
        if args.kind == "fiscal_week":
            return self._fiscal_time(args)
        event, year, base_year = self._campaign_reference(args)
        self.state.fiscal_pending = None
        if args.require_comparison and base_year is None:
            self._discard_daily()
            self.state.window = None
            issue = self._record(Report("needs_input", (), ("请确认活动比较基期，例如去年同期。未读取销售实绩。",),
                                        "来源：data/campaign_windows.csv。"))
            return issue
        try:
            first, last = campaign_window(self.data, event, year)
        except (OSError, ValueError, csv.Error):
            self._discard_daily()
            self.state.window = None
            raise
        base, note = None, None
        if base_year is not None:
            try:
                start, end = campaign_window(self.data, event, base_year)
                base = [event, str(start), str(end)]
            except ValueError as exc:
                note = f"无法完成所请求的对比：{campaign_failure(self.data, exc).notes[0]}"
        return self._save_window({"kind": args.kind, "current": [event, str(first), str(last)], "baseline": base,
                                  "baseline_note": note, "sources": ["data/business_terms.csv", "data/campaign_windows.csv"],
                                  "inherited_question": None}, args)

    def _fiscal_time(self, args: WindowArgs) -> dict:
        state = self.state
        pending = state.fiscal_pending or {}
        period, comparison = args.period, args.comparison
        inherit = (bool(pending.get("question")) and comparison is not None
                   and (period is None or (period not in self.question
                                          and (period == pending.get("week") or period in pending["question"]))))
        if period is not None and not inherit and period not in self.question:
            raise ValueError("本期财务周必须对应原话；只补基期时可省略上次的本期。")
        request_question = pending["question"] if inherit else self.question
        period = pending["week"] if inherit else period
        state.fiscal_pending = None
        source = "财务日历：data/fiscal_weeks.csv。"

        def stop(status: str, note: str, facts: tuple[str, ...] = ()) -> dict:
            self._discard_daily()
            state.window = None
            return self._record(Report(status, facts, (note,), source))

        if not period:
            return stop("needs_input", "请明确本期财务周，例如上个财务周或已登记周编号。")
        try:
            weeks = self.data.fiscal_weeks()
        except ValueError as exc:
            return stop("insufficient_data", f"财务日历无法核验：{public_data_error(self.data, exc)}")

        def preceding(anchor: date) -> str | None:
            return next((week for week, (_, end) in weeks.items() if end + timedelta(days=1) == anchor), None)

        def registered(ref: str) -> str | None:
            return next((week for week in weeks if week.casefold() == ref.casefold()), None)

        if period in ("上个财务周", "上一个财务周", "上一财务周"):
            anchor = next((start for start, end in weeks.values() if start <= self.today <= end), None)
            current = preceding(anchor) if anchor is not None else None
        else:
            current = registered(period)
        if current is None or weeks[current][1] >= self.today:
            return stop("insufficient_data", "日历中没有匹配的已结束财务周，不使用自然周代替。")
        start, end = weeks[current]
        fact = (f"{current}（{start} 至 {end}）",)
        baseline = None
        def ask_baseline(note: str) -> dict:
            result = stop("needs_input", note, fact)
            state.fiscal_pending = {"week": current, "question": request_question, "evidence_id": result["evidence_id"]}
            return result

        if comparison is None and args.require_comparison:
            return ask_baseline("请确认基期：前一财务周，还是已登记的周编号？未读取销售实绩。")
        if comparison == "previous_year":
            return ask_baseline("财务日历未登记同比的可比周映射，请指定基期周编号。")
        if comparison is not None:
            base = preceding(start) if comparison == "previous_period" else registered(args.baseline)
            if base is None or weeks[base][1] >= start:
                return ask_baseline("没有可用的比较周，请指定早于本期且已登记的财务周。")
            base_start, base_end = weeks[base]
            baseline = [base, str(base_start), str(base_end)]
        return self._save_window({"kind": args.kind, "current": [current, str(start), str(end)], "baseline": baseline,
                                  "baseline_note": None, "sources": ["data/fiscal_weeks.csv"],
                                  "inherited_question": request_question if inherit else None}, args)

    def _get_window(self, window_id: str) -> dict:
        window = self.state.window
        if window is None or window_id != window["window_id"]:
            raise ValueError("日销售需要本次已回传且仍有效的时间句柄。")
        return window

    def _confirmed_day(self, selected: str) -> str:
        candidates = set(re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", self.question))
        for year, month, day in re.findall(r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", self.question):
            try:
                candidates.add(date(int(year) if year else self.year, int(month), int(day)).isoformat())
            except ValueError as exc:
                raise CampaignIssue("needs_input", "原话中的日期无效，请指定一个有效日期。") from exc
        if not candidates:
            for labels, days_ago in ((('今天', '今日'), 0), (('昨天', '昨日'), 1)):
                if any(label in self.question for label in labels):
                    candidates.add(str(self.today - timedelta(days=days_ago)))
        if candidates != {selected}:
            raise CampaignIssue("needs_input", "所查日期必须与原话中的唯一明确单日一致；不能代替活动或财务周。")
        return selected

    def daily_contract(self, args: DailyArgs) -> dict:
        if args.unsupported:
            raise CampaignIssue("unsupported", "不支持所指定的限制，不扩大查询。")
        if args.window_id is not None:
            window = self._get_window(args.window_id)
        else:
            day = self._confirmed_day(args.day)
            window = {"kind": "day", "current": ["", day, day], "baseline": None}
        inherited = window.get("inherited_question") or ""
        scope_text = f"{self.question}\n{inherited}"
        stated_regions = ({area for area in self.data.regions if area in self.question}
                          or {area for area in self.data.regions if area in inherited})
        if (args.region is not None and args.region not in self.data.regions) or (stated_regions and stated_regions != {args.region}):
            raise CampaignIssue("needs_input", "请保留原问指定的唯一地区，不能扩大为全区。")
        store_requested = args.store is not None or any(mentions_store(scope_text, store) for store in self.data.stores)
        campaign_delivery = window["kind"] == "campaign" and args.channel == "delivery"
        if campaign_delivery and not any(word in self.question for word in ("外卖", "外送")):
            raise CampaignIssue("needs_input", "活动时段不是渠道，只有本轮明确限定外卖才查活动外卖。")
        if window["kind"] == "campaign" and self.state.scope_id and not campaign_delivery:
            raise CampaignIssue("needs_input", "当前适售范围只用于活动外卖，不能替代全渠道查询。")
        if campaign_delivery and (args.scope_id is None or args.scope_id != self.state.scope_id):
            raise ValueError("活动外卖需要本次有效的适售商品范围句柄。")
        if args.scope_id is not None and not campaign_delivery:
            raise ValueError("只在活动外卖查询中使用适售商品句柄。")
        if args.breakdown and (args.channel != "all" or window.get("baseline") is None):
            raise CampaignIssue("needs_input", "渠道贡献需要全渠道和已核验的两期窗口。")

        skus, subject = tuple(self.data.products), "全部商品"
        if campaign_delivery:
            skus, subject = tuple(self.state.skus), "适售商品"
        if args.product is not None:
            if args.product not in scope_text:
                raise ValueError("所查商品必须对应用户原话。")
            alias = self.aliases.get(args.product.casefold())
            matches = {alias} if alias else self.data.subject_matches(args.product)
            if len(matches) != 1:
                raise CampaignIssue("needs_input", "无法确认商品；请指定唯一的商品、SKU 或品类。")
            target = next(iter(matches))
            selected = self.data.categories.get(target, (target,))
            if campaign_delivery and set(selected) != set(skus):
                raise ValueError("指定商品与已核验的适售范围不一致。")
            skus = selected
            subject = target if target in self.data.categories else f"{self.data.products[target].name}（{target}）"
        elif not campaign_delivery and any(name in scope_text.casefold() for name in self.data.subjects):
            raise CampaignIssue("needs_input", "请保留原问指定的商品或品类，不能扩大为全部商品。")
        labels = args.metrics
        if labels is None and inherited:
            labels = [name for name in self.data.metric_names if name in inherited] or None
        metrics = campaign_metrics(self.data, tuple(labels) if labels else None)
        filters = tuple(name for name, enabled in (("sku", args.product is not None or campaign_delivery),
                                                   ("region", args.region is not None), ("store", store_requested),
                                                   ("channel", args.channel != "all")) if enabled)
        selection = self.data.select_sales_source(window["kind"], metrics, filters=filters,
                                                  groups=("channel",) if args.breakdown else (),
                                                  compare=bool(window.get("baseline") or window.get("baseline_note")))
        return {"window": window, "skus": skus, "subject": subject, "region": args.region, "channel": args.channel,
                "metrics": [metric.name for metric in metrics], "breakdown": args.breakdown, "eligible_only": campaign_delivery,
                "source_selection": selection}

    def approval_scope(self, calls: dict[str, dict]) -> dict | None:
        if SALES not in calls:
            return None
        contract = self.daily_contract(DailyArgs.model_validate(calls[SALES]))
        window = contract.pop("window")
        return {"current": window["current"], "baseline": window.get("baseline"),
                "comparison": window.get("comparison"), "baseline_note": window.get("baseline_note"),
                **contract, "skus": list(contract["skus"])}

    def query_daily_sales(self, **params) -> dict:
        contract = self.daily_contract(DailyArgs.model_validate(params))
        key = json.dumps(contract, ensure_ascii=False, sort_keys=True)
        if key != self.state.daily_key:
            self._discard_daily()
            contract["metrics"] = campaign_metrics(self.data, tuple(contract["metrics"]))
            self.state.daily_result = self._record(window_sales_report(self.data, **contract))
            self.state.daily_key = key
        return self.state.daily_result

    def finish_report(self, evidence_ids: list[str], narrative: str) -> ReportDraft:
        state = self.state
        if state.pending_report:
            raise ValueError("尚未取得对应窗口和范围的销售实绩，请继续查证。")
        if state.latest is None or state.latest not in evidence_ids or any(key not in state.evidence for key in evidence_ids):
            raise ValueError("请只引用已回传的有效证据 ID，并包含最新查询的 ID。")
        reports = {key: state.evidence[key] for key in dict.fromkeys(evidence_ids)}
        status = state.evidence[state.latest].status
        if status == "complete" and any(report.status != "complete" for report in reports.values()):
            status = "partial"
        verified = "\n\n".join(report.render() for report in reports.values())
        return ReportDraft(Reply(status, f"{narrative}\n\n核验数据与来源：\n{verified}"), reports)
