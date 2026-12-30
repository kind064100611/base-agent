"""LangChain tools and the verified state of one online request."""
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass, field, replace
from datetime import date, timedelta
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
from typing import Annotated, Callable, Literal
from unicodedata import category
from uuid import uuid4

from langchain_core.tools import StructuredTool
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agent import (INHERIT_FIELDS, CampaignIssue, Intent, IntentError, PlanPreview, Report, Reply, campaign_event,
                   campaign_failure, campaign_metrics, campaign_skus, campaign_window, mentions_store,
                   public_data_error, window_sales_report)
from campaign import PRODUCTS, activity_reference, campaign_years
from data import DEFAULT_DATA, BusinessData, SourceCapabilityError
from query_scope import NEEDS_BASELINE
from support_rag import (Collection, DATA_NOTICE, MAX_SEARCH_QUERIES, MAX_SEARCH_QUERY_LENGTH,
                         SupportKnowledge, Waybill)
import tool_results as receipts

MONTHLY = "query_sales_data"
FINISH = "finish_report"
PLAN = "submit_plan"
WINDOW = "resolve_sales_window"
SALES = "query_daily_sales"
WAYBILL = "lookup_waybill"
MY_WAYBILLS = "list_my_waybills"
SUPPORT_SEARCH = "search_support_docs"
CASE_CHECK = "verify_support_case"
BUSINESS_RULE = "get_business_rule"
ROUTE = "route_request"
SALES_PLAN_TOOLS = {MONTHLY, WINDOW, PRODUCTS, SALES, FINISH}
UNMATCHED_INTENTS = {"general", "unmatched_business", "clarify"}
RuleId = Annotated[str, StringConstraints(pattern=receipts.RULE_ID["pattern"])]
LOOKUP_RULES_PATH = DEFAULT_DATA / "business_rules.json"
MAX_SUPPORT_SEARCHES = 2
SUPPORT_SEARCH_LIMIT = "本轮资料检索已达上限；用有效证据收尾，缺条款就说明缺口。"
DeliveryRef = Literal["外卖", "外送"]
Labels = Annotated[list[str], Field(min_length=1)]


def _explicit_references(text: str):
    # Check literal identifiers and ISO references, not the meaning of the question.
    for visible, chars in groupby(text, lambda char: char.isascii() and (char.isalnum() or char in "-_")):
        if visible:
            yield "".join(chars)


def _single_waybill_reply(text: str) -> str | None:
    # Ignore surrounding punctuation on a reply that is still just one identifier.
    number = text.strip().upper()
    while number and category(number[0]).startswith("P"):
        number = number[1:].lstrip()
    while number and category(number[-1]).startswith("P"):
        number = number[:-1].rstrip()
    if number.startswith("WB-") and len(number) == 7 and number[3:].isascii() and number[3:].isdigit():
        return number
    return None


def _iso_day(value: str) -> date | None:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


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


class WaybillArgs(Args):
    number: str = Field(min_length=1, max_length=32, description="用户本轮明确提供的 WB-xxxx 运单号。")


class MyWaybillsArgs(Args):
    """The current customer comes from the host, never the model."""


class SupportSearchArgs(Args):
    collection: Collection = Field(description="policy 核验适用的理赔规则；help 查办理流程及帮助说明。")
    queries: Annotated[list[Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_SEARCH_QUERY_LENGTH)]], Field(
            min_length=1, max_length=MAX_SEARCH_QUERIES,
            description="一次提供一至三个互补的检索词；工具合并子块结果并补取关联的完整父条款。")]

    as_of: str | None = Field(None, description="公共资料查询：从本轮已确认的适用日期中选择一天；多个日期分别查。只有一个日期时可省略。个案政策日期由本单和规则决定。")
    waybill_evidence: str | None = Field(None, description="已选业务流程中当前单笔运单工具返回的证据 ID。")


class RouteArgs(Args):
    intent: RuleId = Field(description="匹配 business_rule_catalog 中的规则 ID。非业务用 general；业务规则确实未匹配用 unmatched_business；无法区分规则适用范围时用 clarify。")
    waybill_number: Annotated[str, Field(pattern=r"(?i)^WB-[0-9]{4}$")] | None = Field(
        None, description="仅填写用户本轮明确提供、欲查询的唯一运单号。不使用历史或工具返回的单号；缺少或不唯一时留空。")
    policy_dates: Annotated[list[str], Field(max_length=MAX_SUPPORT_SEARCHES)] | None = Field(None,
        description="support_info 必填。理解原问中的日期（含中文或相对日期），给出各适用日 YYYY-MM-DD；未限定日期用空数组。多于两天时请分轮查询。")


class BusinessRuleArgs(Args):
    rule_id: RuleId = Field(description="本轮 route_request 回执中已匹配的规则 ID。")


class CheckAssessment(Args):
    check: RuleId = Field(description="本轮已加载规则中声明的凭证要求 ID。")
    decision: Literal["met", "missing", "blocked"] = Field(description="符合、证据不足、不符合。条件不适用时说明理由并标为 met。")
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]


class CaseCheckArgs(Args):
    waybill_evidence: str = Field(description="本轮单笔运单结果的证据 ID。")
    policy_evidence_ids: Annotated[list[str], Field(min_length=1, max_length=8,
        description="一次或多次查询取得的适用条款证据 ID；必须属于同一票、同一规则和同一适用日期。")]
    assessments: Annotated[list[CheckAssessment], Field(
        min_length=1, description="根据规则、适用条款和 case_facts 逐项判断，每个要求恰好一项。")]



class FinishArgs(Args):
    evidence_ids: Labels = Field(description="按顺序提交已回传的证据 ID，必须含最新证据。")
    narrative: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)] = Field(
        description="给用户的报告正文，说明结论与缺口，不另编数字或改变口径。系统附上证据和来源。")


@dataclass(frozen=True)
class ReportDraft:
    reply: Reply
    evidence: dict[str, Report]
    business_rule: dict | None = None
    continued_from: str | None = None


class ReportReview(Args):
    approved: bool
    scope_matches: bool
    issue: str = Field(description="不通过时说明具体的范围、数值、单位、证据或遗漏；通过时留空。")


class PlanAction(Args):
    action: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160,
                                             pattern=r"^[^\x00-\x1f\x7f-\x9f]+$")]


class PlanStep(PlanAction):
    tools: Annotated[list[Literal[MONTHLY, WINDOW, PRODUCTS, SALES, FINISH, MY_WAYBILLS, WAYBILL, SUPPORT_SEARCH, CASE_CHECK]],
                     Field(min_length=1, max_length=2)]


class PlanArgs(Args):
    steps: Annotated[list[PlanStep], Field(min_length=1, max_length=6,
                                          description="向用户展示的有序行动；不含未核验数字。")]
    delivery_ref: DeliveryRef | None = Field(None, description="计划使用适售目录时，提供用户明确限定外卖渠道的原话依据。")


EVIDENCE_VALIDATOR = receipts.validator(receipts.EVIDENCE)
DRAFT_VALIDATOR = receipts.validator(receipts.DRAFT)
RULE_CATALOG_VALIDATOR = receipts.validator(receipts.RULE_CATALOG)
LOOKUP_RULE_VALIDATOR = receipts.validator(receipts.LOOKUP_RULE_DOCUMENT)
CASE_RULE_VALIDATOR = receipts.validator(receipts.CASE_RULE_DOCUMENT)
RESULT_VALIDATORS = {
    PLAN: receipts.validator(receipts.obj(status={"const": "plan_displayed"}, requires_confirmation={"const": False},
                                          steps={**receipts.array(PlanStep.model_json_schema(), 1), "maxItems": 6},
                                          rule_id=receipts.nullable(receipts.NONEMPTY), rule_source=receipts.nullable(receipts.TEXT))),
    MONTHLY: EVIDENCE_VALIDATOR,
    WAYBILL: EVIDENCE_VALIDATOR,
    MY_WAYBILLS: EVIDENCE_VALIDATOR,
    SUPPORT_SEARCH: EVIDENCE_VALIDATOR,
    CASE_CHECK: EVIDENCE_VALIDATOR,
    ROUTE: receipts.validator(receipts.obj(status={"const": "intent_selected"},
                                           intent=RouteArgs.model_json_schema()["properties"]["intent"],
                                           waybill_number=receipts.nullable(receipts.WAYBILL_NUMBER),
                                           policy_dates=receipts.nullable(receipts.array(receipts.DATE)),
                                           continued_from=receipts.nullable(receipts.NONEMPTY))),
    BUSINESS_RULE: receipts.validator(receipts.BUSINESS_RULE),
    SALES: receipts.validator(receipts.SALES_RESULT),
    WINDOW: receipts.validator({"anyOf": [receipts.WINDOW, receipts.LIMITED_EVIDENCE]}),
    PRODUCTS: receipts.validator({"anyOf": [receipts.PRODUCTS, receipts.LIMITED_EVIDENCE]}),
}


def _read_rule_file(path: Path) -> dict[str, dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        receipts.validated_json(RULE_CATALOG_VALIDATOR, rows)
    except (OSError, ValueError, receipts.ToolResultError) as exc:
        raise IntentError(f"无法读取业务规则目录：{path.name}。") from exc
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() & UNMATCHED_INTENTS:
        raise IntentError(f"业务规则目录包含重复或保留的 ID：{path.name}。")
    return indexed


def report_payload(report: Report) -> dict:
    payload = asdict(report)
    payload.pop("continuation")
    for field in ("retrieval", "domain", "waybill_number", "waybill_revision", "case_facts", "policy_basis", "case_check"):
        if payload[field] is None:
            payload.pop(field)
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
    request_intent: str | None = None
    requested_waybill: str | None = None
    loaded_business_rule: dict | None = None
    support_list_evidence: str | None = None
    support_searches: int = 0
    invalid_evidence: dict[str, str] = field(default_factory=dict)
    policy_dates: tuple[str, ...] | None = None
    pending_case: dict[str, str] | None = None
    continued_from: str | None = None
    # Decode completed histories from before the tool cutover without restoring old receipts.
    loaded_support_rule: InitVar[dict | None] = None
    support_workflow: InitVar[str | None] = None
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
    def __init__(self, question: str, year: int, data: BusinessData, monthly: Callable[[Intent], Report],
                 show_model_plan: PlanPreview = lambda steps, updated: None, *, today: date | None = None,
                 aliases: dict[str, str] | None = None, support: SupportKnowledge | None = None,
                 customer: str | None = None):
        self.question, self.year, self.data = question, year, data
        self.support, self.customer = support, customer
        self.case_rules_path = support.root / "case_rules.json" if support is not None else None
        lookups = _read_rule_file(LOOKUP_RULES_PATH)
        cases = _read_rule_file(self.case_rules_path) if self.case_rules_path is not None else {}
        if lookups.keys() & cases.keys():
            raise IntentError("查询规则和个案规则的 ID 不得重复。")
        self.case_rule_ids = frozenset(cases)
        self.rule_scopes = {key: rule["goal"] for key, rule in (lookups | cases).items()}
        self.today, self.aliases = today or date.today(), aliases or {}
        self.monthly, self.show_model_plan = monthly, show_model_plan
        self.state = ToolState()
        self.tools = {tool.name: tool for tool in (
            StructuredTool.from_function(self.submit_plan, args_schema=PlanArgs,
                                         description="展示并记录执行计划，不查数。"),
            StructuredTool.from_function(self.query_sales_data, args_schema=MonthlyArgs,
                                         description="返回自然月销售汇总或已登记术语的定义。"),
            StructuredTool.from_function(self.resolve_sales_window, args_schema=WindowArgs,
                                         description="按业务日历解析本期和可选基期，返回日期、来源及窗口句柄，不读取销售。"),
            StructuredTool.from_function(self.get_delivery_products, args_schema=ProductsArgs,
                                         description="查询外卖适售商品范围，返回商品列表和范围句柄，不读取成交实绩。"),
            StructuredTool.from_function(self.query_daily_sales, args_schema=DailyArgs,
                                         description="按单日或已核验窗口及地区、商品、渠道、指标汇总日销售，返回实绩及可选对比。"),
            StructuredTool.from_function(self.finish_report, args_schema=FinishArgs,
                                         description="用正文与证据 ID 提交报告；系统附上事实和来源并核验正文。"),
            StructuredTool.from_function(self.route_request, args_schema=RouteArgs,
                                         description="根据完整问题声明本轮意图；不搜资料也不查数据。"),
            StructuredTool.from_function(self.get_business_rule, args_schema=BusinessRuleArgs,
                                         description="只读加载本轮匹配的已登记规则和版本。先加载规则，再规划；不查业务数据。"),
            StructuredTool.from_function(self.list_my_waybills, args_schema=MyWaybillsArgs,
                                         description="按宿主绑定的客户身份列出名下运单；不需要单号，须先提交计划。"),
            StructuredTool.from_function(self.lookup_waybill, args_schema=WaybillArgs,
                                         description="按本轮已核验运单号，精确查询本人名下的物流状态和保价标记。"),
            StructuredTool.from_function(self.search_support_docs, args_schema=SupportSearchArgs,
                                         description="混合检索并重排客服资料；个案查询传单笔证据，由程序锁定政策主题和适用日期。"),
            StructuredTool.from_function(self.verify_support_case, args_schema=CaseCheckArgs,
                                         description="提交模型根据规则、适用条款和运单凭证事实作出的逐项核查判断；不付款或改址。"),
        )}

    def available(self, ledger: ToolState) -> set[str]:
        allowed = {PLAN, MONTHLY, WINDOW, SALES} | ledger.planned_tools.intersection(SALES_PLAN_TOOLS)
        if self.support is not None:
            intent = ledger.request_intent
            if intent is None:
                return {ROUTE}
            if intent not in self.rule_scopes:
                return set()
            if ledger.loaded_business_rule is None:
                return {BUSINESS_RULE}
            if not ledger.planned_tools:
                return {PLAN}
            if intent == "sales":
                allowed = (ledger.planned_tools & SALES_PLAN_TOOLS) | {PLAN}
            elif intent == "support_info":
                allowed = {PLAN, SUPPORT_SEARCH}
            elif intent == "waybill":
                allowed = {PLAN, WAYBILL} if ledger.requested_waybill else {PLAN, MY_WAYBILLS}
            elif self.is_case_request(ledger):
                # A preview is not an execution allowlist; each tool checks its evidence when called.
                allowed = {PLAN} | self._case_tools(ledger)
            else:
                return set()
        if ledger.support_searches >= MAX_SUPPORT_SEARCHES:
            allowed.discard(SUPPORT_SEARCH)
        if ledger.latest is None or ledger.pending_report:
            allowed.discard(FINISH)
        else:
            allowed.add(FINISH)
        return allowed

    @staticmethod
    def _case_tools(ledger: ToolState) -> set[str]:
        return {WAYBILL, SUPPORT_SEARCH, CASE_CHECK} if ledger.requested_waybill else {MY_WAYBILLS}

    def is_case_request(self, ledger: ToolState) -> bool:
        return ledger.request_intent in self.case_rule_ids

    def awaiting_case_selection(self, ledger: ToolState) -> bool:
        return self.is_case_request(ledger) and ledger.requested_waybill is None

    def case_plan_tools(self, ledger: ToolState) -> set[str]:
        return self._case_tools(ledger) | {FINISH}

    def _can_list_waybills(self) -> bool:
        if self.is_case_request(self.state):
            return bool(self.state.planned_tools) and MY_WAYBILLS in self._case_tools(self.state)
        return MY_WAYBILLS in self.state.planned_tools

    def definitions(self) -> list[dict]:
        return [{"name": tool.name, "description": tool.description,
                 "input_schema": tool.get_input_schema().model_json_schema()} for tool in self.tools.values()]

    def prepare_batch(self, calls: dict[str, dict]) -> None:
        actions = calls.keys()
        if SUPPORT_SEARCH in actions and self.state.support_searches >= MAX_SUPPORT_SEARCHES:
            raise ValueError(SUPPORT_SEARCH_LIMIT)
        if PLAN in actions and len(actions) != 1:
            raise ValueError("计划必须单独一轮提交；本批未读取业务数据。")
        if len(actions) > 1 and actions != {WINDOW, PRODUCTS}:
            raise ValueError("本批未执行：只有活动窗口和外卖商品可以同批；有依赖的工具须等待前置结果。")
        if self.support is not None:
            if actions - self.available(self.state):
                raise ValueError("工具不适用于当前意图或阶段：先匹配规则，再加载规则和提交计划。")
            if self.state.request_intent in self.rule_scopes and BUSINESS_RULE not in actions:
                self._loaded_rule()
        if MY_WAYBILLS in actions and not self._can_list_waybills():
            raise ValueError("查询名下运单前，先单独展示包含列单的执行计划。")
        if WAYBILL in actions:
            number = WaybillArgs.model_validate(calls[WAYBILL]).number
            if number.upper() != self.state.requested_waybill:
                raise ValueError("只允许查询本轮用户明确提供的运单号。")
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
        if self.state.request_intent in (None, "sales") and planned - SALES_PLAN_TOOLS:
            raise ValueError("销售计划不能加入客服工具。")
        if self.state.request_intent == "sales" and not planned.intersection({MONTHLY, SALES}):
            raise ValueError("销售计划须包含实绩或口径查询。")
        if self.state.request_intent == "waybill" and planned - {FINISH, WAYBILL if self.state.requested_waybill else MY_WAYBILLS}:
            raise ValueError("运单查询计划只能使用当前选择允许的查单工具。")
        if self.state.request_intent == "support_info" and planned - {SUPPORT_SEARCH, FINISH}:
            raise ValueError("通用资料查询不能加入个案办理或查数工具。")
        if PRODUCTS in planned:
            if delivery_ref is None or delivery_ref not in self.question:
                raise ValueError("外卖适售计划需要本轮明确的渠道依据；活动名不能代替渠道。")
            if not {WINDOW, SALES, FINISH} <= planned:
                raise ValueError("活动外卖计划须覆盖活动窗口、适售商品、销量和报告。")
        loaded = self._loaded_rule() if self.state.request_intent in self.rule_scopes else None
        if self.is_case_request(self.state):
            allowed = self.case_plan_tools(self.state)
            if blocked := planned - allowed:
                raise ValueError(f"计划包含当前客服请求不能使用的工具：{'、'.join(sorted(blocked))}。"
                                 f"本轮可规划：{'、'.join(sorted(allowed))}。请重新提交只在本轮执行的计划。")
        self.show_model_plan(tuple(step.action for step in steps), bool(self.state.planned_tools))
        self.state.planned_tools = planned
        return {"status": "plan_displayed", "requires_confirmation": False, "rule_id": loaded["rule"]["id"] if loaded else None,
                "rule_source": loaded["source"] if loaded else None, "steps": [step.model_dump() for step in steps]}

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

    def resume_case_selection(self, previous: ToolState) -> dict[str, str] | None:
        # Only a reply containing the requested identifier alone can continue without reinterpreting a new task.
        number = _single_waybill_reply(self.question)
        pending = previous.pending_case
        if pending and pending["rule_id"] in self.case_rule_ids and number is not None:
            return {**pending, "waybill_number": number}
        return None

    def remember_case_selection(self, reply: Reply) -> None:
        state = self.state
        listed = state.evidence.get(state.support_list_evidence)
        if (reply.status == "needs_input" and self.is_case_request(state) and state.requested_waybill is None
                and state.latest == state.support_list_evidence and listed is not None and listed.status == "complete"):
            state.pending_case = {"rule_id": state.request_intent, "question": self.question}

    def route_request(self, intent: str, waybill_number: str | None = None, policy_dates: list[str] | None = None) -> dict:
        if self.state.request_intent is not None:
            raise ValueError("本轮意图已经确认。")
        pending = self.state.pending_case
        if pending:
            intent, waybill_number, policy_dates = pending["rule_id"], pending["waybill_number"], None
        if intent not in self.rule_scopes and intent not in UNMATCHED_INTENTS:
            raise ValueError("请从本轮规则目录选择规则 ID，或声明未匹配。")
        if intent == "support_info":
            if policy_dates is None or any(_iso_day(day) is None for day in policy_dates):
                raise ValueError("请先声明本轮所有资料适用日期；没有指定日期时请传空数组。")
            explicit_dates = {token for token in _explicit_references(self.question) if _iso_day(token) is not None}
            if explicit_dates - set(policy_dates):
                raise ValueError("不能忽略原问明确提供的适用日期。")
        elif policy_dates is not None:
            raise ValueError("仅公共资料查询需要声明适用日期。")
        if waybill_number is not None:
            if intent != "waybill" and intent not in self.case_rule_ids:
                raise ValueError("只有单票查询和业务核查可绑定运单号。")
            number = waybill_number.upper()
            reference = _single_waybill_reply(self.question) if pending else None
            references = {reference} if reference else {
                token.upper() for token in _explicit_references(self.question)
                if token.upper().startswith("WB-") and len(token) == 7 and token[3:].isdigit()
            }
            if number not in references:
                raise ValueError("该单号并非本轮用户明确提供的完整运单号。")
            if len(references) == 1:
                self.state.requested_waybill = number
        self.state.request_intent = intent
        if policy_dates is not None:
            self.state.policy_dates = tuple(dict.fromkeys(policy_dates)) or (str(self.today),)
        if pending:
            self.state.continued_from = pending["question"]
            self.state.pending_case = None
        return {"status": "intent_selected", "intent": intent, "waybill_number": self.state.requested_waybill,
                "policy_dates": self.state.policy_dates, "continued_from": self.state.continued_from}

    def rule_catalog(self) -> list[dict]:
        return [{"id": key, "scope": scope} for key, scope in self.rule_scopes.items()]

    def read_rule_receipt(self, rule_id: str) -> dict:
        case_rule = rule_id in self.case_rule_ids
        path = self.case_rules_path if case_rule else LOOKUP_RULES_PATH
        rule = _read_rule_file(path).get(rule_id)
        if rule is None:
            raise ValueError("当前目录找不到此规则，请发起新请求。")
        receipts.validated_json(CASE_RULE_VALIDATOR if case_rule else LOOKUP_RULE_VALIDATOR, rule)
        if case_rule:
            if rule["topics"].keys() != rule["checks"].keys():
                raise ValueError("客服规则须为每种适用情形声明政策主题和证据要求。")
            self.support.validate_policy_references(set(rule["topics"].values()), rule["required_sections"],
                                                    set(rule.get("policy_checks", {})))
        source = f"data/{'support/' if case_rule else ''}{path.name}#{rule_id}（{rule['version']}，合成）"
        return {"status": "rule_loaded", "source": source, "rule": rule}

    def _loaded_rule(self) -> dict:
        loaded = self.state.loaded_business_rule
        intent = self.state.request_intent
        if loaded is None or intent not in self.rule_scopes:
            raise ValueError("必须先取得本轮业务规则文档，再提交计划或查证。")
        if loaded != self.read_rule_receipt(intent):
            raise ValueError("已加载的业务规则与当前登记版本不符，请发起新请求。")
        return loaded

    def get_business_rule(self, rule_id: str) -> dict:
        if rule_id != self.state.request_intent or rule_id not in self.rule_scopes:
            raise ValueError("规则 ID 必须与本轮声明的业务意图一致。")
        if self.state.loaded_business_rule is not None:
            return self._loaded_rule()
        receipt = self.read_rule_receipt(rule_id)
        self.state.loaded_business_rule = receipt
        return receipt

    def _support_report(self, report: Report) -> dict:
        return self._record(replace(report, notes=(DATA_NOTICE, *report.notes), domain="support"))

    @staticmethod
    def _waybill_revision(item: Waybill) -> str:
        return sha256(item.model_dump_json().encode()).hexdigest()

    def _current_waybill_for(self, report: Report) -> Waybill:
        item = self.support.read_waybills().get(report.waybill_number)
        if item is None or item.owner != self.customer:
            raise ValueError("当前客户无权读取该票运单。")
        if report.waybill_revision != self._waybill_revision(item):
            raise ValueError("运单或货值记录已更新，请重新查单并使用新证据核查。")
        return item

    def validate_evidence(self, reports: dict[str, Report], *, ledger: ToolState | None = None) -> None:
        """Revalidate receipt provenance and dependencies without reading model messages."""
        state = self.state if ledger is None else ledger
        checked = set()

        def check(key: str, report: Report) -> None:
            if key in state.invalid_evidence:
                raise ValueError(state.invalid_evidence[key])
            if key in checked:
                return
            checked.add(key)
            try:
                if (report.retrieval is not None or report.waybill_revision is not None) and self.support is None:
                    raise ValueError("当前无法重新核验客服资料。")
                if report.retrieval is not None:
                    self.support.validate_retrieval(report.retrieval, self.customer)
                if report.waybill_revision is not None:
                    self._current_waybill_for(report)
                basis = report.case_check or report.policy_basis
                if basis:
                    for dependent in (basis["waybill_evidence"], *basis.get("policy_evidence_ids", ())):
                        original = state.evidence.get(dependent)
                        if original is None:
                            raise ValueError("找不到它依赖的原始证据。")
                        check(dependent, original)
            except (OSError, ValueError) as exc:
                detail = str(exc) if isinstance(exc, ValueError) else "证据来源当前不可用。"
                reason = f"证据 {key} 已失效：{detail}"
                if ledger is None:
                    state.invalid_evidence[key] = reason
                raise ValueError(reason) from exc

        for key, report in reports.items():
            check(key, report)

    def validate_draft(self, draft: ReportDraft) -> None:
        self.validate_evidence(draft.evidence)
        if self.state.loaded_business_rule is not None:
            self._loaded_rule()

    def _waybill_facts(self, items: list[Waybill], *, single: bool = False) -> dict:
        labels = {True: "已保价", False: "未保价", None: "未核实"}
        facts = tuple(f"{item.id}｜{item.status}｜最近扫描：{item.scanned_at}｜保价标记：{labels[item.declared_value]}。"
                      for item in items)
        sources = "、".join(f"data/support/waybills.json#{item.id}" for item in items)
        case_facts = None
        if single and self.is_case_request(self.state):
            item = items[0]
            case_facts = item.model_dump(mode="json", include={
                "stage", "incident", "incident_on", "delivered_on", "declared_value", "value_cents",
            })
            case_facts["proofs_present"] = {name: getattr(item, name) is not None for name in (
                "value_proof", "damage_proof", "opening_video", "delivery_proof", "loss_proof", "sender_approval",
            )}
        return self._support_report(Report("complete", facts,
            ("扫描状态不确认实际领取或赔付。",), f"来源：{sources}（合成）。",
            waybill_number=items[0].id if single else None,
            waybill_revision=self._waybill_revision(items[0]) if single else None, case_facts=case_facts))

    def list_my_waybills(self) -> dict:
        if not self._can_list_waybills():
            raise ValueError("请先展示查询名下运单的计划。")
        items = [item for item in self.support.read_waybills().values() if item.owner == self.customer]
        if self.customer is None:
            result = self._support_report(Report("needs_input", (), ("未绑定客户，请先从宿主配置客户身份。",), ""))
        elif not items:
            result = self._support_report(Report("insufficient_data", (), ("当前客户名下没有运单。",),
                                                 "来源：data/support/waybills.json（合成）。"))
        else:
            result = self._waybill_facts(sorted(items, key=lambda item: item.scanned_at, reverse=True))
        self.state.support_list_evidence = result["evidence_id"]
        return result

    def lookup_waybill(self, number: str) -> dict:
        if number.upper() != self.state.requested_waybill:
            raise ValueError("只允许查询本轮用户明确提供的运单号。")
        if self.customer is None:
            return self._support_report(Report("needs_input", (), ("未绑定客户，请先从宿主配置客户身份。",), "",
                                               waybill_number=number.upper()))
        item = self.support.read_waybills().get(number.upper())
        if item is None or item.owner != self.customer:
            return self._support_report(Report("insufficient_data", (), ("没有找到当前客户可查看的该运单。",),
                                               "来源：data/support/waybills.json（合成）。", waybill_number=number.upper()))
        return self._waybill_facts([item], single=True)

    def _case_rule(self) -> dict:
        if not self.is_case_request(self.state) or not self.state.planned_tools:
            raise ValueError("先加载本轮个案规则并展示核查计划。")
        return self._loaded_rule()

    def _case_subject(self, evidence_id: str) -> tuple[dict, Waybill]:
        rule = self._case_rule()
        if evidence_id in self.state.invalid_evidence:
            raise ValueError(self.state.invalid_evidence[evidence_id])
        report = self.state.evidence.get(evidence_id)
        number = self.state.requested_waybill
        if (report is None or report.status != "complete" or not number or report.waybill_number != number
                or report.case_facts is None or report.retrieval is not None or report.case_check is not None):
            raise ValueError("须使用本轮同一票、成功查询的单笔运单证据；列表或其他票证据不可替代。")
        return rule, self._current_waybill_for(report)

    def _policy_scope(self, rule: dict, item: Waybill) -> tuple[str | None, date | None]:
        key = "any" if "any" in rule["topics"] else item.incident
        day = self.today if rule["policy_date"] == "today" else item.incident_on
        return key, day

    def search_support_docs(self, collection: Collection, queries: list[str], as_of: str | None = None,
                            waybill_evidence: str | None = None) -> dict:
        if self.state.support_searches >= MAX_SUPPORT_SEARCHES:
            raise ValueError(SUPPORT_SEARCH_LIMIT)
        topic, basis = None, None
        if self.is_case_request(self.state):
            if collection != "policy" or not waybill_evidence:
                raise ValueError("本流程须用单笔运单证据查适用政策；帮助文档不能替代。")
            receipt, item = self._case_subject(waybill_evidence)
            rule = receipt["rule"]
            key, day = self._policy_scope(rule, item)
            basis = {"rule_id": rule["id"], "rule_version": rule["version"],
                     "waybill_number": item.id, "waybill_evidence": waybill_evidence}
            if key not in rule["topics"] or day is None or day > self.today:
                return self._support_report(Report("needs_input", (), ("本单缺少规则要求的案情类型或适用日期，先补核查记录。",),
                                                   receipt["source"], policy_basis=basis))
            if as_of is not None and as_of != str(day):
                raise ValueError("不得覆盖客服规则和运单事实确定的适用日期。")
            topic = rule["topics"][key]
        else:
            if waybill_evidence is not None:
                raise ValueError("先提交客服核查计划，再使用本单证据查政策。")
            dates = self.state.policy_dates or ()
            selected = dates[0] if len(dates) == 1 and as_of is None else as_of
            if selected not in dates:
                raise ValueError("请选择本轮已确认的一个适用日期；有多个日期请逐一查询。")
            day = date.fromisoformat(selected)
        self.state.support_searches += 1
        retrieval = self.support.search_many(collection, queries, day, customer=self.customer, topic=topic)
        matches = retrieval["matches"]
        if not matches:
            return self._support_report(Report("insufficient_data", (), ("没有找到达到阈值且日期有效的知识资料。",),
                                               f"适用日期：{day}；来源：data/support/documents.json（合成）。",
                                               retrieval=retrieval, policy_basis=basis))
        parents = {row["parent_id"]: row["text"] for row in retrieval["parent_contexts"]}
        facts = tuple(f"[{row['chunk_id']}] {' / '.join(row['title_path'])}：{parents.get(row['parent_id'], row['text'])}"
                      for row in matches)
        sources = "；".join(f"{row['source_uri']} [{row['chunk_id']}]（{row['document_version']}，生效于 {row['effective_at']}）"
                          for row in matches)
        missing = self.support.missing_policy_sections(retrieval, rule["required_sections"]) if basis else []
        notes = (f"本回执尚缺完整必需条款：{'、'.join(missing)}。可与同一票的其他政策回执合并核查。",) if missing else ()
        return self._support_report(Report("insufficient_data" if missing else "complete", facts, notes,
                                           f"适用日期：{day}；来源：{sources}。", retrieval=retrieval, policy_basis=basis))

    def verify_support_case(self, waybill_evidence: str, policy_evidence_ids: list[str],
                            assessments: list[CheckAssessment]) -> dict:
        receipt, item = self._case_subject(waybill_evidence)
        rule = receipt["rule"]
        key, day = self._policy_scope(rule, item)
        expected = {"rule_id": rule["id"], "rule_version": rule["version"],
                    "waybill_number": item.id, "waybill_evidence": waybill_evidence}
        if not policy_evidence_ids or len(policy_evidence_ids) != len(set(policy_evidence_ids)):
            raise ValueError("请提交至少一个政策证据 ID，且不能重复。")
        if key not in rule["topics"] or day is None:
            raise ValueError("没有足够的案情信息确认适用政策。")
        topic = rule["topics"][key]
        matches, parents, sources = {}, {}, []
        for evidence_id in policy_evidence_ids:
            report = self.state.evidence.get(evidence_id)
            retrieval = report.retrieval if report is not None else None
            if (report is None or report.status not in ("complete", "insufficient_data")
                    or report.policy_basis != expected or not retrieval or retrieval["collection"] != "policy"
                    or retrieval["as_of"] != str(day) or retrieval["topic"] != topic or not retrieval["matches"]):
                raise ValueError("需要本票、本规则、当期适用的已核验政策证据，不能使用其他票或普通帮助结果。")
            self.validate_evidence({evidence_id: report})
            if any(match["topic"] != topic for match in retrieval["matches"]):
                raise ValueError("政策片段与本票的主题不符。")
            matches.update((row["chunk_id"], row) for row in retrieval["matches"])
            parents.update((row["parent_id"], row) for row in retrieval["parent_contexts"])
            sources.append(report.source)
        combined = {"matches": list(matches.values()), "parent_contexts": list(parents.values())}
        if self.support.missing_policy_sections(combined, rule["required_sections"]):
            raise ValueError("已引用的政策回执合并后仍缺必需条款的完整正文，请补查。")
        expected_checks = set(rule["checks"][key])
        policy_checks = rule.get("policy_checks", {})
        for doc_id in {match["document_id"] for match in matches.values()}:
            expected_checks.update(policy_checks.get(doc_id, ()))
        if len(assessments) != len(expected_checks) or {entry.check for entry in assessments} != expected_checks:
            raise ValueError("必须对适用规则的每个凭证要求分别提交一项判断，不能缺项或重复。")
        decisions = {entry.decision for entry in assessments}
        outcome = "blocked" if "blocked" in decisions else "missing" if "missing" in decisions else "ready"
        facts = [f"运单 {item.id}｜{rule['id']} {rule['version']}｜适用日期 {day}"]
        if rule["id"] == "claim" and item.value_cents is not None:
            yuan, fen = divmod(item.value_cents, 100)
            facts.append(f"运单记录货值：{yuan}.{fen:02d} 元，不是核定赔付金额；凭证以逐项核查结果为准。")
        labels = {"met": "符合或不适用", "missing": "待补充", "blocked": "未通过"}
        facts.extend(f"{labels[entry.decision]}：{entry.reason}" for entry in assessments)
        if outcome == "ready":
            facts.append(rule["next_step"])
        else:
            facts.append("本次只核查，未提交、赔付或执行变更；缺凭证不等于拒赔。")
        sources = "；".join(dict.fromkeys((receipt["source"], *sources)))
        return self._support_report(Report("complete" if outcome == "ready" else "partial", tuple(facts), (),
                                           f"来源：{sources}", case_check={
                                               **expected, "policy_evidence_ids": policy_evidence_ids, "outcome": outcome,
                                               "assessments": [entry.model_dump() for entry in assessments],
                                           }))

    def query_sales_data(self, **params) -> dict:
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

    def _case_summary(self, reports: dict[str, Report]) -> tuple[str, str]:
        rule = self._case_rule()["rule"]
        number = self.state.requested_waybill
        if number is None:
            listed = reports.get(self.state.support_list_evidence)
            if listed is None or len(reports) != 1:
                raise ValueError("先引用本轮名下运单查询，再请用户明确选择单号。")
            if listed.status != "complete":
                return listed.status, "未取得可供选择的运单，未进行单票核查。"
            return "needs_input", "请回复要核查的一票运单号。系统不会替你选单。"
        latest = reports[self.state.latest]
        if latest.case_check is None:
            if len(reports) == 1 and latest.status in ("needs_input", "insufficient_data") and latest.waybill_number == number:
                return latest.status, "没有取得可核验的本单运单，不能判断此事项。"
            basis = latest.policy_basis
            if (len(reports) == 2 and latest.status in ("needs_input", "insufficient_data") and basis
                    and basis["rule_id"] == rule["id"] and basis["rule_version"] == rule["version"]
                    and basis["waybill_number"] == number and basis["waybill_evidence"] in reports):
                self._case_subject(basis["waybill_evidence"])
                return latest.status, "未核实适用条款，不能给出核查结论。"
            raise ValueError("未完成本单和适用条款的规则核验，不能提交结论。")
        checked = latest.case_check
        if checked["rule_id"] != rule["id"] or checked["rule_version"] != rule["version"] or checked["waybill_number"] != number:
            raise ValueError("核查结论与本轮运单或规则不符。")
        if set(reports) != {self.state.latest, checked["waybill_evidence"], *checked["policy_evidence_ids"]}:
            raise ValueError("提交时必须同时引用同一票的运单、政策和核查结果。")
        self._case_subject(checked["waybill_evidence"])
        return latest.status, "\n".join(latest.facts)

    def finish_report(self, evidence_ids: list[str], narrative: str) -> ReportDraft:
        state = self.state
        if state.pending_report:
            raise ValueError("尚未取得对应窗口和范围的销售实绩，请继续查证。")
        if state.latest is None or state.latest not in evidence_ids or any(key not in state.evidence for key in evidence_ids):
            raise ValueError("请只引用已回传的有效证据 ID，并包含最新查询的 ID。")
        reports = {key: state.evidence[key] for key in dict.fromkeys(evidence_ids)}
        self.validate_evidence(reports)
        if self.is_case_request(state):
            status, narrative = self._case_summary(reports)
        elif state.request_intent == "support_info":
            dates = set(state.policy_dates or ())
            consulted = {report.retrieval["as_of"] for report in reports.values() if report.retrieval is not None}
            if dates - consulted:
                raise ValueError("还未查完本轮确认的所有适用日期，请补查后再报告。")
            covered = {report.retrieval["as_of"] for report in reports.values()
                       if report.status == "complete" and report.retrieval is not None}
            if not covered:
                status, narrative = "insufficient_data", "未核实适用资料，不能给出条款结论。"
            elif dates - covered:
                status = "partial"
                narrative += f"\n没有查到适用资料的日期：{'、'.join(sorted(dates - covered))}。"
            else:
                status = "complete"
        else:
            status = state.evidence[state.latest].status
            if status == "complete" and any(report.status != "complete" for report in reports.values()):
                status = "partial"
        verified = "\n\n".join(report.render() for report in reports.values())
        lead = f"{DATA_NOTICE}\n\n" if any(report.domain == "support" for report in reports.values()) else ""
        rule = self._loaded_rule() if self.support is not None else self.read_rule_receipt("sales")
        return ReportDraft(Reply(status, f"{lead}{narrative}\n\n核验数据与来源：\n{verified}"), reports, rule, state.continued_from)
