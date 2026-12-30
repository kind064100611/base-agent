"""LangChain tools and the verified state of one online request."""
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass, field, replace
from datetime import date, timedelta
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Callable, Literal
from unicodedata import category
from uuid import uuid4

from langchain_core.tools import StructuredTool
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agent import (INHERIT_FIELDS, CampaignIssue, Intent, IntentError, PlanPreview, Report, Reply, campaign_event,
                   campaign_failure, campaign_metrics, campaign_skus, campaign_window, mentions_store,
                   public_data_error, window_sales_report)
from campaign import PRODUCTS, activity_reference
from data import DEFAULT_DATA, BusinessData, SourceCapabilityError
from query_scope import NEEDS_BASELINE
from rag_tool.knowledge import (Collection, MAX_SEARCH_QUERIES, MAX_SEARCH_QUERY_LENGTH, MAX_SECTION_READ,
                                SupportKnowledge)
import tool_results as receipts
from waybills import Waybill, read_waybills
from wiki_tool.navigation import lookup_page, validate_directory
from wiki_tool.wire_schema import WikiIndexArgs, WikiLookupArgs

if TYPE_CHECKING:
    from wiki_tool import PolicyWiki

MONTHLY = "query_sales_data"
FINISH = "finish_report"
PLAN = "submit_plan"
WINDOW = "resolve_sales_window"
SALES = "query_daily_sales"
WAYBILL = "lookup_waybill"
MY_WAYBILLS = "list_my_waybills"
SUPPORT_SEARCH = "search_support_docs"
SECTION_READ = "read_section_chunks"
WIKI_INDEX = "list_wiki_index"
WIKI_LOOKUP = "lookup_wiki"
CASE_CHECK = "verify_support_case"
BUSINESS_RULE = "get_business_rule"
ROUTE = "route_request"
SUPPORT_CASE = "support_case"
SALES_PLAN_TOOLS = {MONTHLY, WINDOW, PRODUCTS, SALES, FINISH}
UNMATCHED_INTENTS = {"general", "unmatched_business", "clarify"}
RuleId = Annotated[str, StringConstraints(pattern=receipts.RULE_ID["pattern"])]
LOOKUP_RULES_PATH = DEFAULT_DATA / "business_rules.json"
MAX_SUPPORT_SEARCHES = 2
MAX_SECTION_READS = 2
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
    year: Annotated[int, Field(ge=1, le=9999)] | None = Field(None, description="campaign 本期年份，由模型结合原问与当前日期归一化；未指定才省略。")
    period: str | None = Field(None, description="fiscal_week：已登记周编号，或用 previous_completed 表示上一个已结束财务周；明确只补充已有查询的基期时省略。")
    comparison: Literal["previous_period", "previous_year", "explicit"] | None = Field(
        None, description="相对本期的比较关系：前一个同类周期、去年可比周期或指定基期。可由意图推断；无比较则省略。")
    baseline: str | None = Field(None, description="仅 explicit 使用：财务周编号，或活动场次的四位年份。")
    comparison_inferred: bool = Field(False, description="比较关系来自合理默认而非用户明确指定时为 true。")
    require_comparison: bool = Field(False, description="此次需要基期而比较关系仍未确定时，返回待澄清。")

    @model_validator(mode="after")
    def time_kind(self):
        if self.kind == "campaign" and (not self.event or self.period is not None):
            raise ValueError("活动窗口需要 event，不能同时指定财务周。")
        if self.kind == "fiscal_week" and (self.event is not None or self.year is not None):
            raise ValueError("财务周不能同时指定活动或活动年份。")
        if (self.comparison == "explicit") != (self.baseline is not None):
            raise ValueError("仅指定基期时填写 baseline，且必须填写周编号或场次年份。")
        if self.comparison is None and self.comparison_inferred:
            raise ValueError("只有提供比较关系才能标记为推断。")
        return self


class ProductsArgs(Args):
    products: Labels | None = Field(None, description="只摘录本轮明确限定的适售商品；未限定使用整个外卖目录，不沿用历史商品。")


class DailyArgs(Args):
    day: str | None = Field(None, description="仅当原问查唯一单日，用模型理解原问后归一化的 YYYY-MM-DD；活动和财务周用 window_id。")
    window_id: str | None = Field(None, description="本次时间工具已回传的句柄，不是周编号或活动名。")
    scope_id: str | None = Field(None, description="可选的适售商品范围句柄，仅用于用户明确要求按适售目录筛选的活动外卖查询；活动窗口和外卖成交渠道本身不要求此字段。")
    product: str | None = Field(None, description="原话中的商品、品类、SKU 或别名；未指定为全部商品。")
    region: str | None = Field(None, description="明确指定的已登记地区；省略则不加地区过滤，按数据源实际覆盖汇总。")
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
    collection: Collection = Field(description="只接受 help，用于查办理流程及帮助说明。")
    queries: Annotated[list[Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_SEARCH_QUERY_LENGTH)]], Field(
            min_length=1, max_length=MAX_SEARCH_QUERIES,
            description="一次提供一至三个互补的检索词；返回最相关小节的有序初始窗口。缺同节的信息才用游标续读，缺其他节则重新检索。")]

    as_of: str | None = Field(None, description="公共资料查询从本轮确认的日期中选一天；只有一个日期时可省略。个案按核查当天读取，无须填写。")


class SectionReadArgs(Args):
    evidence_id: str = Field(description="本轮检索或续读取到该小节的证据 ID。")
    parent_id: str = Field(description="回执中该小节的 parent_id；不能换小节或资料集合。")
    start_index: int = Field(ge=0, description="从回执窗口的相邻位置开始，0 起算。")
    end_index: int = Field(ge=0, description=f"含末尾位置；单次最多新增 {MAX_SECTION_READ} 个相邻块。")


class RouteArgs(Args):
    intent: RuleId = Field(description="客服个案依据 support_case 目录；销售、单纯查单或资料问答用匹配的目录 ID。非业务用 general，不明确用 clarify，无法支持用 unmatched_business。")
    waybill_number: Annotated[str, Field(pattern=r"(?i)^WB-[0-9]{4}$")] | None = Field(
        None, description="仅填写用户本轮明确提供、欲查询的唯一运单号。不使用历史或工具返回的单号；缺少或不唯一时留空。")
    policy_dates: Annotated[list[str], Field(max_length=MAX_SUPPORT_SEARCHES)] | None = Field(None,
        description="support_info 必填。理解原问中的日期（含中文或相对日期），给出各适用日 YYYY-MM-DD；未限定日期用空数组。多于两天时请分轮查询。")


class BusinessRuleArgs(Args):
    rule_id: RuleId = Field(description="本轮 route_request 回执中已匹配的规则 ID。")


class CheckAssessment(Args):
    check: RuleId = Field(description="为所引用政策中的该项核查条件写一个简短 ID，各项不得重复。")
    decision: Literal["met", "missing", "blocked"] = Field(description="符合、证据不足、不符合。条件不适用时说明理由并标为 met。")
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]


class CaseCheckArgs(Args):
    waybill_evidence: str = Field(description="本轮单笔运单结果的证据 ID。")
    policy_evidence_ids: Annotated[list[str], Field(min_length=1, max_length=8,
        description="引用计划所依据及本轮补查的完整政策 Wiki 词条回执。")]
    assessments: Annotated[list[CheckAssessment], Field(
        min_length=1, description="从实际检索的条款中识别适用条件和例外，结合本票 case_facts 逐项判断。")]


class CaseReportContent(Args):
    finding: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)] = Field(
        description="概括与原问直接相关的已核实事实和核查结果；布尔事实为 false 是明确否定，不是 null（无记录或未知）。")
    evidence_gap: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)] | None = Field(
        None, description="有缺口时，合并相关事项，只说明还需核实什么和可行的下一步。不重复 finding；无法推出的结论不是待补材料。")
    conclusion_boundary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)] | None = Field(
        None, description="说明证据不能支持的结论，以及核查没有执行的操作；不重复前两部分，无需说明时省略。")

    def render(self) -> str:
        sections = (("核查结果", self.finding), ("待核实", self.evidence_gap), ("结论边界", self.conclusion_boundary))
        return "\n".join(f"{label}：{text}" for label, text in sections if text is not None)


class FinishArgs(Args):
    evidence_ids: Labels = Field(description="按顺序提交已回传的证据 ID，必须含最新证据。")
    narrative: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)] | CaseReportContent = Field(
        description="根据所引证据撰写完整用户正文，写明实际回答原问的结论与口径。已取得个案核查结果时用结构化正文，其他答复可用文本。销售和个案只自动附来源，不附原始回执。若等待选择，列出已有的本人单号并请用户选择；若仅核实事实，写明事实及未能核实的事项。不逐条复读或越过证据。")


@dataclass(frozen=True)
class ReportDraft:
    reply: Reply
    evidence: dict[str, Report]
    business_rule: dict | None = None
    continued_from: str | None = None


class ScopeConflict(Args):
    evidence_id: Annotated[str, StringConstraints(pattern=receipts.EVIDENCE_ID["pattern"])]
    requested_scope: Annotated[str, StringConstraints(min_length=1)] = Field(description="原问要求的具体范围或口径。")
    queried_scope: Annotated[str, StringConstraints(min_length=1)] = Field(description="这条证据的实际查询范围，不是草稿中的描述。")


class ReportReview(Args):
    approved: bool = Field(description="候选正文是否可以原样交付；仅正文有错误也填 false。")
    scope_matches: bool = Field(description="只判断实际取证是否符合原问。若保留证据、修改正文即可作答，则填 true。")
    scope_conflicts: list[ScopeConflict] = Field(default_factory=list, description="仅列出实际取数与原问错配的具体回执。正文夸大、单位错误或缺少说明时不要列入；不确定时留空。")
    issue: str = Field(description="不通过时指出应改正文、补充证据还是重查，以及具体原因；通过时留空。")

    @model_validator(mode="after")
    def consistent_verdict(self):
        if self.scope_matches and self.scope_conflicts:
            raise ValueError("取证范围相符时不能同时标记错误回执。")
        if self.approved and not self.scope_matches:
            raise ValueError("取证范围不相符时不能批准发布。")
        return self


class PlanAction(Args):
    action: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160,
                                             pattern=r"^[^\x00-\x1f\x7f-\x9f]+$")]


class PlanStep(PlanAction):
    tools: Annotated[list[Literal[MONTHLY, WINDOW, PRODUCTS, SALES, FINISH, MY_WAYBILLS, WAYBILL, SUPPORT_SEARCH,
                                  SECTION_READ, WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK]],
                     Field(min_length=1, max_length=2)]


class PlanArgs(Args):
    steps: Annotated[list[PlanStep], Field(min_length=1, max_length=6,
                                          description="向用户展示的有序行动；不含未核验数字。")]
    delivery_ref: DeliveryRef | None = Field(None, description="计划使用适售目录时，提供用户明确限定外卖渠道的原话依据。")
    policy_evidence_ids: Annotated[list[str], Field(min_length=1, max_length=8)] | None = Field(
        None, description="客服个案初次规划时省略；读完政策后若更新计划，可引用本轮的政策正文回执。")


EVIDENCE_VALIDATOR = receipts.validator(receipts.EVIDENCE)
DRAFT_VALIDATOR = receipts.validator(receipts.DRAFT)
RULE_CATALOG_VALIDATOR = receipts.validator(receipts.RULE_CATALOG)
LOOKUP_RULE_VALIDATOR = receipts.validator(receipts.LOOKUP_RULE_DOCUMENT)
RESULT_VALIDATORS = {
    PLAN: receipts.validator(receipts.obj(status={"const": "plan_displayed"}, requires_confirmation={"const": False},
                                          steps={**receipts.array(PlanStep.model_json_schema(), 1), "maxItems": 6},
                                          rule_id=receipts.nullable(receipts.NONEMPTY), rule_source=receipts.nullable(receipts.TEXT),
                                          policy_evidence_ids=receipts.array(receipts.EVIDENCE_ID))),
    MONTHLY: EVIDENCE_VALIDATOR,
    WAYBILL: EVIDENCE_VALIDATOR,
    MY_WAYBILLS: EVIDENCE_VALIDATOR,
    SUPPORT_SEARCH: EVIDENCE_VALIDATOR,
    SECTION_READ: EVIDENCE_VALIDATOR,
    WIKI_INDEX: EVIDENCE_VALIDATOR,
    WIKI_LOOKUP: EVIDENCE_VALIDATOR,
    CASE_CHECK: EVIDENCE_VALIDATOR,
    ROUTE: receipts.validator(receipts.obj(status={"const": "intent_selected"},
                                           intent=RouteArgs.model_json_schema()["properties"]["intent"],
                                           waybill_number=receipts.nullable(receipts.WAYBILL_NUMBER),
                                           policy_dates=receipts.nullable(receipts.array(receipts.DATE)),
                                           continued_from=receipts.nullable(receipts.NONEMPTY),
                                           plan_capabilities=receipts.array(receipts.obj(name=receipts.RULE_ID,
                                                                                       purpose=receipts.NONEMPTY)))),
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
    if len(indexed) != len(rows) or indexed.keys() & (UNMATCHED_INTENTS | {SUPPORT_CASE}):
        raise IntentError(f"业务规则目录包含重复或保留的 ID：{path.name}。")
    return indexed


def report_payload(report: Report) -> dict:
    payload = asdict(report)
    payload.pop("continuation")
    for field in ("retrieval", "cursor_from", "domain", "waybill_number", "waybill_revision", "case_facts", "case_check",
                  "wiki_policy", "wiki_index", "wiki_from"):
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
    case_waybill_evidence: str | None = None
    support_searches: int = 0
    section_reads: int = 0
    invalid_evidence: dict[str, str] = field(default_factory=dict)
    policy_dates: tuple[str, ...] | None = None
    pending_case: dict[str, str] | None = None
    case_policy_ids: tuple[str, ...] = ()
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
                 customer: str | None = None, case_policy_day: date | None = None,
                 policy_wiki: "PolicyWiki | None" = None):
        self.question, self.year, self.data = question, year, data
        self.support, self.customer = support, customer
        self.policy_wiki = policy_wiki
        self.rule_scopes = {key: rule["goal"] for key, rule in _read_rule_file(LOOKUP_RULES_PATH).items()}
        self.today, self.aliases = today or date.today(), aliases or {}
        self.case_policy_day = case_policy_day or self.today
        self.monthly, self.show_model_plan = monthly, show_model_plan
        self.state = ToolState()
        self.tools = {tool.name: tool for tool in (
            StructuredTool.from_function(self.submit_plan, args_schema=PlanArgs,
                                         description="展示并记录模型为当前问题拟定的工作计划，不执行工具、不等待用户确认。若拟做的动作改变，可更新计划。"),
            StructuredTool.from_function(self.query_sales_data, args_schema=MonthlyArgs,
                                         description="返回自然月销售汇总或已登记术语的定义。"),
            StructuredTool.from_function(self.resolve_sales_window, args_schema=WindowArgs,
                                         description="按业务日历解析本期和可选基期，返回日期、来源及窗口句柄，不读取销售。"),
            StructuredTool.from_function(self.get_delivery_products, args_schema=ProductsArgs,
                                         description="查询外卖适售目录，不是外卖成交。仅当原问要求按适售商品范围筛选时，才把此工具返回的句柄用于查实绩。"),
            StructuredTool.from_function(self.query_daily_sales, args_schema=DailyArgs,
                                         description="按单日或已核验窗口及地区、商品、渠道、指标汇总日销售，返回实绩及可选对比。"),
            StructuredTool.from_function(self.finish_report, args_schema=FinishArgs,
                                         description="用正文与证据 ID 提交报告；系统附上事实和来源并核验正文。"),
            StructuredTool.from_function(self.route_request, args_schema=RouteArgs,
                                         description="根据完整问题声明本轮意图；不搜资料也不查数据。"),
            StructuredTool.from_function(self.get_business_rule, args_schema=BusinessRuleArgs,
                                         description="只读加载本轮已匹配的业务口径原文。"),
            StructuredTool.from_function(self.list_my_waybills, args_schema=MyWaybillsArgs,
                                         description="按宿主绑定的客户身份列出名下运单；不需要单号，须先提交计划。"),
            StructuredTool.from_function(self.lookup_waybill, args_schema=WaybillArgs,
                                         description="按本轮明确单号查询本人名下的运单事实，例如物流扫描、收件确认和核查所需的凭证状态；不判断政策资格。"),
            StructuredTool.from_function(self.search_support_docs, args_schema=SupportSearchArgs,
                                         description="检索客服帮助文档，返回一个小节的有序初始窗口；不用于获取政策条款。"),
            StructuredTool.from_function(self.read_section_chunks, args_schema=SectionReadArgs,
                                         description="当前资料不足时，按回执索引读取同一小节的相邻块。够用就结束，不读无关尾段、不跨节。"),
            StructuredTool.from_function(self.list_wiki_index, args_schema=WikiIndexArgs,
                                         description="列出指定适用日期有权访问的政策 Wiki 词条目录，只供导航，不是政策正文。"),
            StructuredTool.from_function(self.lookup_wiki, args_schema=WikiLookupArgs,
                                         description="按本轮授权目录或已读词条中的关联 ID 直取一张完整政策 Wiki 页；不翻页、不模糊匹配。"),
            StructuredTool.from_function(self.verify_support_case, args_schema=CaseCheckArgs,
                                         description="用运单事实和适用政策的证据 ID 提交逐项核查；生成只读评估回执，不执行业务操作。"),
        )}

    def available(self, ledger: ToolState) -> set[str]:
        allowed = {PLAN, MONTHLY, WINDOW, SALES} | ledger.planned_tools.intersection(SALES_PLAN_TOOLS)
        if self.support is not None:
            intent = ledger.request_intent
            if intent is None:
                return {ROUTE}
            if self.is_case_request(ledger):
                allowed = {PLAN}
                if self.has_current_case_plan(ledger):
                    if ledger.requested_waybill is None:
                        allowed.update(ledger.planned_tools & {MY_WAYBILLS})
                    else:
                        allowed.update(ledger.planned_tools & {WAYBILL})
                        if self._case_fact_observed(ledger) and self.policy_available:
                            allowed.update(ledger.planned_tools & {WIKI_INDEX, WIKI_LOOKUP})
                            if any(self._is_current_policy(report) and key not in ledger.invalid_evidence
                                   for key, report in ledger.evidence.items()):
                                allowed.update(ledger.planned_tools & {CASE_CHECK})
            elif intent not in self.rule_scopes:
                return set()
            elif ledger.loaded_business_rule is None:
                return {BUSINESS_RULE}
            elif not ledger.planned_tools:
                return {PLAN}
            elif intent == "sales":
                allowed = (ledger.planned_tools & SALES_PLAN_TOOLS) | {PLAN}
            elif intent == "support_info":
                allowed = {PLAN}
                if self.help_available:
                    allowed.add(SUPPORT_SEARCH)
                if self.policy_available:
                    allowed.update({WIKI_INDEX, WIKI_LOOKUP})
            elif intent == "waybill":
                allowed = {PLAN, WAYBILL} if ledger.requested_waybill else {PLAN, MY_WAYBILLS}
            else:
                return set()
        if not any(report.wiki_index is not None and (not self.is_case_request(ledger)
                   or report.wiki_index["as_of"] == str(self.case_policy_day)) for report in ledger.evidence.values()):
            allowed.discard(WIKI_LOOKUP)
        if ledger.support_searches >= MAX_SUPPORT_SEARCHES:
            allowed.discard(SUPPORT_SEARCH)
        if ledger.request_intent == "support_info" and self.help_available:
            if ledger.section_reads < MAX_SECTION_READS and any(
                key not in ledger.invalid_evidence and report.retrieval is not None
                and any(page["end_index"] - page["start_index"] + 1 < page["total_chunks"]
                        for page in report.retrieval["section_pages"])
                for key, report in ledger.evidence.items()
            ):
                allowed.add(SECTION_READ)
        if ledger.latest is None or ledger.pending_report:
            allowed.discard(FINISH)
        else:
            allowed.add(FINISH)
        return allowed

    @staticmethod
    def _case_fact_observed(ledger: ToolState) -> bool:
        key = ledger.case_waybill_evidence
        report = ledger.evidence.get(key)
        return bool(report and report.case_facts is not None and key not in ledger.invalid_evidence)

    def is_case_request(self, ledger: ToolState) -> bool:
        return ledger.request_intent == SUPPORT_CASE

    def _is_current_policy(self, report: Report) -> bool:
        return bool(report.wiki_policy and report.wiki_policy["as_of"] == str(self.case_policy_day))

    def has_current_case_plan(self, ledger: ToolState) -> bool:
        return bool(ledger.planned_tools and all(
            key in ledger.evidence and key not in ledger.invalid_evidence and self._is_current_policy(ledger.evidence[key])
            for key in ledger.case_policy_ids
        ))

    def _case_policy_evidence(self, ids: list[str]) -> dict[str, Report]:
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("请引用本轮有效的政策证据 ID，不能留空或重复。")
        reports = {}
        for key in ids:
            report = self.state.evidence.get(key)
            if report is None or not self._is_current_policy(report):
                raise ValueError("须引用本轮取得的当日政策正文，不能用帮助、过期政策或空命中替代。")
            if report.wiki_from is not None and report.wiki_from not in ids:
                raise ValueError("必须同时引用关联跳转所依赖的前一份回执。")
            reports[key] = report
        self.validate_evidence(reports)
        return reports

    def awaiting_case_selection(self, ledger: ToolState) -> bool:
        return self.is_case_request(ledger) and ledger.requested_waybill is None

    @property
    def help_available(self) -> bool:
        return self.support is not None and self.support.ready

    @property
    def policy_available(self) -> bool:
        return self.policy_wiki is not None and self.policy_wiki.ready

    def case_plan_tools(self, ledger: ToolState) -> set[str]:
        if ledger.requested_waybill is None:
            return {MY_WAYBILLS, FINISH}
        return {WAYBILL, FINISH} | ({WIKI_INDEX, WIKI_LOOKUP, CASE_CHECK} if self.policy_available else set())

    def _plan_capabilities(self) -> set[str]:
        ledger = self.state
        if self.is_case_request(ledger):
            return self.case_plan_tools(ledger)
        if ledger.request_intent == "sales":
            return SALES_PLAN_TOOLS
        if ledger.request_intent == "waybill":
            return {FINISH, WAYBILL if ledger.requested_waybill else MY_WAYBILLS}
        if ledger.request_intent == "support_info":
            names = {FINISH}
            if self.help_available:
                names.update({SUPPORT_SEARCH, SECTION_READ})
            if self.policy_available:
                names.update({WIKI_INDEX, WIKI_LOOKUP})
            return names
        return set()

    def _can_list_waybills(self) -> bool:
        if self.is_case_request(self.state):
            return (self.has_current_case_plan(self.state) and MY_WAYBILLS in self.state.planned_tools
                    and self.awaiting_case_selection(self.state))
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
                if self.is_case_request(self.state):
                    raise ValueError("工具不适用于当前个案阶段。先提交计划，再查运单事实；核实本票后才可按计划查政策并核查。")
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

    def submit_plan(self, steps: list[PlanStep], delivery_ref: DeliveryRef | None = None,
                    policy_evidence_ids: list[str] | None = None) -> dict:
        planned = {name for step in steps for name in step.tools}
        if self.state.request_intent in (None, "sales") and planned - SALES_PLAN_TOOLS:
            raise ValueError("销售计划不能加入客服工具。")
        if self.state.request_intent == "sales" and not planned.intersection({MONTHLY, SALES}):
            raise ValueError("销售计划须包含实绩或口径查询。")
        if self.state.request_intent in ("waybill", "support_info"):
            if blocked := planned - self._plan_capabilities():
                raise ValueError(f"以下工具不适用于本轮计划或其资料不可用：{'、'.join(sorted(blocked))}。")
        if PRODUCTS in planned:
            if delivery_ref is None or delivery_ref not in self.question:
                raise ValueError("外卖适售计划需要本轮明确的渠道依据；活动名不能代替渠道。")
            if not {WINDOW, SALES, FINISH} <= planned:
                raise ValueError("使用适售目录筛选的活动计划须覆盖活动窗口、目录、销量和报告。")
        loaded = self._loaded_rule() if self.state.request_intent in self.rule_scopes else None
        if self.is_case_request(self.state):
            state = self.state
            allowed = self.case_plan_tools(state)
            if blocked := planned - allowed:
                raise ValueError(f"计划包含当前客服请求不能使用的工具：{'、'.join(sorted(blocked))}。"
                                 f"本轮可规划：{'、'.join(sorted(allowed))}。请重新提交只在本轮执行的计划。")
            if state.requested_waybill is None and steps[0].tools != [MY_WAYBILLS]:
                raise ValueError("还没有唯一单号：计划的第一步须单独列出本人名下的运单。")
            if state.requested_waybill is not None and not self._case_fact_observed(state) and steps[0].tools != [WAYBILL]:
                raise ValueError("本票事实尚未核实：计划的第一步须单独查询该运单。")
            if policy_evidence_ids is not None:
                self._case_subject(state.case_waybill_evidence)
                self._case_policy_evidence(policy_evidence_ids)
        elif policy_evidence_ids is not None:
            raise ValueError("只有客服个案计划需要声明政策依据 ID。")
        self.show_model_plan(tuple(step.action for step in steps), bool(self.state.planned_tools))
        if self.is_case_request(self.state):
            self._discard_case_checks()
        self.state.planned_tools = planned
        self.state.case_policy_ids = tuple(policy_evidence_ids or ())
        return {"status": "plan_displayed", "requires_confirmation": False, "rule_id": loaded["rule"]["id"] if loaded else None,
                "rule_source": loaded["source"] if loaded else None, "policy_evidence_ids": list(self.state.case_policy_ids),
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

    def _discard_case_checks(self) -> None:
        for key, report in tuple(self.state.evidence.items()):
            if report.case_check is not None:
                self._forget(key)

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
        if pending and number is not None:
            return {**pending, "waybill_number": number}
        return None

    def remember_case_selection(self, reply: Reply) -> None:
        state = self.state
        listed = state.evidence.get(state.support_list_evidence)
        if (reply.status == "needs_input" and self.is_case_request(state) and state.requested_waybill is None
                and state.latest == state.support_list_evidence and listed is not None and listed.status == "complete"):
            state.pending_case = {"question": state.continued_from or self.question}

    def route_request(self, intent: str, waybill_number: str | None = None, policy_dates: list[str] | None = None) -> dict:
        if self.state.request_intent is not None:
            raise ValueError("本轮意图已经确认。")
        pending = self.state.pending_case
        if pending:
            intent, waybill_number, policy_dates = SUPPORT_CASE, pending["waybill_number"], None
        if intent not in self.rule_scopes and intent not in UNMATCHED_INTENTS and not (intent == SUPPORT_CASE and self.support):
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
            if intent not in ("waybill", SUPPORT_CASE):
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
        # Capability descriptions are options, not a prescribed sequence or a generated plan.
        capabilities = [{"name": name, "purpose": self.tools[name].description}
                        for name in sorted(self._plan_capabilities())]
        return {"status": "intent_selected", "intent": intent, "waybill_number": self.state.requested_waybill,
                "policy_dates": self.state.policy_dates, "continued_from": self.state.continued_from,
                "plan_capabilities": capabilities}

    def rule_catalog(self) -> list[dict]:
        catalog = [{"id": key, "scope": scope} for key, scope in self.rule_scopes.items()]
        if self.support is not None:
            catalog.append({"id": SUPPORT_CASE, "scope": "结合具体运单的事实与适用政策，核查用户提出的个案问题。"})
        return catalog

    def read_rule_receipt(self, rule_id: str) -> dict:
        rule = _read_rule_file(LOOKUP_RULES_PATH).get(rule_id)
        if rule is None:
            raise ValueError("当前目录找不到此规则，请发起新请求。")
        receipts.validated_json(LOOKUP_RULE_VALIDATOR, rule)
        source = f"data/{LOOKUP_RULES_PATH.name}#{rule_id}（{rule['version']}）"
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
        return self._record(replace(report, domain="support"))

    @staticmethod
    def _waybill_revision(item: Waybill) -> str:
        return sha256(item.model_dump_json().encode()).hexdigest()

    def _current_waybill_for(self, report: Report) -> Waybill:
        item = read_waybills(self.support.root).get(report.waybill_number)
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
                if report.wiki_policy is not None or report.wiki_index is not None:
                    wiki, tenant = self._wiki_access()
                    if report.wiki_policy is not None:
                        wiki.validate_receipt(report.wiki_policy, customer=self.customer, tenant_id=tenant)
                    if report.wiki_index is not None:
                        validate_directory(wiki, report.wiki_index, customer=self.customer, tenant_id=tenant)
                if report.waybill_revision is not None:
                    self._current_waybill_for(report)
                dependencies = [parent for parent in (report.cursor_from, report.wiki_from) if parent is not None]
                if check_result := report.case_check:
                    dependencies.extend((check_result["waybill_evidence"], *check_result["policy_evidence_ids"]))
                for dependent in dependencies:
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
        confirmation = {True: "已确认", False: "未确认", None: "无确认记录"}
        facts = tuple(f"{item.id}｜{item.status}｜最近扫描：{item.scanned_at}｜保价标记：{labels[item.declared_value]}"
                      + (f"｜收件人确认收货：{confirmation[item.recipient_confirmed]}" if item.stage == "delivered" else "") + "。"
                      for item in items)
        sources = "、".join(f"data/support/waybills.json#{item.id}" for item in items)
        case_facts = None
        if single and self.is_case_request(self.state):
            item = items[0]
            case_facts = item.model_dump(mode="json", include={
                "stage", "incident", "incident_on", "delivered_on", "recipient_confirmed", "declared_value", "value_cents",
            })
            case_facts["proofs_present"] = {name: getattr(item, name) is not None for name in (
                "value_proof", "damage_proof", "opening_video", "delivery_proof", "loss_proof", "sender_approval",
            )}
        notes = ("扫描状态不确认实际领取或赔付。",)
        if self.is_case_request(self.state):
            notes += ("本回执只核实运单事实，不含个案政策结论。" if single
                      else "尚未选择单票；请用户从本人名下运单中指定一票。",)
        if case_facts is not None and items[0].stage == "delivered":
            notes += ("本票记录有投递凭证。" if case_facts["proofs_present"]["delivery_proof"]
                      else "本票记录缺少投递凭证。",)
        return self._support_report(Report("complete", facts, notes, f"来源：{sources}。",
            waybill_number=items[0].id if single else None,
            waybill_revision=self._waybill_revision(items[0]) if single else None, case_facts=case_facts))

    def list_my_waybills(self) -> dict:
        if not self._can_list_waybills():
            raise ValueError("请先展示查询名下运单的计划。")
        items = [item for item in read_waybills(self.support.root).values() if item.owner == self.customer]
        if self.customer is None:
            result = self._support_report(Report("needs_input", (), ("未绑定客户，请先从宿主配置客户身份。",), ""))
        elif not items:
            result = self._support_report(Report("insufficient_data", (), ("当前客户名下没有运单。",),
                                                 "来源：data/support/waybills.json。"))
        else:
            result = self._waybill_facts(sorted(items, key=lambda item: item.scanned_at, reverse=True))
        self.state.support_list_evidence = result["evidence_id"]
        return result

    def _require_case_action(self, tool: str) -> None:
        if not self.has_current_case_plan(self.state) or tool not in self.state.planned_tools:
            raise ValueError(f"请先展示包含 {tool} 的本轮核查计划。")

    def lookup_waybill(self, number: str) -> dict:
        case = self.is_case_request(self.state)
        if case:
            self._require_case_action(WAYBILL)
        if number.upper() != self.state.requested_waybill:
            raise ValueError("只允许查询本轮用户明确提供的运单号。")
        if self.customer is None:
            result = self._support_report(Report("needs_input", (), ("未绑定客户，请先从宿主配置客户身份。",), "",
                                               waybill_number=number.upper()))
        else:
            item = read_waybills(self.support.root).get(number.upper())
            if item is None or item.owner != self.customer:
                result = self._support_report(Report("insufficient_data", (), ("没有找到当前客户可查看的该运单。",),
                                                   "来源：data/support/waybills.json。", waybill_number=number.upper()))
            else:
                result = self._waybill_facts([item], single=True)
        if case:
            self._discard_case_checks()
            self.state.case_waybill_evidence = result["evidence_id"]
        return result

    def _case_subject(self, evidence_id: str | None) -> Waybill:
        report = self.state.evidence.get(evidence_id)
        if (not self.is_case_request(self.state) or evidence_id != self.state.case_waybill_evidence
                or report is None or report.waybill_number != self.state.requested_waybill or report.case_facts is None):
            raise ValueError("须使用本轮同一票最近一次成功查询的单笔运单证据，列表、失败查询或其他票不可替代。")
        self.validate_evidence({evidence_id: report})
        return self._current_waybill_for(report)

    def _support_day(self, as_of: str | None) -> date:
        if self.is_case_request(self.state):
            if as_of is not None and as_of != str(self.case_policy_day):
                raise ValueError("当前核查须使用当天有效的政策；不能指定历史日期。")
            return self.case_policy_day
        dates = self.state.policy_dates or ()
        selected = dates[0] if len(dates) == 1 and as_of is None else as_of
        if selected not in dates:
            raise ValueError("请选择本轮已确认的一个适用日期；有多个日期请逐一查询。")
        return date.fromisoformat(selected)

    def _require_case_facts_for(self, tool: str) -> None:
        if self.is_case_request(self.state):
            self._require_case_action(tool)
            self._case_subject(self.state.case_waybill_evidence)

    def _wiki_access(self) -> tuple["PolicyWiki", str]:
        if self.policy_wiki is None or self.support is None:
            raise ValueError("当前没有启用政策 Wiki。")
        return self.policy_wiki, self.support.tenant_id

    def list_wiki_index(self, target_date: str | None = None) -> dict:
        self._require_case_facts_for(WIKI_INDEX)
        wiki, tenant = self._wiki_access()
        day = self._support_day(target_date)
        for key, report in self.state.evidence.items():
            if report.wiki_index is not None and report.wiki_index["as_of"] == day.isoformat():
                self.validate_evidence({key: report})
                return {"status": report.status, "evidence_id": key, "report": report_payload(report)}
        entries = wiki.list_index(day, customer=self.customer, tenant_id=tenant)
        return self._support_report(Report("insufficient_data", (),
            ("目录不是政策正文。请按问题和已有事实选择适用词条；没有依据时说明缺口，不推断政策。",),
            f"政策 Wiki 目录；适用日期：{day}。", wiki_index={"as_of": day.isoformat(), "entries": entries}))

    def lookup_wiki(self, wiki_id: str, target_date: str | None = None, from_evidence: str | None = None) -> dict:
        self._require_case_facts_for(WIKI_LOOKUP)
        wiki, tenant = self._wiki_access()
        day = self._support_day(target_date)
        index = None
        for key, report in self.state.evidence.items():
            if report.wiki_index is not None and report.wiki_index["as_of"] == day.isoformat():
                self.validate_evidence({key: report})
                index = report.wiki_index
                break
        if from_evidence is not None and from_evidence in self.state.evidence:
            self.validate_evidence({from_evidence: self.state.evidence[from_evidence]})
        pages = {key: report.wiki_policy for key, report in self.state.evidence.items() if report.wiki_policy is not None
                 and (not self.is_case_request(self.state) or self._is_current_policy(report))}
        page, existing = lookup_page(wiki, wiki_id, day, customer=self.customer, tenant_id=tenant,
                                     pages=pages, index=index, from_evidence=from_evidence)
        if existing is not None:
            report = self.state.evidence[existing]
            self.validate_evidence({existing: report})
            return {"status": report.status, "evidence_id": existing, "report": report_payload(report)}
        sources = "、".join(f"{row['source_uri']}（{row['heading']}）" for row in page["sources"])
        return self._support_report(Report("complete", (page["title"],), (),
            f"政策适用日期：{day}；Wiki：{page['source_uri']}（{page['version']}）；原文：{sources}。",
            wiki_policy=page, wiki_from=from_evidence))

    def search_support_docs(self, collection: Collection, queries: list[str], as_of: str | None = None) -> dict:
        if self.state.support_searches >= MAX_SUPPORT_SEARCHES:
            raise ValueError(SUPPORT_SEARCH_LIMIT)
        if self.state.request_intent != "support_info":
            raise ValueError("帮助检索只用于资料问答；个案须依据政策 Wiki。")
        day = self._support_day(as_of)
        self.state.support_searches += 1
        retrieval = self.support.search_many(collection, queries, day, customer=self.customer)
        if not retrieval["section_pages"]:
            return self._support_report(Report("insufficient_data", (), ("没有找到达到阈值且日期有效的知识资料。",),
                                               f"适用日期：{day}；来源：data/support/{collection}.md。", retrieval=retrieval))
        return self._section_report(retrieval)

    def _section_report(self, retrieval: dict, *, cursor_from: str | None = None) -> dict:
        page, = retrieval["section_pages"]
        facts = (f"{' / '.join(page['title_path'])}｜已读索引 {page['start_index']}–{page['end_index']}（共 {page['total_chunks']} 块）",
                 *(f"[{row['chunk_id']}] {row['text']}" for row in page["chunks"]))
        source = (f"适用日期：{retrieval['as_of']}；来源：{page['source_uri']}"
                  f"（{page['document_version']}，生效于 {page['effective_at']}）。")
        notes = ("当前只读到本节部分内容；缺同节信息时继续读相邻块。",) if self.support.incomplete_sections([page]) else ()
        return self._support_report(Report("complete", facts, notes, source, retrieval=retrieval, cursor_from=cursor_from))

    def read_section_chunks(self, evidence_id: str, parent_id: str, start_index: int, end_index: int) -> dict:
        if self.state.section_reads >= MAX_SECTION_READS:
            raise ValueError("本轮小节续读已达上限；证据不足时请说明缺口。")
        report = self.state.evidence.get(evidence_id)
        if report is None or report.retrieval is None:
            raise ValueError("请使用本轮已返回的检索或续读证据 ID。")
        if self.state.request_intent != "support_info":
            raise ValueError("只允许在资料问答中续读帮助文档。")
        self._loaded_rule()
        self.validate_evidence({evidence_id: report})
        receipt = report.retrieval
        page = next((page for page in receipt["section_pages"] if page["parent_id"] == parent_id), None)
        if page is None:
            raise ValueError("只能续读回执中的同一文档小节。")
        if not 0 <= start_index <= end_index < page["total_chunks"]:
            raise ValueError("续读范围越界。")
        covered, windows = set(), []
        for key, prior in self.state.evidence.items():
            if (key in self.state.invalid_evidence or prior.retrieval is None
                    or prior.retrieval["as_of"] != receipt["as_of"]):
                continue
            for read in prior.retrieval["section_pages"]:
                if read["parent_id"] == parent_id and read["document_hash"] == page["document_hash"]:
                    covered.update(range(read["start_index"], read["end_index"] + 1))
                    windows.append((key, prior, read))
        unread = [i for i in range(start_index, end_index + 1) if i not in covered]
        if not unread:
            remaining = [str(i) for i in range(page["total_chunks"]) if i not in covered]
            raise ValueError(f"该区间已读取；未读索引：{'、'.join(remaining) if remaining else '无'}。")
        start, end = unread[0], unread[-1]
        left, right = page["start_index"], page["end_index"]
        while left - 1 in covered:
            left -= 1
        while right + 1 in covered:
            right += 1
        if end - start + 1 != len(unread) or (start != right + 1 and end != left - 1):
            raise ValueError(f"游标必须连续翻页，不能跳页；当前已连续读取 {left}–{right}。")
        if len(unread) > MAX_SECTION_READ:
            raise ValueError(f"每次最多续读 {MAX_SECTION_READ} 个未读块。")
        for key, prior, read in windows:
            if start == read["end_index"] + 1 or end == read["start_index"] - 1:
                self.validate_evidence({key: prior})
                evidence_id, receipt = key, prior.retrieval
                break
        result = self.support.read_section(receipt, parent_id, start, end, customer=self.customer)
        self.state.section_reads += 1
        return self._section_report(result, cursor_from=evidence_id)

    def verify_support_case(self, waybill_evidence: str, policy_evidence_ids: list[str],
                            assessments: list[CheckAssessment]) -> dict:
        self._require_case_action(CASE_CHECK)
        item = self._case_subject(waybill_evidence)
        if not set(self.state.case_policy_ids) <= set(policy_evidence_ids):
            raise ValueError("必须保留计划依据的政策回执；若依据变更，请引用新证据重新提交计划。")
        policies = self._case_policy_evidence(policy_evidence_ids)
        if not assessments or len(assessments) != len({entry.check for entry in assessments}):
            raise ValueError("政策条件的判断不能为空或重复。")
        decisions = {entry.decision for entry in assessments}
        outcome = "blocked" if "blocked" in decisions else "missing" if "missing" in decisions else "ready"
        sources = "；".join(dict.fromkeys(report.source for report in policies.values()))
        notes = ("此回执记录模型提交的核查判断，没有提交工单、赔付或执行变更。",)
        self._discard_case_checks()
        return self._support_report(Report("complete" if outcome == "ready" else "partial", (), notes,
                                           f"来源：{sources}", case_check={
                                               "waybill_number": item.id, "waybill_evidence": waybill_evidence,
                                               "policy_evidence_ids": policy_evidence_ids, "outcome": outcome,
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
        event = campaign_event(self.data, args.event)
        year = args.year or self.year
        base = None
        if args.comparison == "explicit":
            if len(args.baseline) != 4 or not args.baseline.isascii() or not args.baseline.isdecimal():
                raise ValueError("指定活动基期时请提供四位年份。")
            base = int(args.baseline)
        elif args.comparison is not None:
            base = year - 1
        if base is not None and not 1 <= base < year:
            raise ValueError("活动比较年份必须早于本期。")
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
        inherit = period is None and comparison is not None and bool(pending.get("week"))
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

        if period == "previous_completed":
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
        if _iso_day(selected) is None:
            raise ValueError("单日查询需要有效的 YYYY-MM-DD 日期。")
        literal_days = {value for value in _explicit_references(self.question) if _iso_day(value) is not None}
        if literal_days and literal_days != {selected}:
            raise CampaignIssue("needs_input", "单日查询与原问的明确 ISO 日期矛盾；请保留日期范围或澄清。")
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
        eligible_only = args.scope_id is not None
        if eligible_only:
            if not campaign_delivery:
                raise ValueError("适售商品句柄只用于明确筛选活动外卖的查询，不能替代成交渠道。")
            if args.scope_id != self.state.scope_id:
                raise ValueError("不接受已失效或不属于本次请求的适售商品范围句柄。")
        if args.breakdown and (args.channel != "all" or window.get("baseline") is None):
            raise CampaignIssue("needs_input", "渠道贡献需要全渠道和已核验的两期窗口。")

        skus, subject = tuple(self.data.products), "全部商品"
        if eligible_only:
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
            if eligible_only and set(selected) != set(skus):
                raise ValueError("指定商品与已核验的适售范围不一致。")
            skus = selected
            subject = target if target in self.data.categories else f"{self.data.products[target].name}（{target}）"
        elif not eligible_only and any(name in scope_text.casefold() for name in self.data.subjects):
            raise CampaignIssue("needs_input", "请保留原问指定的商品或品类，不能扩大为全部商品。")
        metrics = campaign_metrics(self.data, tuple(args.metrics) if args.metrics else None)
        filters = tuple(name for name, enabled in (("sku", args.product is not None or eligible_only),
                                                   ("region", args.region is not None), ("store", store_requested),
                                                   ("channel", args.channel != "all")) if enabled)
        selection = self.data.select_sales_source(window["kind"], metrics, filters=filters,
                                                  groups=("channel",) if args.breakdown else (),
                                                  compare=bool(window.get("baseline") or window.get("baseline_note")))
        return {"window": window, "skus": skus, "subject": subject, "region": args.region, "channel": args.channel,
                "metrics": [metric.name for metric in metrics], "breakdown": args.breakdown, "eligible_only": eligible_only,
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

    def _report_evidence(self, evidence_ids: list[str]) -> dict[str, Report]:
        state = self.state
        if state.pending_report:
            raise ValueError("尚未取得对应窗口和范围的销售实绩，请继续查证。")
        if state.latest not in evidence_ids or any(key not in state.evidence for key in evidence_ids):
            raise ValueError("请只引用已回传的有效证据 ID，并包含最新查询的 ID。")
        reports = {key: state.evidence[key] for key in dict.fromkeys(evidence_ids)}
        if any((parent := report.wiki_from or report.cursor_from) is not None and parent not in reports
               for report in reports.values()):
            raise ValueError("报告须同时引用续读或关联页和它依赖的前一份回执。")
        self.validate_evidence(reports)
        return reports

    def _case_report_status(self, reports: dict[str, Report], narrative: str | CaseReportContent) -> str:
        state = self.state
        if not state.planned_tools:
            raise ValueError("先展示计划并核实本轮运单事实。")
        if any((policy := report.wiki_policy or report.wiki_index) and policy["as_of"] != str(self.case_policy_day)
               for report in reports.values()):
            raise ValueError("个案报告只能引用核查当天的 Wiki 依据。")
        subject_id = state.case_waybill_evidence if state.requested_waybill else state.support_list_evidence
        if (subject := reports.get(subject_id)) is None:
            raise ValueError("报告须引用本轮的本人运单列表或最近一次单票查询回执。")
        latest = reports[state.latest]
        if not (checked := latest.case_check):
            if any(report.case_check is not None for report in reports.values()):
                raise ValueError("取证更新后，请基于新的依据重新核查，不引用之前的核查结论。")
            if subject.status != "complete":
                return subject.status
            return "partial" if state.requested_waybill else "needs_input"
        policy_ids = set(checked["policy_evidence_ids"])
        if not self.has_current_case_plan(state) or not set(state.case_policy_ids) <= policy_ids:
            raise ValueError("请先按当前计划和当天政策重新核查，再提交报告。")
        if checked["waybill_number"] != state.requested_waybill or checked["waybill_evidence"] != subject_id:
            raise ValueError("核查结论与本轮运单不符。")
        if set(reports) != {state.latest, subject_id, *policy_ids}:
            raise ValueError("提交时必须同时引用本票运单、政策和核查结果。")
        if not isinstance(narrative, CaseReportContent):
            raise ValueError("请按 finish_report 的个案格式提交正文（finding、evidence_gap、conclusion_boundary）。")
        if narrative.evidence_gap is None and any(item["decision"] == "missing" for item in checked["assessments"]):
            raise ValueError("核查尚有缺证项，请在 evidence_gap 合并说明。")
        return latest.status

    def _report_status(self, reports: dict[str, Report], narrative: str | CaseReportContent) -> str:
        state = self.state
        if self.is_case_request(state):
            return self._case_report_status(reports, narrative)
        if not isinstance(narrative, str):
            raise ValueError("非个案报告的 narrative 须是文本。")
        if state.request_intent == "support_info":
            dates = set(state.policy_dates or ())
            consulted = {receipt["as_of"] for report in reports.values()
                         if (receipt := report.wiki_policy or report.wiki_index or report.retrieval) is not None}
            if dates - consulted:
                raise ValueError("还未查完本轮确认的所有适用日期，请补查后再报告。")
            covered = {receipt["as_of"] for report in reports.values() if report.status == "complete"
                       and (receipt := report.wiki_policy or report.retrieval) is not None}
            return "complete" if dates <= covered else "partial" if covered else "insufficient_data"
        status = reports[state.latest].status
        return "partial" if status == "complete" and any(r.status != "complete" for r in reports.values()) else status

    def finish_report(self, evidence_ids: list[str], narrative: str | CaseReportContent) -> ReportDraft:
        reports = self._report_evidence(evidence_ids)
        status = self._report_status(reports, narrative)
        body = narrative if isinstance(narrative, str) else narrative.render()
        case = self.is_case_request(self.state)
        if case or self.state.request_intent in (None, "sales"):
            lines = [r.source for r in reports.values() if r.case_check is None and r.source]
            if lines:
                body += "\n\n核验来源：\n" + "\n".join(dict.fromkeys(lines))
        else:
            body += "\n\n核验数据与来源：\n" + "\n\n".join(report.render() for report in reports.values())
        rule = None if case else self._loaded_rule() if self.support is not None else self.read_rule_receipt("sales")
        return ReportDraft(Reply(status, body), reports, rule, self.state.continued_from)
