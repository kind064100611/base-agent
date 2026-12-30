"""Resolve scopes and calculate verified facts for online reports and offline commands."""
from dataclasses import asdict, dataclass, replace
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import re
from typing import Callable, Protocol, Sequence

from campaign import CampaignPlan
from data import METRIC_VERSION, SOURCE, BusinessData, Metric, Sales, SourceCapabilityError, delta
from query_scope import NEEDS_BASELINE, baseline, is_comparison, is_month


class ModelError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class ModelBudgetExceeded(ModelError):
    """The local execution deadline forbids another model attempt."""


class IntentError(ModelError):
    """The model responded, but its query fields cannot be safely resolved."""


INHERIT_FIELDS = ("product", "period", "region", "store", "comparison", "metrics")


def mentions_store(question: str, store: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(store.casefold())}(?![a-z0-9_-])", question.casefold()))


@dataclass(frozen=True)
class Intent:
    kind: str
    inherit: tuple[str, ...] = ()
    product: str | None = None
    period: str | None = None
    region: str | None = None
    comparison: str | None = None
    term: str | None = None
    metrics: tuple[str, ...] | None = None
    unsupported: str | None = None
    store: str | None = None
    event: str | None = None
    day: str | None = None
    event_year: str | None = None

    @classmethod
    def parse(cls, value: dict, question: str | None = None) -> "Intent":
        try:
            intent = cls(**value)
        except TypeError as exc:
            raise IntentError("没能确认查询条件，请再说一下要查什么。") from exc
        if (intent.kind not in ("definition", "actuals", "why", "unsupported", "clarify")
                or any(v is not None and (not isinstance(v, str) or not v.strip())
                       for k, v in asdict(intent).items() if k not in ("kind", "inherit", "metrics"))):
            raise IntentError("没能确认查询条件，请再说一下要查什么。")
        fields = ()
        if intent.kind in ("actuals", "why") and not intent.unsupported and intent.inherit is not None:
            if (not isinstance(intent.inherit, (list, tuple))
                    or any(field not in INHERIT_FIELDS for field in intent.inherit)):
                raise IntentError("没能确认要沿用哪些条件，请明确这次要查的商品、月份或范围。")
            # Repeated or filled slots carry no new meaning; an explicit value always wins.
            fields = tuple(dict.fromkeys(field for field in intent.inherit if getattr(intent, field) is None
                                         and not (field == "period" and (intent.day or intent.event))))
        metrics = intent.metrics
        if metrics is not None and (not isinstance(metrics, (list, tuple)) or not metrics
                                    or any(not isinstance(label, str) or not label.strip() for label in metrics)):
            raise IntentError("没能确认要看哪些指标，请说明是净销量、净销售额，还是两者都看。")
        if ((intent.period is not None and not is_month(intent.period))
                or (intent.comparison is not None and not is_comparison(intent.comparison))):
            raise IntentError("没能确认本期月份或比较基准，请再指定一下。")
        if sum(value is not None for value in (intent.period, intent.day, intent.event)) > 1:
            raise IntentError("自然月、具体日期和活动时段不得同时作为本期范围。")
        if intent.day is not None:
            try:
                canonical_day = date.fromisoformat(intent.day).isoformat()
            except ValueError:
                canonical_day = None
            if canonical_day != intent.day:
                raise IntentError("具体日期应为有效的 YYYY-MM-DD。")
        if intent.event_year is not None and (intent.event is None or not is_month(f"{intent.event_year}-01")):
            raise IntentError("活动年份应为四位数字。")
        if question is not None and any(value is not None and value not in question
                                        for value in (intent.product, intent.term, intent.unsupported, intent.event)):
            raise IntentError("没能从原话确认要查的对象或条件，请再具体一点。")
        if question is not None and intent.store is not None and not mentions_store(question, intent.store):
            raise IntentError("没能从原话确认门店编号。请指定门店，或明确沿用上次的门店。")
        return replace(intent, inherit=fields, metrics=tuple(metrics) if metrics is not None else None)


@dataclass(frozen=True)
class MetricValue:
    name: str
    integer: int
    storage_unit: str
    display_unit: str


@dataclass(frozen=True)
class ChannelEvidence:
    current: tuple[MetricValue, ...]
    baseline: tuple[MetricValue, ...]
    difference: tuple[MetricValue, ...]
    contribution_pp: dict[str, str | None]


@dataclass(frozen=True)
class SalesEvidence:
    grain: str
    period: str
    skus: tuple[str, ...]
    channel: str
    current: tuple[MetricValue, ...]
    comparison_period: str | None = None
    baseline: tuple[MetricValue, ...] = ()
    store: str | None = None
    region: str | None = None
    by_channel: dict[str, ChannelEvidence] | None = None
    comparison: dict[str, str | bool] | None = None


def metric_values(sales: Sales, metrics: tuple[Metric, ...]) -> tuple[MetricValue, ...]:
    return tuple(MetricValue(m.name, m.value(sales), "分" if m.measure == "cents" else m.unit, m.unit)
                 for m in metrics)


@dataclass(frozen=True)
class Report:
    status: str
    facts: tuple[str, ...]
    notes: tuple[str, ...]
    source: str
    sales: SalesEvidence | None = None
    continuation: Intent | None = None
    source_selection: dict | None = None
    retrieval: dict | None = None
    cursor_from: str | None = None
    domain: str | None = None
    waybill_number: str | None = None
    waybill_revision: str | None = None
    case_facts: dict | None = None
    case_check: dict | None = None
    wiki_policy: dict | None = None
    wiki_index: dict | None = None
    wiki_from: str | None = None

    def render(self) -> str:
        return "\n".join(filter(None, (*self.facts, *self.notes, self.source)))


@dataclass(frozen=True)
class Reply:
    status: str
    text: str


def model_error_reply(exc: ModelError) -> Reply:
    if isinstance(exc, ModelBudgetExceeded):
        return Reply("budget_exhausted", str(exc))
    hint = "可用 /retry 重试。" if exc.retryable else "处理好模型服务后，可用 /retry 继续。"
    return Reply("error", f"模型调用异常，本次未完成：{exc} {hint} 也可用 /sales 离线查数。")


ToolTrace = Callable[[int, dict[str, dict], bool], None]
PlanPreview = Callable[[tuple[str, ...], bool], None]


class Model(Protocol):
    def run(self, question: str, previous: dict | None, execute: Callable[[Intent], Report], *,
            data: BusinessData, trace_tools: ToolTrace, show_model_plan: PlanPreview,
            aliases: dict[str, str] | None = None) -> Reply: ...


SALES_MESSAGES = {"not_launched": "该查询对象尚未上市", "not_listed": "所选范围未铺货",
                  "missing": "缺少销售分区，不能把缺数据当成零销量"}


def fmt_sales(sales: Sales, metrics: tuple[Metric, ...]) -> str:
    return "；".join(f"{m.name} {m.format(m.value(sales))} {m.unit}" for m in metrics)


def comparison_facts(current: Sales, base: Sales, metrics: tuple[Metric, ...], category: bool) -> tuple[list[str], str | None]:
    if base.status != "ok":
        return [], f"无法和 {base.period} 比较：{SALES_MESSAGES[base.status]}。"
    if current.footprint != base.footprint:
        scope = "在售 SKU × 门店范围" if category else "可售门店范围"
        return [], f"无法和 {base.period} 比较：两期{scope}不同。"
    changes = "；".join(delta(m.value(current), m.value(base), m) for m in metrics)
    return [f"基期 {base.period}：{fmt_sales(base, metrics)}。", f"与 {base.period} 相比，{changes}。"], None


class CampaignIssue(ValueError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def public_data_error(data: BusinessData, exc: Exception) -> str:
    return str(exc).replace(f"{data.root.absolute()}{os.sep}", "data/")


def campaign_failure(data: BusinessData, exc: Exception) -> Report:
    if isinstance(exc, CampaignIssue):
        return Report(exc.status, (), (str(exc),), "")
    if isinstance(exc, SourceCapabilityError):
        return Report("unsupported", (), (str(exc),), "")
    if isinstance(exc, FileNotFoundError):
        detail = f"缺少 data/{Path(exc.filename).relative_to(data.root)}，无法报告该期完整日级实绩。"
    else:
        detail = f"活动外卖数据无法验证：{public_data_error(data, exc)}"
    return Report("insufficient_data", (), (detail,), "")


def campaign_event(data: BusinessData, label: str) -> str:
    if event := data.event_names.get(label.casefold()):
        return event
    raise CampaignIssue("needs_input", "请指定已登记的活动，例如秋奶。")


def campaign_window(data: BusinessData, event: str, year: int) -> tuple[date, date]:
    if window := data.campaign_window(event, year):
        return window
    raise CampaignIssue("insufficient_data", f"活动日历未登记 {year} 年「{event}」的日期范围。")


def campaign_skus(data: BusinessData, catalogue: tuple[str, ...], products: tuple[str, ...] | None) -> tuple[str, ...]:
    if products is None:
        return catalogue
    selected = []
    for label in products:
        matches = data.subject_matches(label)
        if len(matches) != 1:
            raise CampaignIssue("needs_input", f"无法确定外卖商品「{label}」，请提供唯一的商品名或 SKU。")
        sku = next(iter(matches))
        if sku not in catalogue:
            raise CampaignIssue("unsupported", f"「{label}」不在外卖商品目录中，未执行查询。")
        selected.append(sku)
    return tuple(dict.fromkeys(selected))


def campaign_metrics(data: BusinessData, labels: tuple[str, ...] | None) -> tuple[Metric, ...]:
    if labels is None:
        return tuple(data.metrics.values())
    if any(label not in data.metric_names for label in labels):
        raise CampaignIssue("unsupported", f"此指标暂无定义或可用数据，只支持{'、'.join(data.metrics)}。")
    return tuple(dict.fromkeys(data.metric_names[label] for label in labels))


@dataclass(frozen=True)
class CampaignSales:
    event: str
    skus: tuple[str, ...]
    metrics: tuple[Metric, ...]
    sales: Sales
    files: tuple[str, ...]
    comparison_year: int | None

    def report(self, data: BusinessData, selection: dict) -> Report:
        facts = [f"{self.event}｜外卖｜{self.sales.period}（含首尾）", fmt_sales(self.sales, self.metrics) + "。",
                 f"外卖商品：{'、'.join(self.skus)}（外卖渠道）。"]
        files, notes = tuple(self.files), ()
        base = None
        if self.comparison_year is not None:
            try:
                window = campaign_window(data, self.event, self.comparison_year)
                base, base_files = data.sales_reader(selection, "delivery")(*window, self.skus)
            except (FileNotFoundError, ValueError) as exc:
                notes = (f"无法完成所请求的对比：{campaign_failure(data, exc).notes[0]}",)
            else:
                files += base_files
                facts.append(f"基期 {base.period}（含首尾）：{fmt_sales(base, self.metrics)}。")
                change = "；".join(delta(metric.value(self.sales), metric.value(base), metric) for metric in self.metrics)
                facts.append(f"两期活动窗口比较：{change}。")
        return Report("partial" if notes else "complete", tuple(facts), notes,
                      f"来源：data/business_terms.csv、data/campaign_windows.csv、"
                      f"data/products.csv、data/delivery_products.csv、{'、'.join(files)}；"
                      f"指标口径：{METRIC_VERSION}（data/metrics.csv）。",
                      SalesEvidence("day", self.sales.period, self.skus, "delivery", metric_values(self.sales, self.metrics),
                                    base.period if base else None, metric_values(base, self.metrics) if base else ()),
                      source_selection=selection)


def campaign_report(data: BusinessData, plan: CampaignPlan, show_plan: Callable[[CampaignPlan], None]) -> Report:
    try:
        event = campaign_event(data, plan.event)
        metrics = campaign_metrics(data, plan.metrics)
        show_plan(replace(plan, event=event, metrics=tuple(metric.name for metric in metrics)))
        window = campaign_window(data, event, plan.year)
        selection = data.select_sales_source("campaign", metrics, filters=("sku", "channel"),
                                             compare=plan.comparison_year is not None)
        skus = campaign_skus(data, data.delivery_products(), plan.products)
        sales, files = data.sales_reader(selection, "delivery")(*window, skus)
        return CampaignSales(event, skus, metrics, sales, files, plan.comparison_year).report(data, selection)
    except (FileNotFoundError, ValueError) as exc:
        return campaign_failure(data, exc)


def daily_report(data: BusinessData, intent: Intent, aliases: dict[str, str]) -> Report:
    selection = None
    try:
        region = None if intent.region in (None, "all") else intent.region
        if region is not None and region not in data.regions:
            raise CampaignIssue("needs_input", "请指定已登记的地区。")
        if intent.comparison not in (None, "none") or intent.kind == "why":
            raise CampaignIssue("unsupported", "这个日级查询尚不支持指定比较或原因分析，未擅自改成只查本期。")
        metrics = campaign_metrics(data, intent.metrics)
        if intent.product:
            alias = aliases.get(intent.product.casefold())
            matches = {alias} if alias else data.subject_matches(intent.product)
            if len(matches) != 1:
                raise CampaignIssue("needs_input", f"无法确认商品「{intent.product}」；请指定唯一商品名或 SKU。")
            target = next(iter(matches))
            skus = data.categories.get(target, (target,))
            subject = target if target in data.categories else f"{data.products[target].name}（{target}）"
        else:
            skus, subject = tuple(data.products), "全部商品"
        event = campaign_event(data, intent.event) if intent.event is not None else None
        if event:
            first, last = campaign_window(data, event, int(intent.event_year or date.today().year))
        else:
            first = last = date.fromisoformat(intent.day)
        if all(data.products[sku].launch_month > last.isoformat()[:7] for sku in skus):
            raise CampaignIssue("insufficient_data", "所查商品在该时段尚未上市。")
        filters = tuple(key for key, supplied in (("sku", intent.product), ("region", region), ("store", intent.store))
                        if supplied)
        selection = data.select_sales_source("campaign" if event else "day", metrics, filters=filters)
        reader = data.sales_reader(selection, "daily")
        sales, files = reader(first, last, skus, **({"region": region} if region else {}))
    except (FileNotFoundError, ValueError) as exc:
        return replace(campaign_failure(data, exc), source_selection=selection)
    period = str(first) if first == last else sales.period
    context = "".join(f"{value}｜" for value in (region, event) if value)
    source = f"来源：日销售（{'、'.join(files)}）；指标口径：{METRIC_VERSION}（data/metrics.csv）。"
    return Report("complete", (f"{subject}｜{context}{period}｜全渠道", fmt_sales(sales, metrics) + "。"), (), source,
                  SalesEvidence("day", period, skus, "all", metric_values(sales, metrics), region=region),
                  source_selection=selection)


def _channel_contributions(current: dict[str, Sales], baseline: dict[str, Sales], total_base: Sales,
                           metrics: tuple[Metric, ...]) -> tuple[list[str], dict[str, ChannelEvidence]]:
    facts, evidence = [], {}
    labels = {"store": "门店渠道", "delivery": "外卖"}
    for channel, sale in current.items():
        prior = baseline[channel]
        diff = Sales("ok", sale.period, sale.units - prior.units, sale.cents - prior.cents)
        points, changes = {}, []
        for metric in metrics:
            change, denominator = metric.value(diff), metric.value(total_base)
            pp = ((Decimal(change) * 100 / denominator).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                  if denominator > 0 else None)
            points[metric.name] = (f"{pp:+.2f}" if pp else "0.00") if pp is not None else None
            contribution = f"，贡献 {points[metric.name]} 个百分点" if pp is not None else "（全渠道基期不为正，不算百分点）"
            changes.append(f"{metric.name}差额 {metric.format(change, signed=True)} {metric.unit}{contribution}")
        facts.append(f"{labels[channel]}：本期 {fmt_sales(sale, metrics)}；基期 {fmt_sales(prior, metrics)}；"
                     + "；".join(changes) + "。")
        evidence[channel] = ChannelEvidence(metric_values(sale, metrics), metric_values(prior, metrics),
                                            metric_values(diff, metrics), points)
    return facts, evidence


def window_sales_report(data: BusinessData, window: dict, skus: Sequence[str], metrics: tuple[Metric, ...], *,
                        subject: str, region: str | None, channel: str, breakdown: bool,
                        eligible_only: bool, source_selection: dict) -> Report:
    def label(span: Sequence[str]) -> str:
        name, first, last = span
        dates = first if first == last else f"{first} 至 {last}"
        return f"{name}（{dates}）" if name else dates

    reader = data.sales_reader(source_selection, "channels")

    def load(span: Sequence[str]):
        return reader(date.fromisoformat(span[1]), date.fromisoformat(span[2]), tuple(skus), region=region)

    def total(channels: dict[str, Sales]) -> Sales:
        if channel != "all":
            return channels[channel]
        return Sales("ok", next(iter(channels.values())).period,
                     sum(row.units for row in channels.values()), sum(row.cents for row in channels.values()))

    current, baseline_window = window["current"], window.get("baseline")
    kind = window["kind"]
    period = label(current)
    channel_label = {"all": "全渠道", "delivery": "外卖", "store": "门店渠道"}[channel]
    scope = "｜".join(filter(None, (region, subject, channel_label)))
    title = f"{scope}｜{'财务周 ' if kind == 'fiscal_week' else ''}{period}"
    sources = [*window.get("sources", [])]
    if eligible_only:
        sources.append("data/delivery_products.csv")

    def insufficient(exc: Exception) -> Report:
        issue = campaign_failure(data, exc)
        return Report(issue.status, (title,), issue.notes, "来源：" + "、".join(sources) if sources else "",
                      source_selection=source_selection)

    def launched(month: str) -> tuple[str, ...]:
        return tuple(sku for sku in skus if data.products[sku].launch_month <= month)

    current_skus = launched(current[2][:7])
    if not current_skus:
        return insufficient(CampaignIssue("insufficient_data", "所查商品在该时段尚未上市。"))
    notes = [window["baseline_note"]] if window.get("baseline_note") else []
    base, base_period = None, None
    comparison = window.get("comparison")
    contributions = None
    try:
        current_channels, files = load(current)
    except (FileNotFoundError, ValueError) as exc:
        return insufficient(exc)
    actuals = total(current_channels)
    sources.extend(files)
    facts = [title, fmt_sales(actuals, metrics) + "。"]
    if region is None:
        facts.append("未按地区筛选，按已加载数据的覆盖范围汇总。")
    if eligible_only:
        facts.append(f"外卖商品：{'、'.join(current_skus)}（外卖渠道）。")
    if baseline_window is not None:
        try:
            if launched(baseline_window[1][:7]) != current_skus:
                raise CampaignIssue("insufficient_data", "两期没有相同且完整的上市商品范围。")
            base_channels, base_files = load(baseline_window)
        except (FileNotFoundError, ValueError) as exc:
            if breakdown:
                return insufficient(exc)
            notes.append(f"无法完成所请求的对比：{campaign_failure(data, exc).notes[0]}")
        else:
            sources.extend(base_files)
            base, base_period = total(base_channels), label(baseline_window)
            if comparison and comparison["inferred"]:
                relation = {"previous_period": "前一个可比周期（环比）", "previous_year": "去年可比周期（同比）",
                            "explicit": "所列基期"}[comparison["relation"]]
                facts.append(f"比较口径：原问未明示基期，按{relation}比较。")
            facts.append(f"基期 {base_period}：{fmt_sales(base, metrics)}。")
            facts.append(f"{channel_label}变化：" + "；".join(delta(m.value(actuals), m.value(base), m) for m in metrics) + "。")
            if breakdown:
                rows, contributions = _channel_contributions(current_channels, base_channels, base, metrics)
                facts.extend(rows)
                notes.extend(("各渠道贡献百分点＝该渠道差额 ÷ 全渠道基期总量 × 100；这是对变化的拆解，不是渠道自身增幅或下滑原因。",
                              "仅有销售实绩，缺少促销、客流等证据，无法确认经营原因。"))
    source = f"来源：日销售（{'、'.join(dict.fromkeys(sources))}）；指标口径：{METRIC_VERSION}（data/metrics.csv）。"
    evidence = SalesEvidence(kind if kind != "campaign" else "day", period, current_skus, channel,
                             metric_values(actuals, metrics), base_period, metric_values(base, metrics) if base else (),
                             region=region, by_channel=contributions, comparison=comparison)
    return Report("partial" if notes else "complete", tuple(facts), tuple(notes), source, evidence,
                  source_selection=source_selection)


def build_report(data: BusinessData, intent: Intent, aliases: dict[str, str]) -> Report:
    def note(text: str, status: str = "needs_input") -> Report:
        return Report(status, (), (text,), "")
    if intent.kind == "clarify":
        return note("查询条件还不明确。请确认商品或品类、月份、地区和比较基准，或用 /sales 明确指定。")
    if intent.kind == "unsupported" or intent.unsupported:
        detail = f"条件 {intent.unsupported!r}" if intent.unsupported else "这个任务"
        return note(f"{detail}暂不支持。请用商品名称、SKU 或品类，并选择一个完整自然月（YYYY-MM）及已登记地区或门店。", "unsupported")
    if intent.kind == "definition":
        term = intent.term or ""
        if not term:
            return note("你想了解哪个指标或术语？请提供名称。")
        if term not in data.definitions:
            return note("在当前知识库里没找到这个定义，无法确认。", "insufficient_data")
        definition, path = data.definitions[term]
        version = "业务术语库" if path == "data/business_terms.csv" else METRIC_VERSION
        return Report("complete", (f"{term}：{definition}",), (), f"来源：{path}（{version}）。")
    if intent.day or intent.event:
        return daily_report(data, intent, aliases)
    if intent.product and intent.product.casefold() in data.event_names and not intent.period:
        return daily_report(data, replace(intent, event=intent.product, product=None), aliases)
    if intent.metrics is not None and any(label not in data.metric_names for label in intent.metrics):
        return note(f"此指标暂无定义或可用数据，只支持{'、'.join(data.metrics)}。", "unsupported")
    metrics = (tuple(dict.fromkeys(data.metric_names[label] for label in intent.metrics))
               if intent.metrics is not None else tuple(data.metrics.values()))
    if not intent.product:
        return note("要查哪款商品或品类？请提供商品名称或 SKU，也可提供品类名。")
    alias = aliases.get(intent.product.casefold())
    candidates = {alias} if alias else data.subject_matches(intent.product)
    if len(candidates) != 1:
        return note("找到多个同名商品或品类，请选择：" + "、".join(sorted(candidates)) + "。" if candidates else
                    "没找到这款商品或品类，请核对名称或提供 SKU。")
    if intent.region not in (None, "all", *data.regions):
        return note(f"这个地区不在当前业务范围内，请选择{'、'.join(data.regions)}或全部区域。")
    region = intent.region if intent.region in data.regions else None
    store = data.store_id(intent.store) if intent.store is not None else None
    if intent.store is not None and store is None:
        return note(f"门店「{intent.store}」未登记，可选：{'、'.join(data.stores)}。未执行销售查询。")
    if store is not None and region is not None and data.stores[store] != region:
        return note(f"门店 {store} 属于{data.stores[store]}，与指定地区{region}冲突。未执行销售查询。")
    current_period = intent.period
    if not current_period or not is_month(current_period):
        return note("要看哪个完整自然月？请用 YYYY-MM，例如 2026-06。")
    target = next(iter(candidates))
    category = target in data.categories
    subject = f"{target}（品类）" if category else f"{data.products[target].name}（{target}）"
    scope = f"门店 {store}（{data.stores[store]}）" if store is not None else region or "全部演示区域"
    title = f"{subject}｜{scope}｜{current_period}"
    comparison = intent.comparison or (NEEDS_BASELINE if intent.kind == "why" else "none")
    base_period = None
    if comparison not in ("none", NEEDS_BASELINE):
        if is_comparison(comparison):
            base_period = baseline(comparison, current_period)
        if not base_period or not is_month(base_period) or base_period >= current_period:
            return note("请确认早于本期的比较月份，例如去年同期、上月或 YYYY-MM。")
    basis = "不比较" if comparison == "none" else base_period or "待确认"
    contract = f"查询条件：{'、'.join(m.name for m in metrics)}｜比较基准：{basis}"

    def source_for(*periods: str) -> str:
        files = "、".join(f"data/sales/{period}.csv" for period in dict.fromkeys(periods) if period in data.periods)
        store_source = "；门店目录：data/stores.csv" if store is not None else ""
        return (f"来源：{SOURCE}（{files or '未找到对应月份文件'}）；"
                f"指标口径：{METRIC_VERSION}（data/metrics.csv）{store_source}。")

    filters = tuple(key for key, supplied in (("sku", target), ("region", region), ("store", store)) if supplied)
    try:
        selection = data.select_sales_source("month", metrics, filters=filters,
                                             groups=("region",) if intent.kind == "why" and base_period else (),
                                             compare=base_period is not None)
    except SourceCapabilityError as exc:
        return note(str(exc), "unsupported")
    reader = data.sales_reader(selection, "category" if category else "monthly")

    def sales(period: str) -> Sales:
        return reader(data.categories[target] if category else target, period, region, store=store)

    def result(*args) -> Report:
        return Report(*args, source_selection=selection)

    source = source_for(current_period)
    if current_period not in data.periods:
        coverage = f"{min(data.periods)} 至 {max(data.periods)}" if data.periods else "无"
        return result("insufficient_data", (title, contract), (f"没有该月份的文件，数据文件覆盖：{coverage}。",), source)
    current = sales(current_period)
    if current.status != "ok":
        return result("insufficient_data", (title, contract), (SALES_MESSAGES[current.status] + "，无法报告完整实绩。",), source)
    facts = [title, contract, fmt_sales(current, metrics) + "。"]
    skus = data.categories[target] if category else (target,)
    evidence = SalesEvidence("month", current_period, skus, "all", metric_values(current, metrics),
                             comparison_period=base_period, store=store, region=region)
    if comparison == NEEDS_BASELINE:
        return result("needs_input", tuple(facts), ("需要和去年同期、上月，还是某个指定月份比较？不比较也可以。",), source, evidence)
    if comparison == "none":
        notes = ("未做比较，无法判断增减或解释变化。",) if intent.kind == "why" else ()
        return result("partial" if notes else "complete", tuple(facts), notes, source, evidence)
    assert base_period is not None  # An explicit comparison was validated before either query.
    base = sales(base_period)
    source = source_for(current_period, base_period)
    extra, problem = comparison_facts(current, base, metrics, category)
    if problem:
        return result("partial", tuple(facts), (problem,), source, evidence)
    evidence = replace(evidence, baseline=metric_values(base, metrics))
    facts.extend(extra)
    notes = ()
    if intent.kind == "why":
        prior = {area: {"units": units, "cents": cents} for area, units, cents in base.by_region}
        for area, units, cents in current.by_region:
            values = {"units": units, "cents": cents}
            differences = "，".join(f"{m.name}差额 {m.format(values[m.measure] - prior[area][m.measure], signed=True)} {m.unit}" for m in metrics)
            facts.append(f"{area}：{differences}。")
        notes = (data.frameworks["why"][2],)
    return result("partial" if notes else "complete", tuple(facts), notes, source, evidence)


class Agent:
    def __init__(self, model: Model | None, data: BusinessData):
        self.model, self.data = model, data
        self.previous: Intent | None = None
        self.pending: str | None = None
        self.aliases: dict[str, str] = {}
        self.on_plan: Callable[[CampaignPlan], None] = lambda plan: None
        self.on_model_plan: PlanPreview = lambda steps, updated: None
        self.on_tool_round: ToolTrace = lambda turn, calls, rejected: None

    def alias_problem(self, key: str) -> bool:
        return (not key or len(key) > 40 or not all(ch.isalnum() or ch in " _-" for ch in key)
                or key in self.data.subjects or key in self.data.definitions or key in self.data.event_names
                or key in self.data.regions or is_month(key))

    def set_alias(self, name: str, target: str) -> str:
        key = name.strip().casefold()
        if self.alias_problem(key):
            raise ValueError("别名为空、含不支持字符，或与公共术语、时间及查询条件冲突。")
        # SKU and category identifiers are canonical even if public display names are ambiguous.
        choices = ({target} if target in self.data.products or target in self.data.categories
                   else self.data.subject_matches(target))
        if len(choices) != 1:
            raise ValueError("别名必须指向一个已登记的 SKU 或唯一的品类。")
        canonical = next(iter(choices))
        self.aliases[key] = canonical
        self.pending = None
        return canonical

    def remove_alias(self, name: str) -> bool:
        if self.aliases.pop(name.strip().casefold(), None) is None:
            return False
        self.pending = None
        return True

    def reset(self) -> None:
        self.previous = self.pending = None

    def _query(self, intent: Intent, old: Intent | None) -> tuple[Report, Intent | None]:
        if intent.inherit and not intent.unsupported:
            if old is None or old.kind not in ("actuals", "why"):
                return Report("needs_input", (), ("没有可沿用的销售查询。请指定商品或品类及月份。",), ""), None
            intent = replace(intent, inherit=(), **{field: getattr(old, field) for field in intent.inherit})
        report = build_report(self.data, intent, self.aliases)
        # A personal alias is resolved once for the task; changing it later must not reinterpret history.
        canonical = self.aliases.get(intent.product.casefold()) if intent.product else None
        if canonical:
            intent = replace(intent, product=canonical)
        usable = report.status in ("complete", "partial") or (report.status == "needs_input" and bool(report.facts))
        return report, intent if usable else None

    def query_for_resume(self, action: Intent, previous: Intent | None) -> Report:
        report, continuation = self._query(action, previous)
        return replace(report, continuation=continuation)

    def submit(self, intent: Intent) -> Reply:
        report, self.previous = self._query(intent, self.previous)
        self.pending = None
        return Reply(report.status, report.render().strip())

    def submit_campaign(self, plan: CampaignPlan) -> Reply:
        report = campaign_report(self.data, plan, self.on_plan)
        self.reset()
        return Reply(report.status, report.render().strip())

    def ask(self, question: str) -> Reply:
        if self.model is None:
            return Reply("error", "未设置模型。可用 /sales 或 /campaign 离线查数，或用 /define 查询术语。")
        self.pending = question
        return self.retry()

    def retry(self) -> Reply:
        question, old = self.pending, self.previous
        if question is None:
            return Reply("needs_input", "当前没有需要重试的请求。")
        if self.model is None:
            return Reply("error", "当前未设置模型；可另用 /sales 离线查数。")
        next_intent = old

        def execute(action: Intent) -> Report:
            nonlocal next_intent
            report, next_intent = self._query(action, old)
            return replace(report, continuation=next_intent)

        def trace_tools(turn: int, calls: dict[str, dict], rejected: bool) -> None:
            nonlocal next_intent
            if not rejected and {"resolve_sales_window", "get_delivery_products", "query_daily_sales"}.intersection(calls):
                next_intent = None
            self.on_tool_round(turn, calls, rejected)

        try:
            reply = self.model.run(question, asdict(old) if old else None, execute,
                                   data=self.data, trace_tools=trace_tools, show_model_plan=self.on_model_plan,
                                   aliases=self.aliases)
        except IntentError as exc:
            return Reply("needs_input", str(exc))
        except ModelError as exc:
            return model_error_reply(exc)
        self.previous, self.pending = next_intent, None
        return reply
