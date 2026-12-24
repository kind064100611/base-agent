"""Interpret requests, then resolve, calculate and render entirely in Python."""
from dataclasses import asdict, dataclass, replace
import re
from typing import Callable, Protocol

from data import METRIC_VERSION, SOURCE, DemoData, Metric, Sales, comparison_month, delta, month
from query_scope import ALL_REGIONS, NO_COMPARISON, YEAR_ON_YEAR, MONTH_ON_MONTH, mentions, preflight, scope_problem


class ModelError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class Intent:
    kind: str
    follow_up: bool = False
    product: str | None = None
    period: str | None = None
    region: str | None = None
    comparison: str | None = None
    term: str | None = None
    metric: str | None = None
    unsupported: str | None = None

    @classmethod
    def parse(cls, value: dict, question: str | None = None) -> "Intent":
        try:
            intent = cls(**value)
        except TypeError as exc:
            raise ModelError("提问条件不符合约定，请重试。", True) from exc
        if (intent.kind not in ("definition", "actuals", "why", "unsupported")
                or type(intent.follow_up) is not bool
                or any(v is not None and (not isinstance(v, str) or not v.strip() or (question is not None and v not in question))
                       for k, v in asdict(intent).items() if k not in ("kind", "follow_up"))):
            raise ModelError("模型返回了无法从你原话确认的条件，请重试或换个问法。", True)
        return intent


@dataclass(frozen=True)
class Report:
    status: str
    facts: tuple[str, ...]
    notes: tuple[str, ...]
    source: str

    def render(self) -> str:
        return "\n".join(filter(None, (*self.facts, *self.notes, self.source)))


@dataclass(frozen=True)
class Reply:
    status: str
    text: str


class Model(Protocol):
    def interpret(self, question: str, previous: dict | None) -> Intent: ...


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


def build_report(data: DemoData, intent: Intent, aliases: dict[str, str]) -> Report:
    def note(text: str, status: str = "needs_input") -> Report:
        return Report(status, (), (text,), "")

    if intent.kind == "unsupported" or intent.unsupported:
        return note("这个条件或任务暂不支持。请用商品名称、SKU 或品类，并选择一个完整自然月（YYYY-MM）及已登记地区。", "unsupported")
    if intent.kind == "definition":
        term = intent.term or ""
        if not term:
            return note("你想了解哪个指标或术语？请提供名称。")
        if term not in data.definitions:
            return note("在当前知识库里没找到这个定义，无法确认。", "insufficient_data")
        definition, path = data.definitions[term]
        version = "业务术语库" if path == "data/business_terms.csv" else METRIC_VERSION
        return Report("complete", (f"{term}：{definition}",), (), f"来源：{path}（{version}）。")
    if intent.metric and intent.metric not in data.metric_names:
        return note("此指标暂无定义或可用数据，只支持净销量和净销售额。", "unsupported")
    metrics = (data.metric_names[intent.metric],) if intent.metric else tuple(data.metrics.values())
    if not intent.product:
        return note("要查哪款商品或品类？请提供商品名称或 SKU，也可提供品类名。")
    alias = aliases.get(intent.product.casefold())
    candidates = {alias} if alias else data.subject_matches(intent.product)
    if len(candidates) != 1:
        return note("找到多个同名商品或品类，请选择：" + "、".join(sorted(candidates)) + "。" if candidates else
                    "没找到这款商品或品类，请核对名称或提供 SKU。")
    if intent.region not in (None, *ALL_REGIONS, *data.regions):
        return note(f"这个地区不在 Demo 范围内，请选择{'、'.join(data.regions)}或全部区域。")
    current_period = month(intent.period or "")
    if not current_period:
        return note("要看哪个完整自然月？请用 YYYY-MM，例如 2026-06。")
    target = next(iter(candidates))
    category = target in data.categories
    region = intent.region if intent.region in data.regions else None
    subject = f"{target}（品类）" if category else f"{data.products[target].name}（{target}）"
    title = f"{subject}｜{region or '全部演示区域'}｜{current_period}"
    base_period = comparison_month(intent.comparison, current_period) if intent.comparison not in (None, *NO_COMPARISON) else None
    baseline = "不比较" if intent.comparison in NO_COMPARISON else base_period or "待确认"
    contract = f"查询条件：{'、'.join(m.name for m in metrics)}｜比较基准：{baseline}"

    def source_for(*periods: str) -> str:
        files = "、".join(f"data/sales/{period}.csv" for period in dict.fromkeys(periods) if period in data.periods)
        return f"来源：{SOURCE}（{files or '未找到对应月份文件'}）；指标口径：{METRIC_VERSION}（data/metrics.csv）。"

    def sales(period: str) -> Sales:
        return data.sales_for(data.categories[target], period, region) if category else data.sales(target, period, region)

    source = source_for(current_period)
    if current_period not in data.periods:
        coverage = f"{min(data.periods)} 至 {max(data.periods)}" if data.periods else "无"
        return Report("insufficient_data", (title, contract), (f"没有该月份的文件，数据文件覆盖：{coverage}。",), source)
    current = sales(current_period)
    if current.status != "ok":
        return Report("insufficient_data", (title, contract), (SALES_MESSAGES[current.status] + "，无法报告完整实绩。",), source)
    facts = [title, contract, fmt_sales(current, metrics) + "。"]
    if not intent.comparison:
        return Report("needs_input", tuple(facts), ("需要和去年同期、上月，还是某个指定月份比较？不比较也可以。",), source)
    if intent.comparison in NO_COMPARISON:
        notes = ("未做比较，无法判断增减或解释变化。",) if intent.kind == "why" else ()
        return Report("partial" if notes else "complete", tuple(facts), notes, source)
    if not base_period or base_period >= current_period:
        return Report("needs_input", tuple(facts), ("请确认早于本期的比较月份，例如去年同期、上月或 YYYY-MM。",), source)
    base = sales(base_period)
    source = source_for(current_period, base_period)
    extra, problem = comparison_facts(current, base, metrics, category)
    if problem:
        return Report("partial", tuple(facts), (problem,), source)
    facts.extend(extra)
    notes = ()
    if intent.kind == "why":
        prior = {area: {"units": units, "cents": cents} for area, units, cents in base.by_region}
        for area, units, cents in current.by_region:
            values = {"units": units, "cents": cents}
            differences = "，".join(f"{m.name}差额 {m.format(values[m.measure] - prior[area][m.measure], signed=True)} {m.unit}" for m in metrics)
            facts.append(f"{area}：{differences}。")
        notes = (data.frameworks["why"][2],)
    return Report("partial" if notes else "complete", tuple(facts), notes, source)


class Agent:
    def __init__(self, model: Model | None, data: DemoData):
        self.model, self.data = model, data
        self.previous: Intent | None = None
        self.pending: str | None = None
        self.aliases: dict[str, str] = {}
        self.on_change: Callable[[], None] = lambda: None

    def alias_problem(self, key: str) -> bool:
        return (not key or len(key) > 40 or not all(ch.isalnum() or ch in " _-" for ch in key)
                or key in self.data.subjects or key in self.data.definitions
                or key in (*self.data.regions, *ALL_REGIONS, *YEAR_ON_YEAR, *MONTH_ON_MONTH, *NO_COMPARISON)
                or bool(month(key)) or preflight(key, self.data) is not None)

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
        self.on_change()
        return canonical

    def remove_alias(self, name: str) -> bool:
        if self.aliases.pop(name.strip().casefold(), None) is None:
            return False
        self.pending = None
        self.on_change()
        return True

    def reset(self) -> None:
        self.previous = self.pending = None
        self.on_change()

    def submit(self, intent: Intent) -> Reply:
        report = build_report(self.data, intent, self.aliases)
        # A personal alias is resolved once for the task; changing it later must not reinterpret history.
        canonical = self.aliases.get(intent.product.casefold()) if intent.product else None
        if canonical:
            intent = replace(intent, product=canonical)
        self.previous = intent if report.status != "unsupported" else None
        self.pending = None
        self.on_change()
        return Reply(report.status, report.render().strip())

    def ask(self, question: str) -> Reply:
        local = preflight(question, self.data)
        if local:
            self.reset()
            return Reply(*local)
        if self.model is None:
            return Reply("model_unavailable", "未设置模型。可用 /sales 离线查数，或用 /define 查询术语。")
        self.pending = question
        self.on_change()
        return self.retry()

    def retry(self) -> Reply:
        question, old = self.pending, self.previous
        if question is None:
            return Reply("needs_input", "当前没有需要重试的请求。")
        if self.model is None:
            return Reply("model_unavailable", "当前未设置模型；可另用 /sales 离线查数。")
        try:
            intent = self.model.interpret(question, asdict(old) if old else None)
        except ModelError as exc:
            hint = "可用 /retry 重试。" if exc.retryable else "处理好模型服务后，可用 /retry 继续。"
            return Reply("model_unavailable", f"{exc} {hint} 也可用 /sales 离线查数。")
        explicit_metrics = set()
        if intent.kind in ("actuals", "why") and not intent.unsupported:
            subjects = mentions(question, (*self.data.subjects, *self.aliases))
            if not intent.product and len(subjects) == 1 and subjects[0] in self.aliases:
                intent = replace(intent, product=subjects[0])
            labels = mentions(question, self.data.metric_names)
            explicit_metrics = {self.data.metric_names[label] for label in labels}
            if not intent.metric and len(explicit_metrics) == 1:
                intent = replace(intent, metric=labels[0])
            problem = scope_problem(question, intent, self.data, self.aliases)
            if problem:
                self.reset()
                return Reply("needs_input", problem)
        if intent.follow_up and old and intent.kind != "unsupported":
            fields = {k: v for k, v in asdict(intent).items() if v is not None and k not in ("kind", "follow_up")}
            if intent.kind == old.kind or {intent.kind, old.kind} <= {"actuals", "why"}:
                if (intent.product and intent.product != old.product) or (intent.period and intent.period != old.period):
                    fields.setdefault("comparison", None)
                if len(explicit_metrics) > 1:
                    fields.setdefault("metric", None)
                intent = Intent(**{**asdict(old), **fields, "kind": intent.kind, "unsupported": intent.unsupported})
        return self.submit(intent)
