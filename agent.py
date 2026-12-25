"""Interpret requests, then resolve, calculate and render entirely in Python."""
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import re
from typing import Callable, Protocol

from campaign import COMPARE, PRODUCTS, SALES, WINDOW, CampaignPlan
from data import METRIC_VERSION, SOURCE, DemoData, Metric, Sales, delta
from query_scope import baseline, is_comparison, is_month


class ModelError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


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
            fields = tuple(dict.fromkeys(field for field in intent.inherit if getattr(intent, field) is None))
        metrics = intent.metrics
        if metrics is not None and (not isinstance(metrics, (list, tuple)) or not metrics
                                    or any(not isinstance(label, str) or not label.strip() for label in metrics)):
            raise IntentError("没能确认要看哪些指标，请说明是净销量、净销售额，还是两者都看。")
        if ((intent.period is not None and not is_month(intent.period))
                or (intent.comparison is not None and not is_comparison(intent.comparison))):
            raise IntentError("没能确认本期月份或比较基准，请再指定一下。")
        if question is not None and any(value is not None and value not in question
                                        for value in (intent.product, intent.term, intent.unsupported)):
            raise IntentError("没能从原话确认要查的对象或条件，请再具体一点。")
        if question is not None and intent.store is not None and not mentions_store(question, intent.store):
            raise IntentError("没能从原话确认门店编号。请指定门店，或明确沿用上次的门店。")
        return replace(intent, inherit=fields, metrics=tuple(metrics) if metrics is not None else None)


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


@dataclass(frozen=True)
class Execution:
    report: Report
    observations: dict[str, dict]


class Model(Protocol):
    def run(self, question: str, previous: dict | None,
            execute: Callable[[Intent | CampaignPlan], Execution]) -> Reply: ...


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


def campaign_report(data: DemoData, plan: CampaignPlan, show_plan: Callable[[CampaignPlan], None],
                    observations: dict[str, dict] | None = None) -> Report:
    observed = observations if observations is not None else {}
    def stop(status: str, text: str) -> Report:
        return Report(status, (), (text,), "")

    def get_window(year: int):
        window = data.campaign_window(event, year)
        if window is None:
            raise ValueError(f"活动日历未登记 {year} 年「{event}」的日期范围。")
        return window

    def failure(exc: Exception) -> str:
        if isinstance(exc, FileNotFoundError):
            return f"缺少 data/{Path(exc.filename).relative_to(data.root)}，无法报告该期完整外卖实绩。"
        return f"活动外卖数据无法验证：{exc}"

    event = data.event_names.get(plan.event.casefold())
    if event is None:
        return stop("needs_input", "请指定已登记的活动，例如秋奶。")
    if plan.metrics is not None and any(label not in data.metric_names for label in plan.metrics):
        return stop("unsupported", f"此指标暂无定义或可用数据，只支持{'、'.join(data.metrics)}。")
    metrics = (tuple(dict.fromkeys(data.metric_names[label] for label in plan.metrics))
               if plan.metrics is not None else tuple(data.metrics.values()))
    show_plan(replace(plan, event=event, metrics=tuple(metric.name for metric in metrics)))
    try:
        window = get_window(plan.year)
        observed[WINDOW] = {"event": event, "start_date": window[0].isoformat(), "end_date": window[1].isoformat(),
                            "source": "data/campaign_windows.csv"}
        catalogue = data.delivery_products()
        skus = catalogue
        if plan.products is not None:
            selected = []
            for label in plan.products:
                matches = data.subject_matches(label)
                if len(matches) != 1:
                    return stop("needs_input", f"无法确定外卖商品「{label}」，请提供唯一的商品名或 SKU。")
                sku = next(iter(matches))
                if sku not in catalogue:
                    return stop("unsupported", f"「{label}」不在外卖商品目录中，未执行查询。")
                selected.append(sku)
            skus = tuple(dict.fromkeys(selected))
        observed[PRODUCTS] = {"skus": skus, "source": "data/delivery_products.csv"}
        sales, files = data.delivery_sales(*window, skus)
        observed[SALES] = {"period": sales.period, "values": fmt_sales(sales, metrics), "sources": files}
    except (OSError, ValueError, csv.Error) as exc:
        return stop("insufficient_data", failure(exc))

    facts = [f"{event}｜外卖｜{sales.period}（含首尾）", fmt_sales(sales, metrics) + "。",
             f"外卖商品：{'、'.join(skus)}（每日未记录的目录内商品按零计）。"]
    notes = ()
    if plan.comparison_year is not None:
        try:
            base_window = get_window(plan.comparison_year)
            base, base_files = data.delivery_sales(*base_window, skus)
        except (OSError, ValueError, csv.Error) as exc:
            notes = (f"无法完成所请求的对比：{failure(exc)}",)
        else:
            files += base_files
            facts.append(f"基期 {base.period}（含首尾）：{fmt_sales(base, metrics)}。")
            change = "；".join(delta(metric.value(sales), metric.value(base), metric) for metric in metrics)
            facts.append(f"两期活动窗口比较：{change}。")
            observed[COMPARE] = {"period": base.period, "values": fmt_sales(base, metrics), "change": change,
                                 "sources": base_files}
    return Report("partial" if notes else "complete", tuple(facts), notes,
                  f"来源：合成演示数据（data/business_terms.csv、data/campaign_windows.csv、"
                  f"data/products.csv、data/delivery_products.csv、{'、'.join(files)}）；"
                  f"指标口径：{METRIC_VERSION}（data/metrics.csv）。")


def build_report(data: DemoData, intent: Intent, aliases: dict[str, str]) -> Report:
    def note(text: str, status: str = "needs_input") -> Report:
        return Report(status, (), (text,), "")
    if intent.kind == "clarify":
        return note("查询条件还不明确。请确认商品或品类、月份、地区和比较基准，或用 /sales 明确指定。")
    event = data.event_names.get((intent.product or "").casefold())
    if event and intent.kind not in ("definition", "unsupported") and not intent.unsupported:
        definition, source = data.definitions[event]
        return Report("insufficient_data", (f"{event}：{definition}",),
                      ("活动日级查询只支持外卖实绩；月报无法替代该活动的销售数据。",), f"来源：{source}。")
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
        return note(f"这个地区不在 Demo 范围内，请选择{'、'.join(data.regions)}或全部区域。")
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
    base_period = None
    if intent.comparison not in (None, "none"):
        if is_comparison(intent.comparison):
            base_period = baseline(intent.comparison, current_period)
        if not base_period or not is_month(base_period) or base_period >= current_period:
            return note("请确认早于本期的比较月份，例如去年同期、上月或 YYYY-MM。")
    basis = "不比较" if intent.comparison == "none" else base_period or "待确认"
    contract = f"查询条件：{'、'.join(m.name for m in metrics)}｜比较基准：{basis}"

    def source_for(*periods: str) -> str:
        files = "、".join(f"data/sales/{period}.csv" for period in dict.fromkeys(periods) if period in data.periods)
        store_source = "；门店目录：data/stores.csv" if store is not None else ""
        return (f"来源：{SOURCE}（{files or '未找到对应月份文件'}）；"
                f"指标口径：{METRIC_VERSION}（data/metrics.csv）{store_source}。")

    def sales(period: str) -> Sales:
        return (data.sales_for(data.categories[target], period, region, store=store) if category
                else data.sales(target, period, region, store=store))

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
    if intent.comparison == "none":
        notes = ("未做比较，无法判断增减或解释变化。",) if intent.kind == "why" else ()
        return Report("partial" if notes else "complete", tuple(facts), notes, source)
    assert base_period is not None  # An explicit comparison was validated before either query.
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
        self.on_plan: Callable[[CampaignPlan], None] = lambda plan: None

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
            return Reply("model_unavailable", "未设置模型。可用 /sales 或 /campaign 离线查数，或用 /define 查询术语。")
        self.pending = question
        return self.retry()

    def retry(self) -> Reply:
        question, old = self.pending, self.previous
        if question is None:
            return Reply("needs_input", "当前没有需要重试的请求。")
        if self.model is None:
            return Reply("model_unavailable", "当前未设置模型；可另用 /sales 离线查数。")
        next_intent = old

        def execute(action: Intent | CampaignPlan) -> Execution:
            nonlocal next_intent
            if isinstance(action, CampaignPlan):
                observations: dict[str, dict] = {}
                report = campaign_report(self.data, action, self.on_plan, observations)
                next_intent = None
                return Execution(report, observations)
            report, next_intent = self._query(action, old)
            return Execution(report, {"query_demo_data": asdict(report)})

        try:
            reply = self.model.run(question, asdict(old) if old else None, execute)
        except IntentError as exc:
            return Reply("needs_input", str(exc))
        except ModelError as exc:
            hint = "可用 /retry 重试。" if exc.retryable else "处理好模型服务后，可用 /retry 继续。"
            return Reply("model_unavailable", f"{exc} {hint} 也可用 /sales 离线查数。")
        self.previous, self.pending = next_intent, None
        return reply
