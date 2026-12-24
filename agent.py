"""One conversational workflow: interpret, resolve, query, and deliver verified facts."""
from dataclasses import asdict, dataclass
from typing import Protocol

from data import METRIC_VERSION, SOURCE, DemoData, Sales, amount, comparison_month, delta, month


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
    def parse(cls, value: dict, question: str) -> "Intent":
        try:
            intent = cls(**value)
        except TypeError as exc:
            raise ModelError("模型返回的提问条件不符合约定，请重试。", True) from exc
        if (intent.kind not in ("definition", "actuals", "why", "unsupported")
                or type(intent.follow_up) is not bool
                or any(v is not None and (not isinstance(v, str) or not v.strip() or v not in question)
                       for k, v in asdict(intent).items() if k not in ("kind", "follow_up"))):
            raise ModelError("模型返回了无法从你原话确认的条件，请重试或换个问法。", True)
        return intent


@dataclass(frozen=True)
class Report:
    status: str
    facts: tuple[str, ...]
    notes: tuple[str, ...]
    source: str

    def render(self, focus: str | None = None) -> str:
        facts = tuple(f"重点：{line}" if line == focus else line for line in self.facts)
        return "\n".join(filter(None, (*facts, *self.notes, self.source)))


@dataclass(frozen=True)
class Reply:
    status: str
    text: str


class Model(Protocol):
    def interpret(self, question: str, previous: dict | None) -> Intent: ...
    def choose_focus(self, question: str, report: Report) -> int | None: ...


SALES_METRICS = {"净销量": "净销量", "销量": "净销量", "净销售额": "净销售额", "销售额": "净销售额"}
SALES_MESSAGES = {"not_launched": "该商品尚未上市", "not_listed": "所选范围未铺货",
                  "missing": "缺少销售分区，不能把缺数据当成零销量"}


def comparison_facts(current: Sales, base: Sales) -> tuple[list[str], str | None]:
    if base.status != "ok":
        return [], f"无法和 {base.period} 比较：{SALES_MESSAGES[base.status]}。"
    if current.stores != base.stores:
        return [], f"无法和 {base.period} 比较：两期可售门店范围不同。"
    return [f"基期 {base.period}：净销量 {base.units:,} 件，净销售额 {amount(base.cents)} 元。",
            f"与 {base.period} 相比，{delta(current.units, base.units, '净销量')}；"
            f"{delta(current.cents, base.cents, '净销售额')}。"], None


def build_report(data: DemoData, intent: Intent) -> Report:
    def note(text: str, status: str = "needs_input") -> Report:
        return Report(status, (), (text,), "")

    if intent.kind == "unsupported" or intent.unsupported:
        return note("这个条件或任务暂不支持。查销量时，请用商品目录中的名称或 SKU，"
                    "并选择一个完整自然月（YYYY-MM），例如「晨光拿铁 2026-06 卖得怎么样？」。", "unsupported")
    if intent.kind == "definition":
        term = intent.term or ""
        if not term:
            return note("你想了解哪个指标？请提供指标名称。")
        if term not in data.definitions:
            return note("在当前指标词典里没找到这个定义，无法确认。", "insufficient_data")
        return Report("complete", (f"{term}：{data.definitions[term]}",), (),
                      f"来源：合成指标词典 {METRIC_VERSION}（data/definitions.csv）。")
    if intent.metric and intent.metric not in SALES_METRICS:
        return note("此指标暂无定义或可用数据，只支持净销量和净销售额。", "unsupported")
    if not intent.product:
        return note("要查哪款商品？请提供商品名称或 SKU。")
    skus = data.products_matching(intent.product)
    if len(skus) != 1:
        return note("找到多个同名商品，请提供 SKU：" + "、".join(skus) + "。" if skus else "没找到这款商品，请核对名称或提供 SKU。")
    if intent.region not in (None, "全部", "全部区域", "全国", *data.regions):
        return note(f"这个地区不在 Demo 范围内，请选择{'、'.join(data.regions)}或全部区域。")
    current_period = month(intent.period or "")
    if not current_period:
        return note("要看哪个完整自然月？请用 YYYY-MM，例如 2026-06。")
    sku = skus[0]
    region = intent.region if intent.region in data.regions else None
    title = f"{data.products[sku].name}（{sku}）｜{region or '全部演示区域'}｜{current_period}"

    def source_for(*periods: str) -> str:
        files = "、".join(f"data/sales/{period}.csv" for period in periods if period in data.periods)
        return f"来源：{SOURCE}（{files or '未找到对应月份文件'}）；口径：{METRIC_VERSION}（自然月、减退货／退款、不含取消）。"

    source = source_for(current_period)
    current = data.sales(sku, current_period, region)
    if current.status != "ok":
        return Report("insufficient_data", (title,), (SALES_MESSAGES[current.status] + "，无法报告完整实绩。",), source)
    facts = [title, f"净销量 {current.units:,} 件；净销售额 {amount(current.cents)} 元。"]
    if not intent.comparison:
        return Report("needs_input", tuple(facts), ("需要和去年同期、上月，还是某个指定月份比较？不比较也可以。",), source)
    if intent.comparison in ("不比较", "不用比较", "只看实绩"):
        notes = ("未做比较，无法判断增减或解释变化。",) if intent.kind == "why" else ()
        return Report("partial" if notes else "complete", tuple(facts), notes, source)
    base_period = comparison_month(intent.comparison, current_period)
    if not base_period or base_period >= current_period:
        return Report("needs_input", tuple(facts), ("请确认早于本期的比较月份，例如去年同期、上月或 YYYY-MM。",), source)
    base = data.sales(sku, base_period, region)
    source = source_for(current_period, base_period)
    extra, problem = comparison_facts(current, base)
    if problem:
        return Report("partial", tuple(facts), (problem,), source)
    facts.extend(extra)
    notes = ()
    if intent.kind == "why":
        prior = {area: (units, cents) for area, units, cents in base.by_region}
        for area, units, cents in current.by_region:
            old_units, old_cents = prior[area]
            facts.append(f"{area}：净销量差额 {units - old_units:+,} 件，净销售额差额 {amount(cents - old_cents)} 元。")
        notes = ("这些数据只能说明变化来自哪些区域；没有促销或客流等证据，无法确认变化原因。",)
    return Report("partial" if notes else "complete", tuple(facts), notes, source)


@dataclass
class Attempt:
    question: str
    intent: Intent | None = None
    report: Report | None = None


class Agent:
    def __init__(self, model: Model, data: DemoData):
        self.model, self.data = model, data
        self.previous: Intent | None = None
        self.attempt: Attempt | None = None

    def reset(self) -> None:
        self.previous = self.attempt = None

    def ask(self, question: str) -> Reply:
        self.attempt = Attempt(question)
        return self.retry()

    def retry(self) -> Reply:
        a = self.attempt
        if a is None:
            return Reply("needs_input", "当前没有需要重试的请求。")
        try:
            if a.intent is None:
                intent = self.model.interpret(a.question, asdict(self.previous) if self.previous else None)
                old = self.previous
                if intent.follow_up and old and old.kind != "unsupported" and intent.kind != "unsupported":
                    fields = {k: v for k, v in asdict(intent).items() if v is not None and k not in ("kind", "follow_up")}
                    if intent.kind == old.kind or {intent.kind, old.kind} <= {"actuals", "why"}:
                        # New product or reporting period does not inherit an old comparison silently.
                        if (intent.product and intent.product != old.product) or (intent.period and intent.period != old.period):
                            fields.setdefault("comparison", None)
                        intent = Intent(**{**asdict(old), **fields, "kind": intent.kind, "unsupported": intent.unsupported})
                a.intent = intent
            if a.report is None:
                a.report = build_report(self.data, a.intent)
            report = a.report
            focus = None
            if report.status in ("complete", "partial") and a.intent.kind != "definition" and len(report.facts) > 2:
                index = self.model.choose_focus(a.question, report)
                if index is not None:
                    if type(index) is not int or not 1 <= index < len(report.facts):
                        raise ModelError("模型返回了无效的证据编号，请重试。", True)
                    focus = report.facts[index]
            self.previous = a.intent if a.intent.kind != "unsupported" and report.status != "unsupported" else None
            self.attempt = None
            return Reply(report.status, report.render(focus).strip())
        except ModelError as exc:
            text = str(exc)
            if a.report:
                text = f"数据已核验，分析未完成。\n{a.report.render().strip()}\n{text}"
            if not exc.retryable:
                # Keep the checkpoint for an explicit retry after the user restores access.
                text += " 处理好模型服务后，可用 /retry 继续。"
            else:
                text += " 可用 /retry 重试。"
            return Reply("model_unavailable", text)
