"""Local guardrails for recognizable scope; not a general Chinese parser."""
import re
from typing import TYPE_CHECKING

from data import DemoData, month

if TYPE_CHECKING:
    from agent import Intent

NO_COMPARISON = ("不比较", "不用比较", "只看实绩")
YEAR_ON_YEAR = ("同比", "去年同期", "去年同月")
MONTH_ON_MONTH = ("环比", "上月", "上个月")
DATES = re.compile(r"(?<![0-9])[0-9]{4}(?:-|年)[0-9]{1,2}月?(?![0-9])|上个月|上月|本月|这个月")
UNSUPPORTED = re.compile(
    r"外卖|堂食|到店|渠道|小程序|团购|会员|促销|节假日|工作日|周末|"
    r"排除|剔除|不含|不包括|不要看|不看|以外|之外|除了|"
    r"今年|去年(?!同期|同月)|全年|整年|今天|昨天|前天|本周|上周|季度|财年|财务月|"
    r"[0-9]{4}(?:-|年)[0-9]{1,2}(?:-|月)[0-9]{1,2}|"
    r"[0-9]{1,2}月[0-9]{1,2}(?:日|号)|[0-9]{1,2}月\s*(?:到|至|[-—~～])\s*[0-9]|"
    r"近[一二两三四五六七八九十0-9]+个月|[0-9]{4}年(?![0-9])"
)
DEFINITION = re.compile(r"是什么|什么意思|怎么定义|什么口径|如何定义|怎么算|怎么计算|扣退货吗|含不含退货|^请?解释")
SALES_WORDS = re.compile(r"卖|表现|实绩|下滑|下降|增长|多少|对比|相比")
ALL_REGIONS = ("全部", "全部区域", "全国")
STANDARD_REGIONS = ("华东", "华南", "华北", "华中", "西北", "西南", "东北")
OTHER_METRICS = ("净利润", "毛利率", "毛利", "客单价", "订单数", "铺货率", "复购率")


def mentions(text: str, labels) -> tuple[str, ...]:
    """Prefer the longest label at a position, and keep SKU tokens whole."""
    parts = []
    for label in sorted({s.casefold() for s in labels}, key=lambda s: (-len(s), s)):
        part = re.escape(label)
        if label[0].isascii() and label[0].isalnum():
            part = r"(?<![a-z0-9])" + part
        if label[-1].isascii() and label[-1].isalnum():
            part += r"(?![a-z0-9])"
        parts.append(part)
    if not parts:
        return ()
    return tuple(dict.fromkeys(match.group() for match in re.finditer("|".join(parts), text.casefold())))


def preflight(question: str, data: DemoData) -> tuple[str, str] | None:
    is_definition = DEFINITION.search(question) and not SALES_WORDS.search(question)
    events = {data.event_names[label] for label in mentions(question, data.event_names)}
    if events:
        if len(events) != 1:
            return "needs_input", "请先指定一个活动术语。"
        event = events.pop()
        description, source = data.definitions[event]
        text = f"{event}：{description}\n来源：{source}。"
        if is_definition:
            return "complete", text
        return "insufficient_data", text + "\n当前只有 SKU × 门店 × 自然月的销售数据，无法报告该活动的销售表现。"
    if is_definition:
        return None
    other_metrics = mentions(question, (label for label in OTHER_METRICS if label not in data.metric_names))
    if other_metrics:
        return "unsupported", f"此指标暂无定义或可用数据：{other_metrics[0]}。请在 /knowledge 查看可用指标。"
    other_regions = mentions(question, (label for label in STANDARD_REGIONS if label not in data.regions))
    if other_regions:
        return "unsupported", f"地区「{other_regions[0]}」未登记在 Demo 中，未查询其他区域。"
    unsupported = UNSUPPORTED.search(question)
    stores = mentions(question, data.store_ids)
    if unsupported or stores:
        label = unsupported.group() if unsupported else stores[0]
        return "unsupported", (f"「{label}」涉及的查询条件暂不支持。请选择登记的商品或品类、"
                               "一个完整自然月（YYYY-MM）及已登记地区；无法按渠道、门店或活动日取数。")
    return None


def comparison_key(text: str | None) -> tuple[str, str | None]:
    if text in NO_COMPARISON:
        return "none", None
    if text in YEAR_ON_YEAR:
        return "yoy", None
    if text in MONTH_ON_MONTH:
        return "mom", None
    return "date", month(text or "")


def scope_problem(question: str, intent: "Intent", data: DemoData, aliases: dict[str, str]) -> str | None:
    """Reject model decisions that omit or contradict a known explicit condition."""
    subjects = mentions(question, (*data.subjects, *aliases))
    selection = intent.product.casefold() if intent.product else ""
    chosen = {aliases[selection]} if selection in aliases else data.subject_matches(selection)
    for label in subjects:
        explicit = {aliases[label]} if label in aliases else data.subject_matches(label)
        if not chosen or not chosen <= explicit:
            return "未能确认你指定的商品或品类；请明确一个对象，或使用 /sales 指定条件。"

    regions = set(mentions(question, (*data.regions, *ALL_REGIONS)))
    if regions and regions != {intent.region}:
        return "未能确认你指定的地区；请选择一个地区或全部区域。"

    metric_names = set(mentions(question, data.metric_names))
    if metric_names:
        explicit_metrics = {data.metric_names[label] for label in metric_names}
        selected_metrics = ({data.metric_names.get(intent.metric)} if intent.metric else set(data.metrics.values()))
        if explicit_metrics != selected_metrics or (len(explicit_metrics) == 1 and not intent.metric):
            return "未能确认你指定的指标；请明确净销量、净销售额，或用 /sales 指定指标。"

    comparisons = set(mentions(question, (*NO_COMPARISON, *YEAR_ON_YEAR, "环比")))
    for date in DATES.finditer(question):
        value = date.group()
        if re.search(r"(?:(?<!同)(?<!环)比|与|跟|和)\s*$", question[:date.start()]):
            comparisons.add(value)
        elif month(value) != month(intent.period or ""):
            return "未能确认你指定的本期月份；请用 YYYY-MM 明确本期和比较基准。"
    if comparisons and {comparison_key(label) for label in comparisons} != {comparison_key(intent.comparison)}:
        return "未能确认你指定的比较基准；请选择上月、去年同期或一个指定月份。"
    return None
