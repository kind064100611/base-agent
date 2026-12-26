"""Validate campaign date references and display offline plans."""
from dataclasses import dataclass
import re

WINDOW = "get_campaign_window"
PRODUCTS = "get_delivery_products"
SALES = "query_delivery_sales"
COMPARE = "compare_campaign_delivery"
CAMPAIGN_TOOLS = frozenset({WINDOW, PRODUCTS, SALES, COMPARE})
_YEAR_MENTION = re.compile(r"(?<![0-9])([0-9]{4})\s*年|今年|前年|去年(?!同期)")


def activity_reference(value: str, question: str) -> str:
    if not isinstance(value, str) or not value.strip() or value not in question:
        raise ValueError("活动、年份和商品条件必须对应问题原话。")
    return value.strip()


def _year(text: str, now: int, *, current: int | None = None) -> int:
    if text in ("同比", "去年同期") and current is not None:
        return current - 1
    if text in ("今年", "去年", "前年"):
        return now - ("今年", "去年", "前年").index(text)
    if match := re.fullmatch(r"([0-9]{4})\s*年?", text):
        year = int(match[1])
        if year:
            return year
    raise ValueError("只支持明确的活动年份，例如 2025 年、去年，或按去年同一活动做同比。")


def campaign_years(question: str, now: int, year_ref: str | None, comparison_ref: str | None) -> tuple[int, int | None]:
    base_text = activity_reference(comparison_ref, question) if comparison_ref else None
    if base_text is None and re.search(r"(?<!不)同比|(?:和|跟|比|较)\s*(?:去年|前年|[0-9]{4}\s*年)", question):
        if not re.search(r"不(?:做|用|看)?(?:比较|对比|同比)", question):
            raise ValueError("原话要求比较，请保留比较年份或同比表达。")
    primary_text = question.replace(base_text, "", 1) if base_text else question
    years = {_year(match[0], now) for match in _YEAR_MENTION.finditer(primary_text)}
    if year_ref is not None:
        years.add(_year(activity_reference(year_ref, primary_text), now))
    if len(years) > 1:
        raise ValueError("活动主期年份不明确，请指定要查哪一年的活动。")
    year = next(iter(years), now)
    base = _year(base_text, now, current=year) if base_text else None
    if base is not None and not 1 <= base < year:
        raise ValueError("活动比较年份必须早于本期。")
    return year, base


@dataclass(frozen=True)
class CampaignPlan:
    event: str
    year: int
    products: tuple[str, ...] | None = None
    metrics: tuple[str, ...] | None = None
    comparison_year: int | None = None

    def render(self) -> str:
        products = "、".join(self.products) if self.products else "外卖目录内全部商品"
        metrics = "、".join(self.metrics) if self.metrics else "净销量、净销售额"
        steps = ["执行计划（自动执行）",
                 f"1. [{WINDOW}] 查 {self.year} 年「{self.event}」的活动日期范围。",
                 f"2. [{PRODUCTS}] 查外卖商品目录，范围：{products}。",
                 f"3. [{SALES}] 读取活动期间的外卖日销售 CSV，汇总{metrics}；日文件内未记录的 SKU 按零计。"]
        if self.comparison_year is not None:
            steps.append(f"4. [{COMPARE}] 查 {self.comparison_year} 年同一活动，用相同商品和指标比较。")
        return "\n".join(steps)
