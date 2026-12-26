"""Validate campaign date references and display offline plans."""
from dataclasses import dataclass
import re

PRODUCTS = "get_delivery_products"
_YEAR_MENTION = re.compile(r"(?<![0-9])([0-9]{4})\s*年|今年|前年|去年(?!同期)")


def activity_reference(value: str, question: str) -> str:
    if not isinstance(value, str) or not value.strip() or value not in question:
        raise ValueError("活动、年份和商品条件必须对应问题原话。")
    return value.strip()


def _year(text: str, now: int) -> int:
    if text in ("今年", "去年", "前年"):
        return now - ("今年", "去年", "前年").index(text)
    if match := re.fullmatch(r"([0-9]{4})\s*年?", text):
        year = int(match[1])
        if year:
            return year
    raise ValueError("只支持明确的活动年份，例如 2025 年、去年，或按去年同一活动做同比。")


def campaign_years(question: str, now: int, year_ref: str | None, comparison: str | None,
                   baseline: str | None) -> tuple[int, int | None]:
    if comparison is None and re.search(r"(?<!不)同比|(?:和|跟|比|较)\s*(?:去年|前年|[0-9]{4}\s*年)", question):
        if not re.search(r"不(?:做|用|看)?(?:比较|对比|同比)", question):
            raise ValueError("原话要求比较，请保留比较关系。")
    years = {_year(match[0], now) for match in _YEAR_MENTION.finditer(question)}
    base = None
    if comparison == "explicit":
        if not re.fullmatch(r"[0-9]{4}", baseline or ""):
            raise ValueError("指定活动基期时请提供四位年份。")
        base = int(baseline)
    if year_ref is not None:
        year = _year(activity_reference(year_ref, question), now)
    elif comparison in ("previous_period", "previous_year"):
        year = now
    else:
        primary_years = years - {base}
        if len(primary_years) > 1:
            raise ValueError("活动主期年份不明确，请指定要查哪一年的活动。")
        year = next(iter(primary_years), now)
    if comparison in ("previous_period", "previous_year"):
        base = year - 1
    if years - {year, base}:
        raise ValueError("活动主期或基期与原话的年份条件冲突。")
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
                 f"1. 查 {self.year} 年「{self.event}」的活动日期范围。",
                 f"2. 查外卖商品目录，范围：{products}。",
                 f"3. 读取活动期间的外卖日销售，汇总{metrics}；缺日或缺记录不按零计。"]
        if self.comparison_year is not None:
            steps.append(f"4. 查 {self.comparison_year} 年同一活动，用相同商品和指标比较。")
        return "\n".join(steps)
