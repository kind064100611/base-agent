"""Offline campaign plans and literal product references."""
from dataclasses import dataclass

PRODUCTS = "get_delivery_products"


def activity_reference(value: str, question: str) -> str:
    if not isinstance(value, str) or not value.strip() or value not in question:
        raise ValueError("商品条件必须对应问题原话。")
    return value.strip()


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
