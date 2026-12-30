"""Bounded navigation of already authorized Wiki directories and pages."""
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import PolicyWiki

MAX_PAGES = 3  # An initial page and at most two further pages per request.


def validate_directory(wiki: "PolicyWiki", index: dict, *, customer: str | None, tenant_id: str) -> None:
    day = date.fromisoformat(index["as_of"])
    if index["entries"] != wiki.list_index(day, customer=customer, tenant_id=tenant_id):
        raise ValueError("Wiki 目录已变更或无法复核权限，请重新查证。")


def lookup_page(wiki: "PolicyWiki", wiki_id: str, day: date, *, customer: str | None, tenant_id: str,
                pages: dict[str, dict], index: dict | None, from_evidence: str | None) -> tuple[dict, str | None]:
    if from_evidence is not None:
        parent = pages.get(from_evidence)
        if parent is None or parent["as_of"] != day.isoformat() or wiki_id not in parent["links"]:
            raise ValueError("只能沿本轮同一适用日期的词条关联链接读取。")
        wiki.validate_receipt(parent, customer=customer, tenant_id=tenant_id)
    elif index is None or index["as_of"] != day.isoformat() or not any(
            row["wiki_id"] == wiki_id for row in index["entries"]):
        raise ValueError("请从本轮该日期的 Wiki 目录选择词条；未找到适用词条时说明缺口。")

    for evidence_id, page in pages.items():
        if (page["wiki_id"], page["as_of"]) == (wiki_id, day.isoformat()):
            wiki.validate_receipt(page, customer=customer, tenant_id=tenant_id)
            return page, evidence_id
    if len(pages) >= MAX_PAGES:
        raise ValueError("本轮最多读取 3 个 Wiki 词条页（首读及两次补读）；仍缺条款时请说明缺口。")
    page = wiki.lookup(wiki_id, day, customer=customer, tenant_id=tenant_id)
    if page is None:
        raise ValueError("没有找到该日期可读取的 Wiki 词条，不能据此判断政策。")
    return page, None
