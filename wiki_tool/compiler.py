"""Compile reviewed wiki pages against the authoritative local policy and publication table."""
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from data_tool.layout import DEFAULT_DATA, DEFAULT_POLICY_ROOT

from .schema import OriginalSection, PageMetadata, iso_day, parse_page

SOURCE_ROOT = DEFAULT_POLICY_ROOT
ROOT = SOURCE_ROOT / "wiki"
POLICY_SOURCE = (SOURCE_ROOT / "policy.md").relative_to(DEFAULT_DATA.parent).as_posix()
WIKI_SOURCE = ROOT.relative_to(DEFAULT_DATA.parent).as_posix()
MANIFEST = "release.json"
COLUMNS = ["collection", "heading", "id", "topic", "version", "effective_at", "expires_at", "tenant_id", "acl"]
LINKS = re.compile(r"\[\[([^\[\]\n]+)\]\]")
_NUMBER = r"[零〇一二两三四五六七八九十百千万亿\d]+(?:\.\d+)?"
QUANTITIES = re.compile(rf"(?:{_NUMBER}\s*(?:元|%|％|天|(?:个)?(?:自然|工作)日|小时|分钟)|百分之{_NUMBER})")


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def manifest_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Wiki 文件不可用：{path.name}。") from exc


@dataclass(frozen=True)
class Page:
    meta: PageMetadata
    relative_path: str
    page_hash: str
    links: tuple[str, ...]
    originals: tuple[OriginalSection, ...]

    def index_entry(self) -> dict:
        return self.meta.model_dump(include={"wiki_id", "title", "category", "summary"})


@dataclass(frozen=True)
class Release:
    manifest: bytes
    pages: tuple[Page, ...]
    files: Mapping[Path, str]
    introduction: str


def _publication(content: bytes) -> dict[str, dict[str, str]]:
    try:
        reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Wiki 发布列与 publication.csv 不符。")
        result = {}
        for fields in reader:
            if (fields["collection"] or "").strip() != "policy":
                continue
            if None in fields or None in fields.values():
                raise ValueError(f"publication.csv:{reader.line_num} 发布字段不齐。")
            row = {key: value.strip() for key, value in fields.items()}
            if row["heading"] in result:
                raise ValueError("Wiki 来源的政策发布文章标题重复。")
            result[row["heading"]] = row
        return result
    except csv.Error as exc:
        raise ValueError("Wiki 发布表无效。") from exc


def publication_digest(content: bytes) -> str:
    # Only policy rows constitute Wiki authority. Help publication is independent.
    return digest(manifest_bytes(_publication(content)))


def _sections(content: bytes) -> dict[tuple[str, ...], str]:
    from rag_tool.chunks import parse_sections

    _, sections = parse_sections(content.decode("utf-8-sig"), ".md")
    articles, result = {}, {}
    for section in sections:
        path = section.node_path[1:]
        if path:
            article = path[0][0]
            if articles.setdefault(article, section.node_path[:2]) != section.node_path[:2]:
                raise ValueError(f"政策来源有重名文章：{article}。")
        key = tuple(heading for heading, _ in path)
        if key in result:
            raise ValueError(f"政策来源有重名小节：{' > '.join(key)}。")
        result[key] = section.body
    return result


def prepare_draft(source_root: Path, source_ids: list[str]) -> dict:
    """Provide source blocks and exact anchors for an offline model or editor."""
    publication = _publication(read(source_root / "publication.csv"))
    sections = _sections(read(source_root / "policy.md"))
    articles = []
    for title, row in publication.items():
        if source_ids and row["id"] not in source_ids:
            continue
        articles.append({"publication": row, "sections": [
            {"heading": list(path[1:]), "checksum": digest(body.encode()), "text": body}
            for path, body in sections.items() if path and path[0] == title
        ]})
    if set(source_ids) - {article["publication"]["id"] for article in articles}:
        raise ValueError("找不到指定的政策发布 ID。")
    return {"instructions": (
        "把政策按独立业务决策编成候选 Markdown 词条，不按固定长度切片。每页保留适用条件、"
        "处理方式、必要材料、例外和关联链接；未指定的数字、时限和公式不要补写。"
        "保留文首适用日期说明。每个发布小节的完整原文至少在一处引用该小节的正文中保留。"
        "同一词条的历史和现行版本分开，按主发布文章填写日期与权限。跨文章引用须有适用范围及独立出处，"
        "且整页有效期间及读者均可访问引用来源。遇来源冲突交人工审核。候选词条未经审核不可发布。"
    ), "introduction": sections.get((), ""), "articles": articles}


def _check_page(meta: PageMetadata, body: str, publication: dict, sections: dict
                ) -> tuple[tuple[OriginalSection, ...], set[tuple[str, ...]]]:
    row = publication.get(meta.source_article)
    if row is None or (
        row["id"], row["version"], row["effective_at"], row["expires_at"] or "9999-12-31", row["tenant_id"], row["acl"],
    ) != (meta.source_id, meta.version, meta.effective_from, meta.effective_to, meta.tenant_id, meta.acl):
        raise ValueError("Wiki 词条的文章、版本、生效区间、租户或权限与发布表不符。")
    unchecked = "\n".join((meta.title, meta.summary, body))
    body_paragraphs = set(body.strip().split("\n\n"))
    originals, covered = [], set()
    for source in meta.sources:
        path = meta.source_path(source)
        label = " > ".join(path)
        source_row = publication.get(path[0])
        if (
            source_row is None or source_row["tenant_id"] != meta.tenant_id
            or source_row["acl"] not in ("public", meta.acl)
            or not (iso_day(source_row["effective_at"]) <= meta.start <= meta.end
                    <= iso_day(source_row["expires_at"] or "9999-12-31"))
        ):
            raise ValueError(f"Wiki 引用来源不适用于词条的完整生效区间、租户或权限：{label}。")
        original = sections.get(path)
        if original is None or digest(original.encode()) != source.checksum:
            raise ValueError(f"Wiki 引用来源已变更或不存在：{label}。")
        for quote in source.quotes:
            if quote not in original or quote not in body:
                raise ValueError(f"Wiki 未忠实保留校验原文：{quote}。")
            unchecked = unchecked.replace(quote, "")
        originals.append(OriginalSection(source_id=source_row["id"], version=source_row["version"], text=original))
        # Partial citations are allowed, but the complete section must be present in
        # at least one citing page's body, not merely in its YAML quotes.
        if body_paragraphs.issuperset(original.split("\n\n")):
            covered.add(path)
    # The document-wide introduction has no publication ID. Its operating-date
    # rules apply to all articles and must not be dropped or treated as a separate release.
    if (intro := sections.get(())) and not body_paragraphs.issuperset(intro.split("\n\n")):
        raise ValueError("Wiki 未保留政策文首的适用日期说明。")
    if QUANTITIES.search(unchecked):
        raise ValueError("Wiki 的金额、比例和时限须保留在校验原文中。")
    return tuple(originals), covered


def _check_versions_and_links(pages: list[Page]) -> None:
    groups = defaultdict(list)
    for page in sorted(pages, key=lambda page: page.meta.start):
        key = (page.meta.tenant_id, page.meta.wiki_id)
        if groups[key] and page.meta.start <= groups[key][-1].end:
            raise ValueError(f"Wiki 词条生效区间重叠：{page.meta.wiki_id}。")
        groups[key].append(page.meta)
    for page in pages:
        meta = page.meta
        for link in page.links:
            # Because the released Markdown is returned verbatim, links must not reveal a
            # target not visible throughout the linking page's interval and ACL.
            next_day = meta.start.toordinal()
            last_day = meta.end.toordinal()
            for target in groups.get((meta.tenant_id, link), ()):
                if target.acl in ("public", meta.acl) and target.start.toordinal() <= next_day <= target.end.toordinal():
                    next_day = target.end.toordinal() + 1
                    if next_day > last_day:
                        break
            if next_day <= last_day:
                raise ValueError(f"Wiki 关联词条不可在其完整生效区间内访问：{meta.wiki_id} → {link}。")


def compile_release(root: Path, source_root: Path) -> Release:
    inputs = {name: read(source_root / name) for name in ("policy.md", "publication.csv")}
    publication = _publication(inputs["publication.csv"])
    sections = _sections(inputs["policy.md"])
    expected = {path for path in sections if path}
    article_titles = {path[0] for path in expected}
    unregistered = article_titles - publication.keys()
    if unregistered:
        raise ValueError(f"政策正文文章没有发布记录：{'；'.join(sorted(unregistered))}。")
    missing_articles = publication.keys() - article_titles
    if missing_articles:
        raise ValueError(f"Wiki 发布文章没有政策正文：{'；'.join(sorted(missing_articles))}。")
    pages, covered = [], set()
    for path in sorted((root / "pages").glob("*.md")):
        raw = read(path)
        try:
            text = raw.decode("utf-8")
            meta, body = parse_page(text)
            if path.name != f"{meta.wiki_id}.{meta.version}.md":
                raise ValueError("文件名应为 <wiki_id>.<version>.md。")
            originals, retained = _check_page(meta, body, publication, sections)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        covered.update(retained)
        pages.append(Page(meta, f"pages/{path.name}", digest(raw),
                          tuple(dict.fromkeys(LINKS.findall(body))), originals))
    if not pages:
        raise ValueError("Wiki 发布版本至少须包含一个词条。")
    if missing := expected - covered:
        labels = "；".join(" > ".join(path) for path in sorted(missing))
        raise ValueError(f"Wiki 未完整保留已发布政策正文：{labels}。")
    _check_versions_and_links(pages)
    input_hashes = {"policy.md": digest(inputs["policy.md"]), "publication.csv": digest(manifest_bytes(publication))}
    page_hashes = {page.relative_path: page.page_hash for page in pages}
    catalog = {page.relative_path: {"meta": page.meta.model_dump(mode="json"), "links": page.links,
                                    "originals": [section.model_dump(mode="json") for section in page.originals]}
               for page in pages}
    introduction = sections.get((), "")
    manifest = manifest_bytes({"schema_version": 3, "inputs": input_hashes, "pages": page_hashes,
                               "catalog": catalog, "introduction": introduction})
    files = {source_root / name: checksum for name, checksum in input_hashes.items()}
    files.update({root / path: checksum for path, checksum in page_hashes.items()})
    return Release(manifest, tuple(pages), MappingProxyType(files), introduction)
