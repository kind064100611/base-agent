"""Validated metadata for reviewed Markdown wiki pages."""
from datetime import date
from hashlib import sha256
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, StringConstraints, model_validator
import yaml

ID_PATTERN = r"^[a-z][a-z0-9_]*$"
NonEmpty = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1)]
Digest = Annotated[StrictStr, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


def iso_day(value: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Wiki 日期必须为 YYYY-MM-DD。")
    return date.fromisoformat(value)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceSection(_Model):
    heading: tuple[NonEmpty, ...]  # An empty path names the article's own body.
    checksum: Digest
    quotes: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    article: NonEmpty | None = None  # Optional alternate published article title.


class PageMetadata(_Model):
    wiki_id: Annotated[StrictStr, StringConstraints(pattern=ID_PATTERN)]
    title: NonEmpty
    category: NonEmpty
    summary: NonEmpty
    version: Annotated[StrictStr, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    effective_from: StrictStr
    effective_to: StrictStr
    status: Literal["ACTIVE", "DEPRECATED"]
    tenant_id: Annotated[StrictStr, StringConstraints(pattern=r"^[a-z0-9-]+$")]
    acl: Annotated[StrictStr, StringConstraints(pattern=r"^(public|customer-[a-z]+)$")]
    source_article: NonEmpty
    source_id: Annotated[StrictStr, StringConstraints(pattern=r"^[a-z0-9-]+$")]
    sources: Annotated[tuple[SourceSection, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_metadata(self):
        if self.start > self.end:
            raise ValueError("Wiki 生效区间无效。")
        if self.status == "DEPRECATED" and self.end == date.max:
            raise ValueError("归档词条必须有明确的生效截止日期。")
        paths = {self.source_path(source) for source in self.sources}
        if len(paths) != len(self.sources):
            raise ValueError("Wiki 引用了重复的来源小节。")
        if not any(path[0] == self.source_article for path in paths):
            raise ValueError("Wiki 必须引用主发布文章的原文。")
        return self

    def source_path(self, source: SourceSection) -> tuple[str, ...]:
        return (source.article or self.source_article, *source.heading)

    @property
    def start(self) -> date:
        return iso_day(self.effective_from)

    @property
    def end(self) -> date:
        return iso_day(self.effective_to)


class OriginalSection(_Model):
    source_id: Annotated[StrictStr, StringConstraints(pattern=r"^[a-z0-9-]+$")]
    version: NonEmpty
    text: Annotated[StrictStr, StringConstraints(min_length=1)]


class CatalogPage(_Model):
    meta: PageMetadata
    links: tuple[Annotated[StrictStr, StringConstraints(pattern=ID_PATTERN)], ...]
    originals: tuple[OriginalSection, ...]


class ReleaseManifest(_Model):
    schema_version: Literal[3]
    inputs: dict[str, Digest]
    pages: dict[str, Digest]
    catalog: dict[str, CatalogPage]
    introduction: StrictStr

    @model_validator(mode="after")
    def _validate_catalog(self):
        if self.inputs.keys() != {"policy.md", "publication.csv"} or not self.pages or self.pages.keys() != self.catalog.keys():
            raise ValueError("Wiki 发布快照缺少政策来源或词条目录。")
        for path, page in self.catalog.items():
            if path != f"pages/{page.meta.wiki_id}.{page.meta.version}.md" or len(page.originals) != len(page.meta.sources):
                raise ValueError("Wiki 发布快照的词条目录无效。")
            for source, original in zip(page.meta.sources, page.originals, strict=True):
                if sha256(original.text.encode()).hexdigest() != source.checksum:
                    raise ValueError("Wiki 发布快照的原文与引用指纹不符。")
        return self


class _FrontmatterLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # The safe loader normally silently overwrites duplicate metadata keys.
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError("Wiki YAML 键必须是唯一的字符串。")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def parse_page(text: str) -> tuple[PageMetadata, str]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("Wiki 词条缺少 YAML 头。")
    end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), None)
    if end is None or not (body := "".join(lines[end + 1:])).strip():
        raise ValueError("Wiki 词条缺少 YAML 结束标记或正文。")
    try:
        values = yaml.load("".join(lines[1:end]), Loader=_FrontmatterLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Wiki YAML 头无效。") from exc
    return PageMetadata.model_validate(values), body
