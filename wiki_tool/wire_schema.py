"""Wiki tool inputs and receipt schemas, independent of the Agent runtime."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class WikiIndexArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target_date: str | None = Field(None, description="YYYY-MM-DD；个案用核查当天，资料问答用本轮已确认的日期。只有一个日期时可省略。")


class WikiLookupArgs(WikiIndexArgs):
    wiki_id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")] = Field(
        description="使用本轮同日目录中的 wiki_id，或本轮已读词条内的关联 ID。")
    from_evidence: Annotated[str, StringConstraints(pattern=r"^e[1-9][0-9]*$")] | None = Field(
        None, description="沿关联链接读取时，引用链接所在词条的本轮证据 ID；从目录直接读取则省略。")


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


_text = {"type": "string", "minLength": 1}
_id = {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"}
_date = {"type": "string", "format": "date"}
_hash = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
_entry = dict(wiki_id=_id, title=_text, category=_text, summary=_text)
WIKI_INDEX = _object(as_of=_date, entries={"type": "array", "items": _object(**_entry)})
POLICY_ORIGINAL = _object(
    wiki_id=_id, title=_text, version=_text, as_of=_date, effective_from=_date, effective_to=_date,
    status={"enum": ["ACTIVE", "DEPRECATED"]}, tenant_id=_text, acl=_text, source_uri=_text, page_hash=_hash,
    introduction={"type": "string"},
    sections={"type": "array", "minItems": 1, "items": _object(source_uri=_text, heading=_text, checksum=_hash,
                                                              version=_text, text=_text)},
    links={"type": "array", "items": _id, "uniqueItems": True},
)
