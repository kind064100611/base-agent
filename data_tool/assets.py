"""Read-only metadata assets derived from the loaded business configuration."""
from collections.abc import Iterable
from hashlib import sha256
import json


def describe_asset(kind: str, key: str, name: str, source: str, details: dict,
                   aliases: tuple[str, ...] = ()) -> dict:
    asset = {"asset_id": f"{kind}:{key}", "kind": kind, "name": name, "aliases": list(aliases),
             "source": source, "details": details}
    encoded = json.dumps(asset, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {**asset, "revision": sha256(encoded).hexdigest()}


def asset_ref(asset: dict) -> dict:
    return {key: asset[key] for key in ("asset_id", "source", "revision")}


def asset_citation(ref: dict) -> str:
    return f"{ref['source']}@{ref['revision'][:12]}"


def metadata_citation(refs: Iterable[dict]) -> str:
    citations = dict.fromkeys(asset_citation(ref) for ref in refs)
    return "元数据：" + "、".join(citations) + "。" if citations else ""
