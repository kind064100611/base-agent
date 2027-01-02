"""Read-only metadata assets derived from the loaded business configuration."""
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .csv_io import catalog_rows


def describe_asset(kind: str, key: str, name: str, source: str, details: dict,
                   aliases: tuple[str, ...] = ()) -> dict:
    asset = {"asset_id": f"{kind}:{key}", "kind": kind, "name": name, "aliases": list(aliases),
             "source": source, "details": details}
    encoded = json.dumps(asset, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {**asset, "revision": sha256(encoded).hexdigest()}


def asset_summary(asset: dict) -> dict:
    return {"asset_id": asset["asset_id"], "kind": asset["kind"], "name": asset["name"],
            "aliases": list(asset["aliases"])}


@dataclass(frozen=True)
class SupportAsset:
    asset: dict
    routes: frozenset[str]
    knowledge_kind: str


def load_support_assets(path: Path) -> tuple[SupportAsset, ...]:
    columns = ["id", "name", "routes", "knowledge_kind", "data_source", "read_with", "description"]
    assets = []
    for where, (key, name, route_labels, kind, data_source, tools, description) in catalog_rows(
        path, columns, ("knowledge_kind",)
    ):
        routes = frozenset(route_labels.split("|"))
        if routes - {"waybill", "support_info", "support_case"} or kind not in ("", "help", "policy"):
            raise ValueError(f"{where}: 未登记的客服资产路由或资料类型。")
        asset = describe_asset("support", key, name, f"data/semantics/{path.name}#{key}",
                               {"data_source": data_source, "read_with": tools.split("|"), "description": description})
        assets.append(SupportAsset(asset, routes, kind))
    return tuple(assets)


def asset_ref(asset: dict) -> dict:
    return {key: asset[key] for key in ("asset_id", "source", "revision")}


def asset_citation(ref: dict) -> str:
    return f"{ref['source']}@{ref['revision'][:12]}"


def metadata_citation(refs: Iterable[dict]) -> str:
    citations = dict.fromkeys(asset_citation(ref) for ref in refs)
    return "元数据：" + "、".join(citations) + "。" if citations else ""
