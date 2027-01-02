"""Typed, route-scoped semantic models; no policy evaluation or workflow execution."""
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .assets import describe_asset


Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Route = Literal["sales", "waybill", "support_info", "support_case"]


class _Document(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Concept(_Document):
    id: Identifier
    name: NonEmpty
    definition: NonEmpty


class Relation(_Document):
    subject: Identifier
    predicate: Identifier
    object: Identifier


class EvidenceContract(_Document):
    conclusion: NonEmpty
    requires: Annotated[list[Identifier], Field(min_length=1)]
    boundary: NonEmpty


class DomainModel(_Document):
    id: Identifier
    name: NonEmpty
    routes: Annotated[list[Route], Field(min_length=1)]
    concepts: Annotated[list[Concept], Field(min_length=1)]
    relations: list[Relation]
    evidence: Annotated[list[EvidenceContract], Field(min_length=1)]

    @model_validator(mode="after")
    def references(self):
        ids = {concept.id for concept in self.concepts}
        if len(ids) != len(self.concepts) or len(set(self.routes)) != len(self.routes):
            raise ValueError("本体概念 ID 和业务路线不得重复。")
        if any(edge.subject not in ids or edge.object not in ids for edge in self.relations):
            raise ValueError("本体关系须引用本域登记的概念。")
        if any(not set(contract.requires) <= ids for contract in self.evidence):
            raise ValueError("证据要求须引用本域登记的概念。")
        return self

    def asset(self) -> dict:
        details = self.model_dump(exclude={"id", "name", "routes"})
        return describe_asset("ontology", self.id, self.name, f"data/semantics/ontology/{self.id}.json", details)


def load_domain_models(directory: Path) -> tuple[DomainModel, ...]:
    domains = []
    routes = set()
    for path in sorted(directory.glob("*.json")):
        model = DomainModel.model_validate_json(path.read_bytes())
        if model.id != path.stem or routes.intersection(model.routes):
            raise ValueError("本体 ID 必须与文件名匹配，且每条业务路线只能登记在一个本体中。")
        domains.append(model)
        routes.update(model.routes)
    if routes != {"sales", "waybill", "support_info", "support_case"}:
        raise ValueError("本体必须覆盖已登记的销售、查单、资料查询和个案路线。")
    return tuple(domains)
