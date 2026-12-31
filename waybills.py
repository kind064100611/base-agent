"""Host-side waybill records; not part of the document index."""
from collections.abc import Iterable
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints


ProofRef = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Waybill(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: Annotated[str, Field(pattern=r"^WB-[0-9]{4}$")]
    owner: Annotated[str, Field(pattern=r"^customer-[a-z]+$")]
    status: str
    scanned_at: str
    declared_value: bool | None = None
    stage: Literal["pending_dispatch", "in_transit", "delivered", "lost", "returned", "unknown"] = "unknown"
    delivered_on: date | None = None
    recipient_confirmed: StrictBool | None = None
    incident: Literal["damage", "loss"] | None = None
    incident_on: date | None = None
    value_cents: Annotated[int, Field(gt=0)] | None = None
    value_proof: ProofRef | None = None
    damage_proof: ProofRef | None = None
    opening_video: ProofRef | None = None
    delivery_proof: ProofRef | None = None
    loss_proof: ProofRef | None = None
    sender_approval: ProofRef | None = None


def waybill_revision(item: Waybill) -> str:
    return sha256(item.model_dump_json().encode()).hexdigest()


def waybill_list_revision(records: Iterable[Waybill], customer: str) -> str:
    entries = sorted((item.id, waybill_revision(item)) for item in records if item.owner == customer)
    return sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def read_waybills(root: Path) -> dict[str, Waybill]:
    rows = json.loads((root / "waybills.json").read_text(encoding="utf-8"))
    waybills = [Waybill.model_validate(row) for row in rows]
    by_id = {item.id: item for item in waybills}
    if len(by_id) != len(waybills):
        raise ValueError("运单号重复。")
    return by_id
