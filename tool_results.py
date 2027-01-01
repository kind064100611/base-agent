"""JSON Schema contracts for tool receipts at the local execution boundary."""
import json

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import best_match

from wiki_tool.wire_schema import WIKI_INDEX, WIKI_POLICY


class ToolResultError(RuntimeError):
    """A tool produced an invalid receipt, not an invalid user request."""


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array(items, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum}


def nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


TEXT = {"type": "string"}
NONEMPTY = {"type": "string", "minLength": 1}
STATUS = {"enum": ["complete", "partial", "needs_input", "insufficient_data", "unsupported"]}
EVIDENCE_ID = {"type": "string", "pattern": "^e[1-9][0-9]*$"}
DATE = {"type": "string", "format": "date"}
SPAN = {"type": "array", "prefixItems": [NONEMPTY, DATE, DATE], "minItems": 3, "items": False}
COMPARISON = obj(relation={"enum": ["previous_period", "previous_year", "explicit"]}, inferred={"type": "boolean"})
METRIC = obj(name=NONEMPTY, integer={"type": "integer"}, storage_unit=NONEMPTY, display_unit=NONEMPTY)
CHANNEL_EVIDENCE = obj(current=array(METRIC, 1), baseline=array(METRIC, 1), difference=array(METRIC, 1),
                       contribution_pp={"type": "object", "additionalProperties": nullable(TEXT)})
SALES = obj(grain={"enum": ["day", "month", "fiscal_week", "fiscal_quarter"]}, period=NONEMPTY, skus=array(NONEMPTY, 1),
            channel={"enum": ["all", "store", "delivery"]}, current=array(METRIC, 1),
            comparison_period=nullable(TEXT), baseline=array(METRIC), store=nullable(TEXT), region=nullable(TEXT),
            by_channel=nullable(obj(store=CHANNEL_EVIDENCE, delivery=CHANNEL_EVIDENCE)), comparison=nullable(COMPARISON))
HASH = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
ASSET_KIND = {"enum": ["metric", "source", "table", "analysis", "alias", "support"]}
ASSET_SUMMARY = obj(asset_id=NONEMPTY, kind=ASSET_KIND, name=NONEMPTY, aliases=array(NONEMPTY))
ASSET_REF = obj(asset_id=NONEMPTY, source=NONEMPTY, revision=HASH)
ASSET = obj(**ASSET_REF["properties"], kind=ASSET_KIND, name=NONEMPTY, aliases=array(NONEMPTY),
            details={"type": "object", "minProperties": 1})
ASSET_RESULT = obj(status={"const": "asset_loaded"}, asset=ASSET)
SOURCE = obj(id=NONEMPTY, executor=NONEMPTY, grain=NONEMPTY,
             required=obj(**{key: array(NONEMPTY) for key in ("periods", "measures", "filters", "groups", "comparisons")}),
             assets={**array(ASSET_REF, 2), "uniqueItems": True})
RANK = {"type": "integer", "minimum": 1}
RULE_ID = {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"}
KNOWLEDGE_KIND = {"enum": ["help", "policy"]}
KNOWLEDGE_TARGET = obj(kind=KNOWLEDGE_KIND, as_of=DATE)
KNOWLEDGE_GAP = {**obj(kind=KNOWLEDGE_KIND, as_of=DATE, reason={"enum": ["backend_unavailable", "search_limit"]}),
                 "if": {"properties": {"reason": {"const": "search_limit"}}},
                 "then": {"properties": {"kind": {"const": "help"}}}}
WAYBILL_NUMBER = {"type": "string", "pattern": "^WB-[0-9]{4}$"}
RULE_CATALOG = array({"type": "object", "properties": {"id": RULE_ID, "goal": NONEMPTY}, "required": ["id", "goal"]}, 1)
LOOKUP_RULE_DOCUMENT = obj(id={"enum": ["sales", "waybill", "support_info"]}, version=NONEMPTY, goal=NONEMPTY,
                           requirements=array(NONEMPTY, 1))
BUSINESS_RULE = obj(status={"const": "rule_loaded"}, source=NONEMPTY, rule=LOOKUP_RULE_DOCUMENT)
CASE_CHECK = obj(waybill_number=WAYBILL_NUMBER,
                 waybill_evidence=EVIDENCE_ID, policy_evidence_ids={**array(EVIDENCE_ID, 1), "uniqueItems": True, "maxItems": 8},
                 outcome={"enum": ["ready", "missing", "blocked", "not_applicable"]},
                 conditions={**array(obj(check=RULE_ID, policy_evidence_id=EVIDENCE_ID, quote=NONEMPTY), 1), "uniqueItems": True},
                 assessments={**array(obj(check=RULE_ID, decision={"enum": ["met", "missing", "blocked", "not_applicable"]},
                                          reason=NONEMPTY), 1), "uniqueItems": True})
CASE_FACTS = obj(stage=NONEMPTY, incident=nullable(NONEMPTY), incident_on=nullable(DATE), delivered_on=nullable(DATE),
                 recipient_confirmed=nullable({"type": "boolean"}), declared_value=nullable({"type": "boolean"}),
                 value_cents=nullable({"type": "integer", "minimum": 1}),
                 proofs_present=obj(**{key: {"type": "boolean"} for key in (
                     "value_proof", "damage_proof", "opening_video", "delivery_proof", "loss_proof", "sender_approval",
                 )}))
CHUNK_INDEX = {"type": "integer", "minimum": 0}
SECTION_FIELDS = dict(document_id=NONEMPTY, document_version=NONEMPTY, parent_id=NONEMPTY,
                      title_path=array(NONEMPTY, 1), source_uri=NONEMPTY, effective_at=DATE, expires_at=nullable(DATE),
                      tenant_id=NONEMPTY, acl=NONEMPTY, language=NONEMPTY, mime_type=NONEMPTY, topic=NONEMPTY,
                      content_type={"enum": ["help", "api", "example", "incident"]}, document_hash=HASH)
CHUNK_FIELDS = dict(chunk_id=NONEMPTY, chunk_index=CHUNK_INDEX, checksum=HASH)
SECTION_PAGE = obj(**SECTION_FIELDS, start_index=CHUNK_INDEX, end_index=CHUNK_INDEX, total_chunks=RANK,
                   chunks={**array(obj(**CHUNK_FIELDS, text=NONEMPTY), 1), "maxItems": 3})
RETRIEVAL_FIELDS = dict(**SECTION_FIELDS, **CHUNK_FIELDS, recall_rank=RANK, lexical_rank=nullable(RANK), bm25=nullable({"type": "number"}),
                        vector_rank=nullable(RANK), vector_distance=nullable({"type": "number"}), fusion_score={"type": "number"},
                        rerank_score={"type": "number", "minimum": 0, "maximum": 1})
RETRIEVAL = obj(collection={"const": "help"}, as_of=DATE, topic=nullable(NONEMPTY),
                candidates=array(obj(**RETRIEVAL_FIELDS)), matches=array(obj(**RETRIEVAL_FIELDS, rank=RANK, text=NONEMPTY)),
                section_pages={**array(SECTION_PAGE), "maxItems": 1},
                config=obj(recall_k=RANK, top_k=RANK, min_score={"type": "number"},
                           chunk=obj(chunk_size=RANK, overlap=CHUNK_INDEX),
                           lexical_weight={"type": "number"}, rrf_k=RANK,
                           embedding_model=NONEMPTY, reranker_model=NONEMPTY))
REPORT = obj(status=STATUS, facts=array(TEXT), notes=array(TEXT), source=TEXT,
             sales=nullable(SALES), source_selection=nullable(SOURCE), retrieval=nullable(RETRIEVAL), cursor_from=EVIDENCE_ID,
             domain={"const": "support"}, waybill_number=WAYBILL_NUMBER, waybill_revision=HASH, case_facts=CASE_FACTS,
             case_check=CASE_CHECK, wiki_policy=WIKI_POLICY, wiki_index=WIKI_INDEX, wiki_from=EVIDENCE_ID,
             knowledge_gap=KNOWLEDGE_GAP, waybill_list_revision=HASH)
# These fields are only present on applicable evidence types.
for field in ("source_selection", "retrieval", "cursor_from", "domain", "waybill_number", "waybill_revision", "case_facts",
              "case_check", "wiki_policy", "wiki_index", "wiki_from", "knowledge_gap", "waybill_list_revision"):
    REPORT["required"].remove(field)
REPORT["allOf"] = [{
    "if": {"required": ["knowledge_gap"]},
    "then": {"properties": {"status": {"const": "insufficient_data"}, "domain": {"const": "support"},
                            "facts": {"maxItems": 0}, "sales": {"type": "null"}}, "required": ["domain"],
             "not": {"anyOf": [{"required": [field]} for field in ("retrieval", "wiki_index", "wiki_policy")]}}
}]
EVIDENCE = obj(status=STATUS, evidence_id=EVIDENCE_ID, report=REPORT)
KNOWLEDGE_GAP_EVIDENCE = {"allOf": [EVIDENCE, {
    "properties": {"status": {"const": "insufficient_data"}, "report": {"required": ["knowledge_gap"]}},
}]}
LIMITED_EVIDENCE = {"allOf": [EVIDENCE, {"properties": {"status": {"enum": ["needs_input", "insufficient_data", "unsupported"]}}}]}
SALES_RESULT = {"allOf": [EVIDENCE, {
    "if": {"properties": {"status": {"enum": ["complete", "partial"]}}},
    "then": {"properties": {"report": {"properties": {"sales": SALES}}}},
}]}
WINDOW = obj(status={"const": "ok"}, window_id={"type": "string", "pattern": "^window_[0-9a-f]{32}$"},
             kind={"enum": ["campaign", "fiscal_week", "fiscal_quarter"]}, current=SPAN, baseline=nullable(SPAN),
             baseline_note=nullable(TEXT), sources=array(NONEMPTY, 1), comparison=nullable(COMPARISON))
PRODUCTS = obj(status={"const": "ok"}, scope_id={"type": "string", "pattern": "^scope_[0-9a-f]{32}$"},
               skus={**array(NONEMPTY, 1), "uniqueItems": True}, source=NONEMPTY)
DRAFT = obj(reply=obj(status=STATUS, text=NONEMPTY), evidence={
    "type": "object", "minProperties": 1, "propertyNames": EVIDENCE_ID, "additionalProperties": REPORT,
})
REPORT_FEEDBACK = obj(status={"enum": ["report_reviewed", "report_not_published"]})
ERROR_FEEDBACK = obj(status={"enum": ["error", "not_executed"]}, reason=NONEMPTY)


def validator(schema: dict) -> Draft202012Validator:
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validated_json(contract: Draft202012Validator, result: object) -> str:
    # Validate the actual JSON shape: Python tuples in receipts become JSON arrays.
    try:
        content = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ToolResultError("工具回执无法序列化为 JSON。") from exc
    if issue := best_match(contract.iter_errors(json.loads(content))):
        path = ".".join(map(str, issue.absolute_path)) or "根对象"
        # Do not expose the invalid value or a raw traceback to the model or terminal.
        raise ToolResultError(f"工具回执未通过 JSON Schema 校验：{path}（{issue.validator}）。")
    return content
