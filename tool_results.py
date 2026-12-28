"""JSON Schema contracts for tool receipts at the local execution boundary."""
import json

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import best_match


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
SALES = obj(grain={"enum": ["day", "month", "fiscal_week"]}, period=NONEMPTY, skus=array(NONEMPTY, 1),
            channel={"enum": ["all", "store", "delivery"]}, current=array(METRIC, 1),
            comparison_period=nullable(TEXT), baseline=array(METRIC), store=nullable(TEXT), region=nullable(TEXT),
            by_channel=nullable(obj(store=CHANNEL_EVIDENCE, delivery=CHANNEL_EVIDENCE)), comparison=nullable(COMPARISON))
SOURCE = obj(id=NONEMPTY, executor=NONEMPTY, grain=NONEMPTY,
             required=obj(**{key: array(NONEMPTY) for key in ("periods", "measures", "filters", "groups", "comparisons")}))
REPORT = obj(status=STATUS, facts=array(TEXT), notes=array(TEXT), source=TEXT,
             sales=nullable(SALES), source_selection=nullable(SOURCE))
# Earlier checkpoints can contain query receipts from before source selection was recorded.
REPORT["required"].remove("source_selection")
EVIDENCE = obj(status=STATUS, evidence_id=EVIDENCE_ID, report=REPORT)
LIMITED_EVIDENCE = {"allOf": [EVIDENCE, {"properties": {"status": {"enum": ["needs_input", "insufficient_data", "unsupported"]}}}]}
SALES_RESULT = {"allOf": [EVIDENCE, {
    "if": {"properties": {"status": {"enum": ["complete", "partial"]}}},
    "then": {"properties": {"report": {"properties": {"sales": SALES}}}},
}]}
WINDOW = obj(status={"const": "ok"}, window_id={"type": "string", "pattern": "^window_[0-9a-f]{32}$"},
             kind={"enum": ["campaign", "fiscal_week"]}, current=SPAN, baseline=nullable(SPAN),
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
