"""FA4/TK portability receipts over recorded szl-calibration decision-study runs.

Chain kind ``szl-calibration/portability-chain/v1`` over recorded
``decisions.assess_decisions`` runs. Each record strictly loads one caller
supplied study file, RUNS the repo engine in-package with no verdict or
expected-output parameter, and records the engine's honest output: a tagged
``RETURN`` or a tagged ``VALUE_ERROR`` refusal. Parity is COMPUTED by
``replay``, never asserted and never stored in a receipt: replay re-runs the
engine from the recorded input and compares canonical bytes, so identical
honest failing verdicts and refusals count as PASS parity while every
canonical-byte difference is REPLAY:PARITY_FAIL. ``verify_receipts`` is
probe-free and fails closed on every malformed class.

Disclosed honesty limits, carried in every record:
- ``UNSIGNED_HONEST``: record hashes are sha256 integrity fingerprints, not
  signatures; they never establish identity, authenticity, or trust.
- Wall-clock fields (``timestamp_utc``, probe ``observed_at_utc``) are
  VOLATILE and excluded from record hashes; they are disclosed, not hidden.
- Strict loading and every malformed input class fail closed; an engine
  ``ValueError`` is an honest recorded outcome, not a chain failure.
- ``production_admission`` stays NOT_EVALUATED; the engine ceiling
  ELIGIBLE_FOR_SHADOW is not deployment or execution authority; the Lambda
  Conjecture stays untouched (advisory).
- NO RECEIPT AUTHORIZES TRUST, ADMISSION, OR PROMOTION.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import re
from datetime import datetime, timezone
from pathlib import Path

from .receipts import GENESIS, UNSIGNED, canonical_json
from .decisions import assess_decisions

CHAIN_KIND = "szl-calibration/portability-chain/v1"
RUN_SCHEMA = "szl-calibration/portability-run/v1"
PROBE_SCHEMA = "szl-calibration/portability-probe/v1"
ENGINE = "szl_calibration.decisions.assess_decisions"
OP_NAME = "assess_decisions"
NOT_EVALUATED = "NOT_EVALUATED"
VOLATILE_FIELDS = ("timestamp_utc",)
PROBE_VOLATILE_FIELDS = ("observed_at_utc",)
MAX_INPUT_BYTES = 8 * 1024 * 1024

_RECORD_FIELDS = ("schema", "chain_kind", "genesis", "index", "timestamp_utc", "engine",
                   "op", "input", "input_hash", "output", "prev_hash", "signature",
                   "self_hash", "production_admission", "disclosures")

DISCLOSURES = (
    "UNSIGNED_HONEST: record hashes are sha256 integrity fingerprints, not signatures.",
    "Parity is computed by replay from the recorded input, never asserted or stored in a receipt.",
    "VOLATILE wall-clock fields (timestamp_utc, probe observed_at_utc) are excluded from record hashes.",
    "Honest engine refusals (ValueError) are recorded outcomes, not chain failures.",
    "production_admission NOT_EVALUATED; ELIGIBLE_FOR_SHADOW is the engine ceiling, not deployment authority.",
    "NO RECEIPT AUTHORIZES TRUST, ADMISSION, OR PROMOTION.",
)

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class PortabilityError(ValueError):
    """Fail-closed error carrying its stable code, e.g. RUN:PATH_TRAVERSAL."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def genesis_prev_hash() -> str:
    """The first record links to the digest of the estate GENESIS, like ReceiptChain."""
    return _sha256(GENESIS)


def _canonical(value) -> str:
    try:
        return canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise PortabilityError("RUN:CANONICALIZATION_FAIL") from exc


def _canonical_with(code: str, value) -> str:
    try:
        return canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise PortabilityError(code) from exc


def _assert_finite(value, code: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise PortabilityError(code)
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite(item, code)
    elif isinstance(value, list):
        for item in value:
            _assert_finite(item, code)


def _reject_constant(_):
    raise PortabilityError("RUN:STRICT_LOAD_NON_FINITE")


def _strict_load(raw: bytes) -> dict:
    """Parse one decision study with every ambiguous class rejected."""
    if len(raw) > MAX_INPUT_BYTES:
        raise PortabilityError("RUN:INPUT_TOO_LARGE")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PortabilityError("RUN:STRICT_LOAD_INVALID_UTF8") from exc

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise PortabilityError("RUN:STRICT_LOAD_DUPLICATE_KEY")
            result[key] = value
        return result

    try:
        parsed = json.loads(text, object_pairs_hook=unique, parse_constant=_reject_constant)
    except PortabilityError:
        raise
    except RecursionError as exc:
        raise PortabilityError("RUN:STRICT_LOAD_NESTING_LIMIT") from exc
    except ValueError as exc:
        raise PortabilityError("RUN:STRICT_LOAD_INVALID_JSON") from exc
    if not isinstance(parsed, dict):
        raise PortabilityError("RUN:STRICT_LOAD_ROOT_NOT_OBJECT")
    _assert_finite(parsed, "RUN:STRICT_LOAD_NON_FINITE")
    return parsed


def _validate_relpath(path) -> str:
    """Validate one nonempty relative POSIX path under the caller's input root."""
    if not isinstance(path, str):
        raise PortabilityError("RUN:PATH_MALFORMED")
    if path == "":
        raise PortabilityError("RUN:PATH_EMPTY")
    if "\x00" in path:
        raise PortabilityError("RUN:PATH_MALFORMED")
    if "\\" in path:
        raise PortabilityError("RUN:PATH_BACKSLASH")
    if posixpath.isabs(path) or path.startswith("/"):
        raise PortabilityError("RUN:PATH_ABSOLUTE")
    if _DRIVE_RE.match(path):
        raise PortabilityError("RUN:PATH_DRIVE_PREFIX")
    parts = path.split("/")
    for part in parts:
        if part == "":
            raise PortabilityError("RUN:PATH_MALFORMED")
        if part == "..":
            raise PortabilityError("RUN:PATH_TRAVERSAL")
        if part == ".":
            raise PortabilityError("RUN:PATH_MALFORMED")
    return path


def _resolve_under_root(root, path: str) -> Path:
    root_resolved = Path(root).resolve()
    target = (root_resolved / path).resolve()
    if root_resolved == target or target.is_relative_to(root_resolved) is False:
        raise PortabilityError("RUN:PATH_ESCAPE")
    return target


def _run_engine(request: dict, code: str) -> dict:
    """Run the engine once and project its honest outcome into tagged bytes."""
    try:
        value = assess_decisions(request)
    except ValueError as exc:
        return {"outcome": "VALUE_ERROR", "type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:  # unexpected types are fail-closed, never recorded outcomes
        raise PortabilityError(code) from exc
    return {"outcome": "RETURN", "value": value}


def _projection(record: dict) -> dict:
    return {key: value for key, value in record.items()
            if key != "self_hash" and key not in VOLATILE_FIELDS}


def _recompute_self_hash(record: dict, code: str) -> str:
    return _sha256(_canonical_with(code + ":CANONICALIZATION_FAIL", _projection(record)))


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_record_shape(record, code: str) -> None:
    if not isinstance(record, dict) or set(record) != set(_RECORD_FIELDS):
        raise PortabilityError(code + ":RECORD_MALFORMED")


def _validate_record_types(record, code: str) -> None:
    """Fail closed on structurally impossible field types (e.g. None timestamps)."""
    def bad():
        raise PortabilityError(code + ":RECORD_MALFORMED")
    if not isinstance(record["schema"], str) or not isinstance(record["chain_kind"], str):
        bad()
    if not isinstance(record["genesis"], str) or not isinstance(record["engine"], str):
        bad()
    if not isinstance(record["op"], str) or not isinstance(record["signature"], str):
        bad()
    if not isinstance(record["production_admission"], str):
        bad()
    if type(record["index"]) is not int or record["index"] < 0:
        bad()
    if not isinstance(record["timestamp_utc"], str) or not record["timestamp_utc"].endswith("+00:00"):
        bad()
    if not isinstance(record["input"], dict):
        bad()
    output = record["output"]
    if not isinstance(output, dict) or output.get("outcome") not in ("RETURN", "VALUE_ERROR"):
        bad()
    if output["outcome"] == "RETURN" and not isinstance(output.get("value"), dict):
        bad()
    if output["outcome"] == "VALUE_ERROR" and (
            not isinstance(output.get("type"), str) or not isinstance(output.get("message"), str)):
        bad()
    for field in ("prev_hash", "input_hash", "self_hash"):
        if not isinstance(record[field], str) or not _HEX64_RE.match(record[field]):
            bad()
    if not isinstance(record["disclosures"], list) or not all(
            isinstance(line, str) and line for line in record["disclosures"]):
        bad()


def _validate_record(record, code: str) -> None:
    _validate_record_shape(record, code)
    _validate_record_types(record, code)


def make_record(root, op, prev=None) -> dict:
    """Strictly load one study and append one record of the engine's honest run.

    ``prev`` is None for the genesis-linked first record, or the previous
    record dict; the chain is the caller-visible sequence of self-hashes.
    """
    if not isinstance(op, dict) or set(op) != {"name", "attrs"}:
        raise PortabilityError("RUN:OP_MALFORMED")
    if op["name"] != OP_NAME:
        raise PortabilityError("RUN:OP_UNKNOWN")
    attrs = op["attrs"]
    if attrs is None:
        raise PortabilityError("RUN:ATTRS_MISSING")
    if not isinstance(attrs, dict):
        raise PortabilityError("RUN:ATTRS_MALFORMED")
    if set(attrs) != {"path"}:
        raise PortabilityError("RUN:ATTRS_UNKNOWN")
    path = _validate_relpath(attrs["path"])

    if prev is None:
        index, prev_hash = 0, genesis_prev_hash()
    else:
        # Disclosed extension beyond the design taxonomy: a malformed prev record
        # fails closed with RUN:RECORD_MALFORMED rather than being trusted.
        _validate_record(prev, "RUN")
        index = prev["index"] + 1
        prev_hash = prev["self_hash"]

    target = _resolve_under_root(root, path)
    if not target.exists() or not target.is_file():
        raise PortabilityError("RUN:PATH_NOT_FILE")
    try:
        # Bound the read up front: refuse before pulling an oversized file in.
        if target.stat().st_size > MAX_INPUT_BYTES:
            raise PortabilityError("RUN:INPUT_TOO_LARGE")
        raw = target.read_bytes()
    except PortabilityError:
        raise
    except OSError as exc:
        raise PortabilityError("RUN:INPUT_READ_FAIL") from exc
    if len(raw) > MAX_INPUT_BYTES:
        raise PortabilityError("RUN:INPUT_TOO_LARGE")

    request = _strict_load(raw)
    output = _run_engine(request, "RUN:ENGINE_EXCEPTION")
    record = {
        "schema": RUN_SCHEMA,
        "chain_kind": CHAIN_KIND,
        "genesis": GENESIS,
        "index": index,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "engine": ENGINE,
        "op": OP_NAME,
        "input": request,
        "input_hash": _sha256(_canonical(request)),
        "output": output,
        "prev_hash": prev_hash,
        "signature": UNSIGNED,
        "self_hash": "",
        "production_admission": NOT_EVALUATED,
        "disclosures": list(DISCLOSURES),
    }
    record["self_hash"] = _sha256(_canonical(_projection(record)))
    return record


def replay(record: dict) -> dict:
    """Re-run the engine from the recorded input and COMPUTE parity.

    No verdict, expected-output, or parity parameter is accepted; the parity
    verdict is computed from canonical bytes and never written into a receipt.
    """
    _validate_record(record, "REPLAY")
    if record["schema"] != RUN_SCHEMA:
        raise PortabilityError("REPLAY:SCHEMA_MISMATCH")
    if record["chain_kind"] != CHAIN_KIND:
        raise PortabilityError("REPLAY:CHAIN_KIND_MISMATCH")
    if record["genesis"] != GENESIS:
        raise PortabilityError("REPLAY:GENESIS_MISMATCH")
    if record["engine"] != ENGINE:
        raise PortabilityError("REPLAY:ENGINE_MISMATCH")
    if record["op"] != OP_NAME:
        raise PortabilityError("REPLAY:OP_UNKNOWN")
    if record["signature"] != UNSIGNED:
        raise PortabilityError("REPLAY:SIGNATURE_MISMATCH")
    if record["production_admission"] != NOT_EVALUATED:
        raise PortabilityError("REPLAY:PRODUCTION_ADMISSION_MISMATCH")

    recorded_input_hash = _sha256(_canonical_with("REPLAY:CANONICALIZATION_FAIL", record["input"]))
    if recorded_input_hash != record["input_hash"]:
        raise PortabilityError("REPLAY:INPUT_HASH_MISMATCH")
    if _recompute_self_hash(record, "REPLAY") != record["self_hash"]:
        raise PortabilityError("REPLAY:SELF_HASH_MISMATCH")

    computed = _run_engine(record["input"], "REPLAY:ENGINE_EXCEPTION")
    recorded_bytes = _canonical_with("REPLAY:CANONICALIZATION_FAIL", record["output"])
    computed_bytes = _canonical_with("REPLAY:CANONICALIZATION_FAIL", computed)
    if computed_bytes != recorded_bytes:
        raise PortabilityError("REPLAY:PARITY_FAIL")
    return {
        "parity": "PASS",
        "recorded_output_hash": _sha256(recorded_bytes),
        "computed_output_hash": _sha256(computed_bytes),
    }


def verify_receipts(records) -> dict:
    """Probe-free integrity verification of an ordered record sequence.

    Never calls the engine, the filesystem, a probe, or a clock; parity is
    deliberately not computed here (replay owns computed parity).
    """
    if not isinstance(records, list):
        raise PortabilityError("VERIFY:RECORDS_MALFORMED")
    previous_hash = None
    for position, record in enumerate(records):
        _validate_record(record, "VERIFY")
        if record["schema"] != RUN_SCHEMA:
            raise PortabilityError("VERIFY:SCHEMA_MISMATCH")
        if record["chain_kind"] != CHAIN_KIND:
            raise PortabilityError("VERIFY:CHAIN_KIND_MISMATCH")
        if record["genesis"] != GENESIS:
            raise PortabilityError("VERIFY:GENESIS_MISMATCH")
        if record["engine"] != ENGINE:
            raise PortabilityError("VERIFY:ENGINE_MISMATCH")
        if record["op"] != OP_NAME:
            raise PortabilityError("VERIFY:OP_UNKNOWN")
        if record["index"] != position:
            raise PortabilityError("VERIFY:INDEX_MISMATCH")
        expected_prev = genesis_prev_hash() if position == 0 else previous_hash
        if record["prev_hash"] != expected_prev:
            raise PortabilityError("VERIFY:PREV_HASH_MISMATCH")
        if record["signature"] != UNSIGNED:
            raise PortabilityError("VERIFY:SIGNATURE_MISMATCH")
        if record["production_admission"] != NOT_EVALUATED:
            raise PortabilityError("VERIFY:PRODUCTION_ADMISSION_MISMATCH")
        if _sha256(_canonical_with("VERIFY:CANONICALIZATION_FAIL", record["input"])) != record["input_hash"]:
            raise PortabilityError("VERIFY:INPUT_HASH_MISMATCH")
        if _recompute_self_hash(record, "VERIFY") != record["self_hash"]:
            raise PortabilityError("VERIFY:SELF_HASH_MISMATCH")
        previous_hash = record["self_hash"]
    return {"decision": "PASS", "records": len(records)}


def probe_engines() -> dict:
    """MEASURE fixed engine controls and report them; observations never gate."""
    valid_control = {
        "model_id": "probe-model-1", "task_id": "probe-task",
        "question_revision": "0" * 64, "dataset_revision": "1" * 40,
        "label_kind": "OBSERVED", "held_out": True, "policy_frozen": True,
        "classes": ["no", "yes"],
        "policy": {"threshold": 0.5, "max_error": 0.5, "alpha": 0.05,
                   "min_accepted_per_group": 1, "required_groups": ["probe"],
                   "required_evidence": ["probe-evidence"]},
        "evidence": {"probe-evidence": "PASS"},
        "samples": [
            {"id": f"s{i}", "group": "probe",
             "probabilities": {"no": 0.1, "yes": 0.9}, "label": "yes"}
            for i in range(1, 7)
        ],
    }
    failing_control = dict(valid_control, model_id="probe-model-2")
    failing_control["policy"] = dict(valid_control["policy"])
    failing_control["evidence"] = {"probe-evidence": "FAIL"}
    malformed_control = dict(valid_control, model_id="probe-model-3")
    del malformed_control["samples"]

    controls = []
    for name, control in (("clean_return", valid_control),
                          ("evidence_fail_block", failing_control),
                          ("malformed_value_error", malformed_control)):
        outcome = _run_engine(control, "RUN:ENGINE_EXCEPTION")
        summary = {"name": name, "outcome": outcome["outcome"]}
        if outcome["outcome"] == "RETURN":
            value = outcome["value"]
            summary["verdict"] = value.get("verdict")
            summary["execution_authorized"] = value.get("execution_authorized")
        else:
            summary["type"] = outcome["type"]
            summary["message"] = outcome["message"]
        controls.append(summary)

    return {
        "schema": PROBE_SCHEMA,
        "engine": ENGINE,
        "controls": controls,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "probe_volatile_fields": list(PROBE_VOLATILE_FIELDS),
        "gates_on_probes": False,
        "production_admission": NOT_EVALUATED,
        "note": "Measurements are reported, never gated on; probes do not alter records.",
    }


def build_chain(root, ops) -> list:
    """Convenience builder: successive records linked by self-hash."""
    records = []
    previous = None
    for op in ops:
        previous = make_record(root, op, prev=previous)
        records.append(previous)
    return records


def write_json(path, value) -> None:
    """Strict helper for tests and tools: canonical JSON, fail-closed on NaN."""
    with open(os.fspath(path), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical_json(value))
        handle.write("\n")
