"""FA4/TK portability tests: recorded decision-study runs, computed parity.

Dual-mode: pytest functions plus a standalone runner printing
PORTABILITY_DONE passed=N failed=M total=T (no pytest import required).

Honesty contract under test: parity is COMPUTED by replay from the recorded
input, never asserted or stored; honest engine refusals are recorded
outcomes; wall-clock VOLATILE fields are excluded from record hashes;
NO RECEIPT AUTHORIZES TRUST, ADMISSION, OR PROMOTION.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

from szl_calibration.receipts import GENESIS, canonical_json
from szl_calibration.decisions import assess_decisions
from szl_calibration.portability import (
    CHAIN_KIND,
    DISCLOSURES,
    NOT_EVALUATED,
    OP_NAME,
    PROBE_SCHEMA,
    PROBE_VOLATILE_FIELDS,
    RUN_SCHEMA,
    VOLATILE_FIELDS,
    PortabilityError,
    build_chain,
    genesis_prev_hash,
    make_record,
    probe_engines,
    replay,
    verify_receipts,
    write_json,
)

SKIP_SYMLINK = "SKIP: symlink privilege unavailable on this platform"
SKIP_READFAIL = "SKIP: platform permits reading despite mode 0 (read-failure not simulatable)"


def _raises_code(code, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except PortabilityError as exc:
        if exc.code != code:
            raise AssertionError(f"expected {code}, got {exc.code}")
        return
    except Exception as exc:  # noqa: BLE001 - wrong exception type is a failure
        raise AssertionError(f"expected PortabilityError {code}, got {type(exc).__name__}: {exc}")
    raise AssertionError(f"expected PortabilityError {code}, nothing raised")


def _study_request(model_id="m-1", evidence="PASS"):
    return {
        "model_id": model_id, "task_id": "t-1",
        "question_revision": "0" * 64, "dataset_revision": "1" * 40,
        "label_kind": "OBSERVED", "held_out": True, "policy_frozen": True,
        "classes": ["a", "b"],
        "policy": {"threshold": 0.5, "max_error": 0.5, "alpha": 0.05,
                   "min_accepted_per_group": 1, "required_groups": ["g"],
                   "required_evidence": ["e"]},
        "evidence": {"e": evidence},
        "samples": [
            {"id": "s1", "group": "g", "probabilities": {"a": 0.2, "b": 0.8}, "label": "b"},
            {"id": "s2", "group": "g", "probabilities": {"a": 0.9, "b": 0.1}, "label": "a"},
        ],
    }


def _make_root(request=None):
    """Materialize one study file in a fresh directory; return (root, path)."""
    request = _study_request() if request is None else request
    root = Path(tempfile.mkdtemp(prefix="szlcalib_port_"))
    target = root / "study.json"
    target.write_bytes(json.dumps(request).encode("utf-8"))
    return root, "study.json"


def _op(path="study.json"):
    return {"name": OP_NAME, "attrs": {"path": path}}


def _projection(record):
    return {k: v for k, v in record.items() if k not in ("self_hash", "timestamp_utc")}


def _rehash(record):
    record["self_hash"] = hashlib.sha256(canonical_json(_projection(record)).encode()).hexdigest()
    return record


def _rehash_full(record):
    record["input_hash"] = hashlib.sha256(canonical_json(record["input"]).encode()).hexdigest()
    return _rehash(record)


def _copy(record):
    return json.loads(json.dumps(record))


# ---- make_record: honest recording, genesis linkage, snapshots ----

def test_make_record_matches_direct_engine_and_links_genesis():
    root, rel = _make_root()
    record = make_record(root, _op(rel))
    expected = {"outcome": "RETURN", "value": assess_decisions(_study_request())}
    assert record["output"] == expected, "recorded output must be the direct engine run"
    assert record["index"] == 0
    assert record["prev_hash"] == genesis_prev_hash()
    assert record["input"] == _study_request()
    assert record["input_hash"] == hashlib.sha256(canonical_json(_study_request()).encode()).hexdigest()
    assert record["signature"] == "UNSIGNED_HONEST"
    assert record["production_admission"] == NOT_EVALUATED


def test_make_record_snapshots_mutable_input_and_output():
    root, rel = _make_root()
    request = _study_request()
    (root / rel).write_bytes(json.dumps(request).encode("utf-8"))
    request["model_id"] = "m-2"  # caller mutates after the bytes are on disk
    record = make_record(root, _op(rel))
    assert record["input"]["model_id"] == "m-1", "input must be the strict-loaded bytes"
    assert record["output"]["value"]["model_id"] == "m-1"
    (root / rel).write_bytes(json.dumps(_study_request(model_id="m-3")).encode("utf-8"))
    assert record["input"]["model_id"] == "m-1", "record must be a snapshot, not a live view"
    assert replay(record)["parity"] == "PASS"


def test_engine_value_error_is_honest_recorded_output():
    root, _ = _make_root(_study_request(model_id="m-latest"))
    record = make_record(root, _op())
    assert record["output"]["outcome"] == "VALUE_ERROR"
    assert record["output"]["type"] == "ValueError"
    assert record["output"]["message"]
    try:
        assess_decisions(_study_request(model_id="m-latest"))
    except ValueError as exc:
        assert record["output"]["message"] == str(exc), "message must be verbatim"
    else:
        raise AssertionError("engine must refuse a moving alias")


def test_record_is_unsigned_not_evaluated_and_discloses_authority_limits():
    root, _ = _make_root()
    record = make_record(root, _op())
    expected_fields = {"schema", "chain_kind", "genesis", "index", "timestamp_utc",
                       "engine", "op", "input", "input_hash", "output", "prev_hash",
                       "signature", "self_hash", "production_admission", "disclosures"}
    assert set(record) == expected_fields
    assert record["schema"] == RUN_SCHEMA
    assert record["chain_kind"] == CHAIN_KIND
    assert record["genesis"] == GENESIS
    assert record["engine"] == "szl_calibration.decisions.assess_decisions"
    assert record["op"] == OP_NAME
    assert record["signature"] == "UNSIGNED_HONEST"
    assert record["production_admission"] == NOT_EVALUATED
    assert record["disclosures"] == list(DISCLOSURES)
    assert any("NO RECEIPT AUTHORIZES TRUST, ADMISSION, OR PROMOTION" in line
               for line in record["disclosures"])
    assert record["timestamp_utc"].endswith("+00:00")


def test_genesis_prev_hash_is_sha256_of_genesis_constant():
    expected = hashlib.sha256(GENESIS.encode("utf-8")).hexdigest()
    assert genesis_prev_hash() == expected
    root, _ = _make_root()
    record = make_record(root, _op())
    assert record["prev_hash"] == expected
    assert record["prev_hash"] != GENESIS, "first record links the GENESIS digest, not the literal"


def test_build_chain_links_self_hashes_in_order():
    root, _ = _make_root()
    records = build_chain(root, [_op(), _op(), _op()])
    assert [r["index"] for r in records] == [0, 1, 2]
    assert records[1]["prev_hash"] == records[0]["self_hash"]
    assert records[2]["prev_hash"] == records[1]["self_hash"]
    assert verify_receipts(records) == {"decision": "PASS", "records": 3}


# ---- replay: no verdict parameter, computed parity ----

def test_replay_has_no_verdict_parameter_and_ignores_source_path():
    assert list(inspect.signature(replay).parameters) == ["record"], \
        "replay must accept no verdict, expected-output, or parity parameter"
    root, rel = _make_root()
    record = make_record(root, _op(rel))
    (root / rel).write_bytes(b"this is no longer json")
    assert replay(record)["parity"] == "PASS", "replay reruns the recorded input, not the file"


def test_replay_remains_valid_after_source_file_deletion():
    root, rel = _make_root()
    record = make_record(root, _op(rel))
    (root / rel).unlink()
    assert replay(record)["parity"] == "PASS"


def test_replay_matching_return_has_pass_parity():
    root, _ = _make_root()
    record = make_record(root, _op())
    result = replay(record)
    assert result["parity"] == "PASS"
    assert result["recorded_output_hash"] == result["computed_output_hash"]
    expected = hashlib.sha256(canonical_json(record["output"]).encode()).hexdigest()
    assert result["recorded_output_hash"] == expected
    assert "parity" not in record and "expected" not in record, "no verdict stored in receipts"


def test_replay_matching_failing_verdict_has_pass_parity():
    root, _ = _make_root(_study_request(evidence="FAIL"))
    record = make_record(root, _op())
    assert record["output"]["outcome"] == "RETURN"
    assert record["output"]["value"]["verdict"] == "BLOCK"
    assert replay(record)["parity"] == "PASS", "identical honest failing verdicts are PASS parity"


def test_replay_matching_value_error_has_pass_parity():
    root, _ = _make_root(_study_request(model_id="m-latest"))
    record = make_record(root, _op())
    assert record["output"]["outcome"] == "VALUE_ERROR"
    assert replay(record)["parity"] == "PASS", "identical honest refusals are PASS parity"


def test_replay_changed_return_or_refusal_is_parity_fail():
    root, _ = _make_root()
    changed = make_record(root, _op())
    changed["input"]["model_id"] = "m-2"
    _rehash_full(changed)
    _raises_code("REPLAY:PARITY_FAIL", replay, changed)
    refused = make_record(root, _op())
    refused["input"]["model_id"] = "m-latest"
    _rehash_full(refused)
    _raises_code("REPLAY:PARITY_FAIL", replay, refused)


def test_replay_detects_rehashed_output_tamper():
    root, _ = _make_root()
    record = make_record(root, _op())
    record["output"]["value"]["verdict"] = "ELIGIBLE_FOR_SHADOW"
    _rehash(record)
    _raises_code("REPLAY:PARITY_FAIL", replay, record)


def test_input_tamper_fails_before_engine_rerun():
    import szl_calibration.portability as portability

    def _bomb(_):
        raise AssertionError("replay must validate input_hash before rerunning the engine")

    root, _ = _make_root()
    record = make_record(root, _op())
    stale = _copy(record)
    stale["input"]["model_id"] = "m-2"
    original = portability.assess_decisions
    portability.assess_decisions = _bomb
    try:
        _raises_code("REPLAY:INPUT_HASH_MISMATCH", replay, stale)
    finally:
        portability.assess_decisions = original


def test_self_hash_tamper_fails_before_engine_rerun():
    import szl_calibration.portability as portability

    def _bomb(_):
        raise AssertionError("replay must validate self_hash before rerunning the engine")

    root, _ = _make_root()
    record = make_record(root, _op())
    stale = _copy(record)
    stale["self_hash"] = "00" * 32
    original = portability.assess_decisions
    portability.assess_decisions = _bomb
    try:
        _raises_code("REPLAY:SELF_HASH_MISMATCH", replay, stale)
    finally:
        portability.assess_decisions = original


def test_chain_kind_genesis_engine_and_schema_tamper_fail_closed():
    root, _ = _make_root()
    record = make_record(root, _op())
    for field, value, code in (("schema", "szl.other/v9", "REPLAY:SCHEMA_MISMATCH"),
                               ("chain_kind", "szl-gov/portability-chain/v1", "REPLAY:CHAIN_KIND_MISMATCH"),
                               ("genesis", "SZL-GOV-GENESIS", "REPLAY:GENESIS_MISMATCH"),
                               ("engine", "other.engine", "REPLAY:ENGINE_MISMATCH"),
                               ("op", "assess_metrics", "REPLAY:OP_UNKNOWN"),
                               ("signature", "SIGNED_HONEST", "REPLAY:SIGNATURE_MISMATCH"),
                               ("production_admission", "GRANTED", "REPLAY:PRODUCTION_ADMISSION_MISMATCH")):
        tampered = _copy(record)
        tampered[field] = value
        _raises_code(code, replay, tampered)
    dropped = _copy(record)
    del dropped["disclosures"]
    _raises_code("REPLAY:RECORD_MALFORMED", replay, dropped)


# ---- verify_receipts: probe-free and fail closed ----

def test_verify_receipts_is_probe_free_and_fail_closed():
    import szl_calibration.portability as portability

    def _bomb(_):
        raise AssertionError("verify_receipts must never call the engine")

    root, rel = _make_root()
    records = build_chain(root, [_op(), _op()])
    (root / rel).unlink()
    original = portability.assess_decisions
    portability.assess_decisions = _bomb
    try:
        assert verify_receipts(records) == {"decision": "PASS", "records": 2}
    finally:
        portability.assess_decisions = original
    _raises_code("VERIFY:RECORDS_MALFORMED", verify_receipts, records[0])
    stale = _copy(records[1])
    stale["self_hash"] = "00" * 32
    _raises_code("VERIFY:SELF_HASH_MISMATCH", verify_receipts, [records[0], stale])


def test_verify_receipts_rejects_unknown_fields_and_bad_admission():
    root, _ = _make_root()
    record = make_record(root, _op())
    extra = _copy(record)
    extra["verdict"] = "PASS"
    _raises_code("VERIFY:RECORD_MALFORMED", verify_receipts, [extra])
    dropped = _copy(record)
    del dropped["disclosures"]
    _raises_code("VERIFY:RECORD_MALFORMED", verify_receipts, [dropped])
    admitted = _copy(record)
    admitted["production_admission"] = "GRANTED"
    _rehash(admitted)
    _raises_code("VERIFY:PRODUCTION_ADMISSION_MISMATCH", verify_receipts, [admitted])


def test_structurally_impossible_field_types_fail_closed_everywhere():
    root, _ = _make_root()
    record = make_record(root, _op())
    for mutation in (
        lambda r: r.update(timestamp_utc=None),
        lambda r: r.update(index=True),
        lambda r: r.update(input=None),
        lambda r: r.update(output={"outcome": "MYSTERY"}),
        lambda r: r.update(disclosures="not-a-list"),
    ):
        tampered = _copy(record)
        mutation(tampered)
        _rehash(tampered)
        _raises_code("REPLAY:RECORD_MALFORMED", replay, tampered)
        _raises_code("VERIFY:RECORD_MALFORMED", verify_receipts, [tampered])
    bad_hash = _copy(record)
    bad_hash["self_hash"] = "not-hex"  # no rehash: the type check must fire first
    _raises_code("REPLAY:RECORD_MALFORMED", replay, bad_hash)
    _raises_code("VERIFY:RECORD_MALFORMED", verify_receipts, [bad_hash])
    bad_prev = _copy(record)
    bad_prev["timestamp_utc"] = None
    _rehash(bad_prev)
    _raises_code("RUN:RECORD_MALFORMED", make_record, root, _op(), bad_prev)


def test_index_prev_hash_and_signature_tamper_fail_closed():
    root, _ = _make_root()
    records = build_chain(root, [_op(), _op()])
    base = records[1]

    def mutate(field, value, code):
        tampered = _copy(base)
        tampered[field] = value
        _rehash(tampered)
        _raises_code(code, verify_receipts, [records[0], tampered])

    mutate("index", 5, "VERIFY:INDEX_MISMATCH")
    mutate("prev_hash", "00" * 32, "VERIFY:PREV_HASH_MISMATCH")
    mutate("signature", "SIGNED_HONEST", "VERIFY:SIGNATURE_MISMATCH")
    honest = _copy(records[0])
    honest["input"]["model_id"] = "m-2"
    _rehash_full(honest)
    _raises_code("VERIFY:PREV_HASH_MISMATCH", verify_receipts, [honest, _copy(records[1])])


# ---- ops, attrs, paths: every malformed class fails closed ----

def test_unknown_and_malformed_ops_fail_closed():
    root, _ = _make_root()
    _raises_code("RUN:OP_MALFORMED", make_record, root, {"name": OP_NAME})
    _raises_code("RUN:OP_MALFORMED", make_record, root, {"name": OP_NAME, "attrs": {}, "extra": 1})
    _raises_code("RUN:OP_MALFORMED", make_record, root, ["assess_decisions"])
    _raises_code("RUN:OP_UNKNOWN", make_record, root, {"name": "assess_metrics", "attrs": {"path": "study.json"}})


def test_attrs_missing_unknown_and_malformed_fail_closed():
    root, _ = _make_root()
    _raises_code("RUN:ATTRS_MISSING", make_record, root, {"name": OP_NAME, "attrs": None})
    _raises_code("RUN:ATTRS_MALFORMED", make_record, root, {"name": OP_NAME, "attrs": ["study.json"]})
    _raises_code("RUN:ATTRS_UNKNOWN", make_record, root,
                 {"name": OP_NAME, "attrs": {"path": "study.json", "expected": "PASS"}})


def test_path_empty_absolute_backslash_drive_prefix_and_traversal_fail_closed():
    root, _ = _make_root()
    (root / "sub").mkdir()
    _raises_code("RUN:PATH_EMPTY", make_record, root, _op(""))
    _raises_code("RUN:PATH_MALFORMED", make_record, root, _op("sub//study.json"))
    _raises_code("RUN:PATH_MALFORMED", make_record, root, _op("./study.json"))
    _raises_code("RUN:PATH_ABSOLUTE", make_record, root, _op("/etc/passwd"))
    _raises_code("RUN:PATH_BACKSLASH", make_record, root, _op("sub\\study.json"))
    _raises_code("RUN:PATH_DRIVE_PREFIX", make_record, root, _op("C:/tmp/study.json"))
    _raises_code("RUN:PATH_TRAVERSAL", make_record, root, _op("../outside.json"))
    _raises_code("RUN:PATH_TRAVERSAL", make_record, root, _op("sub/../../outside.json"))


def test_path_nul_symlink_escape_nonfile_and_read_failure_fail_closed():
    root, _ = _make_root()
    _raises_code("RUN:PATH_MALFORMED", make_record, root, _op("study\x00.json"))
    _raises_code("RUN:PATH_NOT_FILE", make_record, root, _op("missing.json"))
    (root / "dir.json").mkdir()
    _raises_code("RUN:PATH_NOT_FILE", make_record, root, _op("dir.json"))

    outside = Path(tempfile.mkdtemp(prefix="szlcalib_out_"))
    (outside / "secret.json").write_bytes(json.dumps(_study_request()).encode("utf-8"))
    try:
        os.symlink(outside / "secret.json", root / "link.json")
    except (OSError, NotImplementedError):
        return SKIP_SYMLINK
    _raises_code("RUN:PATH_ESCAPE", make_record, root, _op("link.json"))

    locked = Path(tempfile.mkdtemp(prefix="szlcalib_lock_"))
    target = locked / "study.json"
    target.write_bytes(json.dumps(_study_request()).encode("utf-8"))
    os.chmod(target, 0)
    try:
        _raises_code("RUN:INPUT_READ_FAIL", make_record, locked, _op("study.json"))
    except AssertionError:
        return SKIP_READFAIL
    finally:
        os.chmod(target, 0o644)


# ---- strict loading: every ambiguous class refused ----

def test_strict_load_rejects_duplicate_keys_at_any_depth():
    root = Path(tempfile.mkdtemp(prefix="szlcalib_dup_"))
    (root / "top.json").write_text('{"model_id": "a", "model_id": "b"}', encoding="utf-8")
    _raises_code("RUN:STRICT_LOAD_DUPLICATE_KEY", make_record, root, _op("top.json"))
    (root / "nested.json").write_text('{"policy": {"x": 1, "x": 2}}', encoding="utf-8")
    _raises_code("RUN:STRICT_LOAD_DUPLICATE_KEY", make_record, root, _op("nested.json"))


def test_strict_load_rejects_nan_infinity_and_float_overflow():
    root = Path(tempfile.mkdtemp(prefix="szlcalib_nan_"))
    for name, body in (("nan.json", '{"x": NaN}'), ("inf.json", '{"x": Infinity}'),
                       ("ninf.json", '{"x": -Infinity}'), ("overflow.json", '{"x": 1e999}')):
        (root / name).write_text(body, encoding="utf-8")
        _raises_code("RUN:STRICT_LOAD_NON_FINITE", make_record, root, _op(name))


def test_strict_load_rejects_bad_utf8_json_nesting_root_and_oversize():
    root = Path(tempfile.mkdtemp(prefix="szlcalib_load_"))
    (root / "bad.json").write_bytes(b'{"model_id": "\xff\xfe"}')
    _raises_code("RUN:STRICT_LOAD_INVALID_UTF8", make_record, root, _op("bad.json"))
    (root / "broken.json").write_text("{not json", encoding="utf-8")
    _raises_code("RUN:STRICT_LOAD_INVALID_JSON", make_record, root, _op("broken.json"))
    (root / "deep.json").write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    _raises_code("RUN:STRICT_LOAD_NESTING_LIMIT", make_record, root, _op("deep.json"))
    (root / "arr.json").write_text("[1, 2, 3]", encoding="utf-8")
    _raises_code("RUN:STRICT_LOAD_ROOT_NOT_OBJECT", make_record, root, _op("arr.json"))
    (root / "big.json").write_bytes(b"0" * (8 * 1024 * 1024 + 1))
    _raises_code("RUN:INPUT_TOO_LARGE", make_record, root, _op("big.json"))


# ---- volatile fields, probes, and the honesty ceiling ----

def test_volatile_fields_are_disclosed_and_excluded_from_hashes_and_parity():
    assert VOLATILE_FIELDS == ("timestamp_utc",)
    assert PROBE_VOLATILE_FIELDS == ("observed_at_utc",)
    root, _ = _make_root()
    record = make_record(root, _op())
    original = record["self_hash"]
    record["timestamp_utc"] = "1999-01-01T00:00:00.000+00:00"
    recomputed = hashlib.sha256(canonical_json(_projection(record)).encode()).hexdigest()
    assert recomputed == original, "timestamp_utc must not affect the record hash"
    assert replay(record)["parity"] == "PASS", "wall-clock drift must never fail parity"


def test_probe_engines_measures_controls_without_gating():
    root, _ = _make_root()
    record = make_record(root, _op())
    before = json.dumps(record, sort_keys=True)
    report = probe_engines()
    assert json.dumps(record, sort_keys=True) == before, "probes must never alter records"
    assert report["schema"] == PROBE_SCHEMA
    assert report["gates_on_probes"] is False
    assert report["production_admission"] == NOT_EVALUATED
    assert len(report["observed_at_utc"]) >= 20
    controls = {c["name"]: c for c in report["controls"]}
    assert set(controls) == {"clean_return", "evidence_fail_block", "malformed_value_error"}
    assert controls["clean_return"]["outcome"] == "RETURN"
    assert controls["clean_return"]["verdict"] == "ELIGIBLE_FOR_SHADOW"
    assert controls["clean_return"]["execution_authorized"] is False
    assert controls["evidence_fail_block"]["outcome"] == "RETURN"
    assert controls["evidence_fail_block"]["verdict"] == "BLOCK"
    assert controls["malformed_value_error"]["outcome"] == "VALUE_ERROR"
    assert controls["malformed_value_error"]["type"] == "ValueError"


def test_no_receipt_authorizes_trust_admission_or_promotion():
    for request in (_study_request(), _study_request(evidence="FAIL"),
                    _study_request(model_id="m-latest")):
        root, rel = _make_root(request)
        record = make_record(root, _op(rel))
        assert record["production_admission"] == NOT_EVALUATED
        assert record["signature"] == "UNSIGNED_HONEST"
        assert any("NO RECEIPT AUTHORIZES TRUST, ADMISSION, OR PROMOTION" in line
                   for line in record["disclosures"])
        if record["output"]["outcome"] == "RETURN":
            assert record["output"]["value"]["execution_authorized"] is False


def test_production_admission_and_lambda_conjecture_remain_untouched():
    import szl_calibration.portability as portability

    source = Path(portability.__file__).read_text(encoding="utf-8")
    assert "GRANTED" not in source, "no admission-granting value may exist in the module"
    assert "from .gates" not in source and "import gates" not in source, \
        "execution surfaces (gates/lambda) must stay untouched"
    assert "service" not in source
    assert 'NOT_EVALUATED' in source
    public = [name for name in dir(portability) if not name.startswith("_")]
    for forbidden in ("admit", "authorize", "promote", "grant"):
        assert not any(forbidden in name.lower() for name in public), \
            f"no public API may speak of {forbidden}"
    assert portability.NOT_EVALUATED == "NOT_EVALUATED"
    root, _ = _make_root()
    record = make_record(root, _op())
    assert record["production_admission"] == NOT_EVALUATED
    if record["output"]["outcome"] == "RETURN":
        assert record["output"]["value"]["verdict"] in ("REVIEW", "BLOCK", "ELIGIBLE_FOR_SHADOW")


def test_write_json_strict_and_roundtrip():
    root, _ = _make_root()
    record = make_record(root, _op())
    out = Path(tempfile.mkdtemp(prefix="szlcalib_json_")) / "receipt.json"
    write_json(out, record)
    text = out.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert json.loads(text) == record
    try:
        write_json(out, {"bad": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("write_json must refuse non-finite values")


# ---- standalone runner (no pytest required) ----

def _standalone_main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    passed = failed = skipped = 0
    for name, fn in tests:
        try:
            outcome = fn()
        except Exception as exc:  # noqa: BLE001 - report every failure honestly
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            if isinstance(outcome, str) and outcome.startswith("SKIP:"):
                skipped += 1
                print(f"SKIP {name}: {outcome[len('SKIP: '):]}")
            else:
                passed += 1
    print(f"PORTABILITY_DONE passed={passed} failed={failed} "
          f"total={passed + failed + skipped} skipped={skipped}")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if _standalone_main() else 1)
