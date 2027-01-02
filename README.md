# szl-calibration

<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

[![PyPI](https://img.shields.io/pypi/v/szl-calibration)](https://pypi.org/project/szl-calibration/) [![Python](https://img.shields.io/pypi/pyversions/szl-calibration)](https://pypi.org/project/szl-calibration/) [![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/szl-holdings/szl-calibration/badge)](https://scorecard.dev/viewer/?uri=github.com/szl-holdings/szl-calibration)

**Calibration Intelligence Plane** — the bridge between the SZL formula corpus, governed
runtime, and observability. Exact calibration math on caller-supplied probabilities,
every scored batch receipted, Prometheus-native surface, fail-closed weight gates in CI.

Doctrine v11. Lambda = Conjecture 1 (advisory). Apache-2.0.

## Scope and data boundary

The service performs exact calibration math on caller-supplied probabilities and loads no model weights. Clinical status and any patient-data, PHI, or synthetic-only restrictions are UNKNOWN.

## Honesty labels

- **SOFTWARE.** Metrics are exact math on probabilities the caller supplies. No model
  weights are loaded by this service. No hardware, energy, or accuracy claims are made.
- Receipts are **UNSIGNED_HONEST**: a SHA-256 hash chain that proves integrity and order
  of the log, never the correctness of a score. Verification is offline and dependency-free.
- The safetensors gate is **fail-closed**: structural failures are BLOCK and cannot be
  waived; an unavailable NaN scan degrades to REVIEW, never to ALLOW.

## API

| Route | Purpose |
|---|---|
| `GET /healthz` | liveness + receipt-chain validity |
| `GET /metrics` | Prometheus exposition (requests, latency, ECE histogram) |
| `POST /v1/score` | ECE/MCE/Brier/log-loss/AUROC + receipt for a batch |
| `POST /v1/calibration/score` | backwards-compatible alias for the same scorer |
| `GET /v1/calibration/receipts` | full hash-chained receipt log (JSONL) |
| `GET /v1/receipts/verify` | chain validity; HTTP 503 if integrity fails |
| `POST /v1/decisions/assess` | source-bound offline decision study, per-group risk and abstention; no execution authorization |
| `POST /v1/decisions/local` | type one predicate, choice, or score from a caller-supplied recording table; no model call and no execution authorization |
| `POST /v1/evidence/plan` | rank missing evidence acquisitions under a budget using explicitly MODELED joint scenarios; proposal only |

Invalid batches return HTTP 422 and do not append a receipt. The score boundary
rejects coerced numeric strings, JSON booleans as probabilities/labels/bin counts,
and fractional bin counts; integer probabilities 0/1 remain valid. Pure metric
callers share the explicit 1–1000 integer bin bound. These are input-admission
controls, not statistical calibration guarantees.

Receipts are stored
in memory for the current service process; restarting the process starts a new
chain. This service does not claim persistent or shared multi-worker history.

Receipt payloads are detached from both caller inputs and returned receipt objects.
Non-finite JSON values are rejected. A broken chain makes `/healthz` and both
scoring routes return HTTP 503; no new receipt is appended. Append verifies the
existing chain while holding its lock, so verification cost grows with history.
The hash chain detects changes relative to retained receipts; it is unsigned and
does not prevent a privileged writer from replacing or truncating the entire log.

## Run

## What this is NOT

- It is not a proof of score correctness: receipts are unsigned SHA-256 hash chains for log integrity and order only.
- It is not persistent or shared multi-worker receipt storage: receipts remain in memory for the current service process, and a restart starts a new chain.
- It is not protection against a privileged writer replacing or truncating the entire receipt log.
- It is not a statistical calibration guarantee: the stated input checks are admission controls only.
- It is not an execution authorization mechanism: decision routes provide no execution authorization, and evidence plans are proposals only.
- It makes no hardware, energy, or accuracy claims.

```bash
pip install -e '.[serve]'
uvicorn szl_calibration.service:app --host 127.0.0.1 --port 8080
```

## Typed decisions and optional Jev integration

[Decision studies](docs/DECISION_STUDIES.md) reuse the existing calibration metrics
for labeled multiclass predictions, bind the exact cohort and frozen policy in an
unsigned receipt, and measure selective error for every declared cohort. Missing
evidence and small samples remain `REVIEW`; failed prerequisites remain `BLOCK`.
The highest result is `ELIGIBLE_FOR_SHADOW`, never deployment or action authority.

The optional [Jev adapter](docs/JEV_ADAPTER.md) uses the documented TypeSafe API with
an explicit model version, strict response validation and a bounded request. It
does not change the service into a provider proxy. The included synthetic example
can be assessed offline without a key:

```bash
python -m szl_calibration.decision_cli examples/decision-study.json
```

The [evidence acquisition planner](docs/EVIDENCE_PLANNER.md) chooses one affordable
next observation using expected final-verdict entropy reduction per cost. Joint
scenarios retain caller-declared correlations; unavailable observations preserve
uncertainty. Existing failed evidence blocks proposals, and prerequisites must be
present before an acquisition is eligible. All probabilities remain **MODELED**;
the calculation never collects evidence, spends the budget, or authorizes action.

```bash
python -m szl_calibration.evidence_cli examples/evidence-plan.json
```

This command completes without a provider key. Exit zero means the planning
calculation completed; inspect the proposal and actual current assessment before
deciding what separately governed observation to collect.

## Offline split-conformal abstention

Fix the model, scoring rule, loss, alpha and minimum coverage **before**
collecting exchangeable calibration and held-out examples. Each trial carries
the binary error of the proposed answer, including answers the threshold
will ultimately withhold. IDs must be unique and disjoint. The caller is
responsible for the split's independence from training and policy tuning.

```python
from szl_calibration.conformal import AbstentionPlan, Trial

plan = AbstentionPlan(alpha=0.10, coverage_floor=0.20)
cal = [Trial(f"c{i}", 0.8, 0) for i in range(8)] + [Trial("c8", 0.4, 1)]
held = [Trial("h1", 0.8, 0), Trial("h2", 0.4, 1)]
print(plan.study(cal, held))  # synthetic, cutoff 0.4, held-out coverage 1/2
```

Answer when confidence is strictly above the cutoff. Pick the smallest
cutoff with (answered errors + 1)/(calibration size + 1) ≤ alpha, dropping
ties together. A cutoff of −1 admits every score. This implements the unit
loss rule in [Conformal Risk Control](https://arxiv.org/abs/2208.02814)
for the abstention loss in [Abbasi-Yadkori et al.](https://arxiv.org/abs/2405.01563).
The expected probability of answering incorrectly across **all requests**
is controlled marginally over calibration and a fresh example. The error
fraction among answered requests can exceed alpha. There is no per-split,
per-group or conditional-on-passing guarantee.

The minimum observed coverage screens both splits without relaxing the
cutoff. Insufficient calibration, zero answers and low coverage are separate
null outcomes. A null returns no usable threshold. Zero answers have undefined
selective risk. Keep all nulls in reports and never retry on the holdout.
This offline study gives no execution permission. The score API is unchanged.

Run `python -m pytest -q tests/test_split_abstention.py` to exercise the
boundary cases and the fixed 1,000-seed synthetic study.

## CI weight gate

```bash
python tests/make_fixtures.py
python -m szl_calibration.gate_cli tests/fixtures/tiny.safetensors --expect ALLOW
```

Exit codes: ALLOW 0 / BLOCK 1 / REVIEW 2 / expectation mismatch 3. Structure (header
framing, dtype/shape/offset consistency) is validated stdlib-only; NaN/Inf scanning uses
numpy when present and honestly degrades to REVIEW otherwise.

The input byte limit is enforced during reading (at most `max_bytes + 1` bytes,
including the overflow-detection byte). Invalid limits, duplicate header keys,
non-JSON numeric constants, malformed dtypes and non-string metadata return
BLOCK. The supported dtype set is unchanged. This is a local structural and
numeric check; it does not establish model safety or provenance. Files within
the configured limit are still held in memory, so set that limit to fit the host.

## Alerts

`deploy/grafana-alerts.yaml` ships p95-latency, ECE-drift, chain-broken (critical,
fail-closed), and memory alerts as a PrometheusRule-compatible manifest.

Estate on Hugging Face: models, datasets and Spaces are published under the [SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS) org.

## License

Apache-2.0 — see [LICENSE](LICENSE).
