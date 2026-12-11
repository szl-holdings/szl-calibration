"""Deterministic split-conformal decision gates for the SZL estate."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class Decision(Enum):
    """Narrow, fail-closed gate outcomes."""
    ACCEPT = "ACCEPT"
    REFINE = "REFINE"
    REVISIT = "REVISIT"
    UNCERTIFIED = "UNCERTIFIED"


class CalibrationError(Exception):
    """Raised when calibration is insufficient or infeasible."""
    def __init__(self, reason: str, required_n: int, available_n: int):
        """Store the reason and calibration sample counts."""
        super().__init__(reason)
        self.reason = reason
        self.required_n = required_n
        self.available_n = available_n


@dataclass
class GateConfig:
    """Configuration for one deterministic decision gate."""
    alpha: float = 0.05
    delta: float = 0.01
    min_calibration_n: int = 50
    step_name: str = ""
    decision_thresholds: Dict[str, float] = field(default_factory=lambda: {"accept": 0.0, "refine": 0.0})
    timestamp_utc: str = "1970-01-01T00:00:00Z"


@dataclass
class CalibrationResult:
    """Frozen result of exact split-conformal calibration."""
    calibration_n: int
    threshold_accept: float
    threshold_refine: float
    alpha_certified: float
    hoeffding_bound: float
    kth_index: int


@dataclass
class DecisionReceipt:
    """Hash-linked receipt for one narrow certification decision."""
    receipt_id: str
    timestamp_utc: str
    step_name: str
    decision: Decision
    conformal_score: Optional[float]
    calibration_n: int
    alpha_certified: float
    hoeffding_bound: float
    artifact_hash: str
    previous_receipt_hash: str
    narrow_claim: str
    config_hash: str
    claim_scope: str = "Particle set certified for homogeneous refinement"
    rollback_target: Optional[str] = None

    def _canonical_payload(self) -> Dict[str, Any]:
        """Return canonical receipt fields excluding the receipt hash itself."""
        return {
            "receipt_id": self.receipt_id,
            "timestamp_utc": self.timestamp_utc,
            "step_name": self.step_name,
            "decision": self.decision.value,
            "conformal_score": self.conformal_score,
            "calibration_n": self.calibration_n,
            "alpha_certified": self.alpha_certified,
            "hoeffding_bound": self.hoeffding_bound,
            "artifact_hash": self.artifact_hash,
            "previous_receipt_hash": self.previous_receipt_hash,
            "narrow_claim": self.narrow_claim,
            "config_hash": self.config_hash,
            "claim_scope": self.claim_scope,
            "rollback_target": self.rollback_target,
        }

    def compute_hash(self) -> str:
        """Compute sha256 over deterministic canonical JSON."""
        payload = json.dumps(self._canonical_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_scitt_json(self) -> str:
        """Serialize a SCITT-style narrow-claim statement as deterministic JSON."""
        claim = (
            "I certify that step {step} output {artifact} meets narrow quality claim {claim} "
            "with error probability <= {alpha} (Hoeffding bound {bound}) based on calibration n={n}"
        ).format(
            step=self.step_name,
            artifact=self.artifact_hash,
            claim=self.narrow_claim,
            alpha=self.alpha_certified,
            bound=self.hoeffding_bound,
            n=self.calibration_n,
        )
        payload = {
            "@context": "https://scitt.example/context/v1",
            "type": "SCITTClaim",
            "claim": claim,
            "subject": {"step_name": self.step_name, "artifact_hash": self.artifact_hash},
            "receipt": self._canonical_payload(),
            "receipt_hash": self.compute_hash(),
            "exclusions": "Does NOT certify: map resolution, model correctness, absence of heterogeneity, or downstream pipeline success",
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


class CryoDecisionGate:
    """Fail-closed decision gate using exact split-conformal thresholds."""
    def __init__(self, config: GateConfig, quality_fn: Callable[[str, Dict[str, Any]], float], calibration_fn: Callable[[], List[Tuple[Dict[str, Any], bool]]], hasher_fn: Callable[[str], str]):
        """Validate configuration and attempt fail-closed calibration once."""
        self.config = config
        self.quality_fn = quality_fn
        self.calibration_fn = calibration_fn
        self.hasher_fn = hasher_fn
        self._calibration_result: Optional[CalibrationResult] = None
        self._calibration_error: Optional[CalibrationError] = None
        self._counter = 0
        self._calibrate_once()

    @staticmethod
    def _config_hash(config: GateConfig) -> str:
        """Hash the configuration using canonical JSON."""
        payload = {
            "alpha": config.alpha,
            "delta": config.delta,
            "min_calibration_n": config.min_calibration_n,
            "step_name": config.step_name,
            "decision_thresholds": config.decision_thresholds,
            "timestamp_utc": config.timestamp_utc,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

    def _calibrate_once(self) -> None:
        """Perform constructor-time calibration without raising to evaluation."""
        try:
            self._calibration_result = self._perform_calibration()
        except CalibrationError as exc:
            self._calibration_result = None
            self._calibration_error = exc

    def _perform_calibration(self) -> CalibrationResult:
        """Compute exact conformal quantiles and finite-sample feasibility."""
        if not (0.0 < self.config.alpha < 1.0):
            raise CalibrationError("alpha must be in (0, 1)", self.config.min_calibration_n, 0)
        if not (0.0 < self.config.delta < 1.0):
            raise CalibrationError("delta must be in (0, 1)", self.config.min_calibration_n, 0)
        data = self.calibration_fn()
        n = len(data)
        if n < self.config.min_calibration_n:
            raise CalibrationError("insufficient calibration samples", self.config.min_calibration_n, n)
        k = math.ceil((n + 1) * (1.0 - self.config.alpha))
        if k < 1 or k > n:
            raise CalibrationError("requested alpha infeasible for exact conformal quantile", n + 1, n)
        hoeffding = math.sqrt(math.log(2.0 / self.config.delta) / (2.0 * n))
        empirical_upper = min(1.0, self.config.alpha + hoeffding)
        if empirical_upper >= 1.0 or self.config.alpha + hoeffding >= 0.5:
            raise CalibrationError("Hoeffding bound cannot certify better-than-random coverage at requested alpha/delta", n + 1, n)
        scores = []
        for signal, _ground_truth in data:
            score = float(self.quality_fn(self.config.step_name, signal))
            if not math.isfinite(score):
                raise CalibrationError("non-finite calibration score", self.config.min_calibration_n, n)
            scores.append(score)
        scores.sort()
        accept = scores[k - 1]
        refine = float(self.config.decision_thresholds.get("refine", accept))
        if refine < accept:
            refine = accept
        return CalibrationResult(n, accept, refine, self.config.alpha, hoeffding, k)

    def calibrate(self) -> CalibrationResult:
        """Return calibration or raise the stored calibration failure."""
        if self._calibration_error is not None:
            raise self._calibration_error
        if self._calibration_result is None:
            raise CalibrationError("calibration unavailable", self.config.min_calibration_n, 0)
        return self._calibration_result

    def _next_receipt_id(self) -> str:
        """Issue deterministic sequential receipt identifiers."""
        self._counter += 1
        return "r-%06d" % self._counter

    def _artifact_payload(self, step_output: Dict[str, Any]) -> str:
        """Canonicalize step output before hashing."""
        try:
            return json.dumps(step_output, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            return json.dumps({"unserializable_step_output": True}, sort_keys=True, separators=(",", ":"))

    def _receipt(self, decision: Decision, score: float, artifact_hash: str, previous_receipt: Optional[DecisionReceipt], claim: str, rollback_target: Optional[str] = None) -> DecisionReceipt:
        """Construct one hash-linked receipt with narrow scope."""
        calibration_n = self._calibration_result.calibration_n if self._calibration_result else 0
        alpha = self._calibration_result.alpha_certified if self._calibration_result else 1.0
        bound = self._calibration_result.hoeffding_bound if self._calibration_result else 1.0
        previous_hash = previous_receipt.compute_hash() if previous_receipt is not None else ""
        return DecisionReceipt(
            self._next_receipt_id(),
            self.config.timestamp_utc,
            self.config.step_name,
            decision,
            score if math.isfinite(score) else None,
            calibration_n,
            alpha,
            bound,
            artifact_hash,
            previous_hash,
            claim,
            self._config_hash(self.config),
            "Particle set certified for homogeneous refinement",
            rollback_target,
        )

    def evaluate(self, step_output: Dict[str, Any], previous_receipt: Optional[DecisionReceipt]) -> Tuple[Decision, DecisionReceipt]:
        """Evaluate without raising; invalid calibration always yields UNCERTIFIED."""
        try:
            artifact_hash = self.hasher_fn(self._artifact_payload(step_output))
        except Exception:
            artifact_hash = ""
        if self._calibration_result is None:
            claim = "uncertified: calibration invalid; no quality certification issued"
            receipt = self._receipt(Decision.UNCERTIFIED, float("inf"), artifact_hash, previous_receipt, claim, previous_receipt.receipt_id if previous_receipt else None)
            return Decision.UNCERTIFIED, receipt
        try:
            score = float(self.quality_fn(self.config.step_name, step_output))
            if not math.isfinite(score):
                raise ValueError("non-finite score")
        except Exception:
            receipt = self._receipt(Decision.UNCERTIFIED, float("inf"), artifact_hash, previous_receipt, "uncertified: quality signal unavailable", previous_receipt.receipt_id if previous_receipt else None)
            return Decision.UNCERTIFIED, receipt
        result = self._calibration_result
        fsc_delta = step_output.get("fsc_delta")
        if isinstance(fsc_delta, (int, float)) and math.isfinite(float(fsc_delta)) and float(fsc_delta) < -result.threshold_refine:
            decision = Decision.REVISIT
            claim = "Resolution degradation exceeds certified bound"
            rollback = previous_receipt.receipt_id if previous_receipt is not None else "previous_irrevocable_decision_point"
            receipt = self._receipt(decision, score, artifact_hash, previous_receipt, claim, rollback)
            return decision, receipt
        if score <= result.threshold_accept:
            decision = Decision.ACCEPT
            claim = "%s certified for homogeneous refinement at alpha=%s, n=%d" % (self.config.step_name, self.config.alpha, result.calibration_n)
            receipt = self._receipt(decision, score, artifact_hash, previous_receipt, claim)
        elif score <= result.threshold_refine:
            decision = Decision.REFINE
            claim = "%s requires refinement before any further narrow certification" % self.config.step_name
            receipt = self._receipt(decision, score, artifact_hash, previous_receipt, claim)
        else:
            decision = Decision.REVISIT
            claim = "Resolution degradation exceeds certified bound"
            rollback = previous_receipt.receipt_id if previous_receipt is not None else "previous_irrevocable_decision_point"
            receipt = self._receipt(decision, score, artifact_hash, previous_receipt, claim, rollback)
        return decision, receipt

    def verify_chain(self, receipts: List[DecisionReceipt]) -> bool:
        """Verify hash linkage, receipt scope, and configuration consistency."""
        previous_hash = ""
        seen_ids = set()
        config_hash = self._config_hash(self.config)
        for receipt in receipts:
            if receipt.receipt_id in seen_ids:
                return False
            seen_ids.add(receipt.receipt_id)
            if receipt.previous_receipt_hash != previous_hash:
                return False
            if receipt.config_hash != config_hash:
                return False
            if receipt.claim_scope != "Particle set certified for homogeneous refinement":
                return False
            forbidden = ("atomic model quality", "model correctness", "map resolution", "downstream pipeline success")
            lowered = receipt.narrow_claim.lower()
            if any(term in lowered for term in forbidden):
                return False
            if receipt.decision == Decision.UNCERTIFIED and "uncertified" not in lowered:
                return False
            if receipt.decision == Decision.REVISIT and receipt.rollback_target is None:
                return False
            previous_hash = receipt.compute_hash()
        return True
