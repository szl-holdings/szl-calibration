"""Distribution-free risk bounds for selective answering (RCPS / Conformal Risk Control absorb).

OUROBOROS LAP115 leader absorb, web-verified sources:
- Angelopoulos et al., "Conformal Risk Control" (arXiv 2208.02814) and
  "Distribution-Free, Risk-Controlling Prediction Sets" (JACM 2023);
  reference code github.com/aangelopoulos/rcps and aangelopoulos/conformal-risk.
- Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks"
  (NeurIPS 2017); reference code github.com/geifmany/selective_deep_learning.

SOFTWARE. Exact math on caller-supplied confidences and loss indicators.
No model weights are loaded here. No hardware, energy, or accuracy claims.
Deterministic, pure standard library. Fail-closed: invalid input raises,
and a certification is never assumed or rounded up to a pass.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction


def _validate_pairs(confidences: list[float], losses: list[int]) -> None:
    if len(confidences) != len(losses):
        raise ValueError("confidences and losses must have equal length")
    if not confidences:
        raise ValueError("empty input is REVIEW, not a score")
    for c in confidences:
        if type(c) not in (int, float) or not math.isfinite(c) or not 0.0 <= c <= 1.0:
            raise ValueError("confidence must be a finite numeric value in [0,1]")
    for x in losses:
        if type(x) is not int or x not in (0, 1):
            raise ValueError("loss must be the integer 0 or 1")


def _validate_level(value: float, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(name + " must be a finite numeric value in (0,1)")


def risk_at_coverage(
    confidences: list[float], losses: list[int], coverage: float
) -> float:
    """Empirical risk over the most-confident ceil(coverage * n) items.

    Selective-prediction read (Geifman & El-Yaniv): a gate trades coverage
    against risk; this returns one point on that risk-coverage curve.
    Ties break by original index so the result is deterministic.
    """
    _validate_pairs(confidences, losses)
    if type(coverage) not in (int, float) or not math.isfinite(coverage):
        raise ValueError("coverage must be a finite numeric value")
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    n = len(confidences)
    k = max(1, math.ceil(coverage * n))
    order = sorted(range(n), key=lambda i: (-confidences[i], i))
    selected = order[:k]
    return sum(losses[i] for i in selected) / k


def hoeffding_upper_bound(mean_loss: float, n: int, delta: float) -> float:
    """Hoeffding RCPS bound: true risk <= mean + sqrt(log(1/delta) / (2n)).

    Valid for losses bounded in [0,1]; holds with probability 1 - delta.
    Analytic but looser than the exact binomial inversion.
    """
    _validate_level(delta, "delta")
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    if type(mean_loss) not in (int, float) or not math.isfinite(mean_loss) or not 0.0 <= mean_loss <= 1.0:
        raise ValueError("mean_loss must be a finite numeric value in [0,1]")
    return mean_loss + math.sqrt(math.log(1.0 / delta) / (2.0 * n))


def _log_binom_pmf(n: int, i: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if i == 0 else float("-inf")
    if p >= 1.0:
        return 0.0 if i == n else float("-inf")
    return (
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * math.log(p)
        + (n - i) * math.log1p(-p)
    )


def _binom_cdf(n: int, k: int, p: float) -> float:
    """P[Bin(n, p) <= k], computed in log space for stability."""
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    total = 0.0
    for i in range(0, k + 1):
        lp = _log_binom_pmf(n, i, p)
        if lp != float("-inf"):
            total += math.exp(lp)
    return min(total, 1.0)


def binomial_upper_bound(n: int, losses_observed: int, delta: float) -> float:
    """Exact binomial (Bentkus-tight) upper bound on true risk.

    Solves P[Bin(n, p) <= losses_observed] = delta for p by bisection and
    returns the largest p for which the observation is still plausible at
    probability delta. That CDF is decreasing in p, so the invariant is
    cdf(lo) >= delta and cdf(hi) < delta; returning hi means the reported
    bound never understates risk. Tighter than Hoeffding for 0/1 losses;
    equals 1.0 when every observed item was a loss (no certification).
    """
    _validate_level(delta, "delta")
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    if type(losses_observed) is not int or not 0 <= losses_observed <= n:
        raise ValueError("losses_observed must be an integer in [0, n]")
    if losses_observed == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _binom_cdf(n, losses_observed, mid) >= delta:
            lo = mid
        else:
            hi = mid
    return hi


def conformal_risk_control_bound(n: int) -> float:
    """Legacy conservative slack retained for compatibility.

    For unit loss the exact CRC rule uses (sum of losses + 1)/(n + 1).
    Use AbstentionPlan for calibration. This larger additive heuristic
    alone does not implement the split or the threshold selection rule.
    """
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    return (n + 1) / float(n * n)


@dataclass(frozen=True)
class RiskCertificate:
    n: int
    losses_observed: int
    empirical_risk: float
    alpha: float
    delta: float
    hoeffding_bound: float
    binomial_bound: float
    certified: bool

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "losses_observed": self.losses_observed,
            "empirical_risk": self.empirical_risk,
            "alpha": self.alpha,
            "delta": self.delta,
            "hoeffding_bound": self.hoeffding_bound,
            "binomial_bound": self.binomial_bound,
            "certified": self.certified,
        }


def rcps_certify(
    losses: list[int], alpha: float, delta: float
) -> RiskCertificate:
    """Certify (or refuse) risk level alpha at confidence 1 - delta.

    RCPS absorb: uses the tightest valid bound (exact binomial inversion).
    Fail-closed: certified is True only when the bound is <= alpha with
    no rounding, and every invalid input raises instead of scoring.
    """
    _validate_pairs([1.0] * len(losses) if losses else [], losses)
    _validate_level(alpha, "alpha")
    _validate_level(delta, "delta")
    n = len(losses)
    k = sum(losses)
    mean = k / n
    hoeff = hoeffding_upper_bound(mean, n, delta)
    binom = binomial_upper_bound(n, k, delta)
    return RiskCertificate(
        n=n,
        losses_observed=k,
        empirical_risk=mean,
        alpha=alpha,
        delta=delta,
        hoeffding_bound=hoeff,
        binomial_bound=binom,
        certified=binom <= alpha,
    )


@dataclass(frozen=True)
class Trial:
    sample_id: str
    confidence: float
    loss: int  # 1 if the proposed answer is wrong, even if later withheld


def _sample_ids(trials: list[Trial]) -> set[str]:
    ids = set()
    for trial in trials:
        if not isinstance(trial, Trial) or not isinstance(trial.sample_id, str):
            raise ValueError("each trial needs a string sample_id")
        key = trial.sample_id.strip()
        if not key or key in ids:
            raise ValueError("sample IDs must be nonempty and unique per split")
        ids.add(key)
    _validate_pairs([t.confidence for t in trials], [t.loss for t in trials])
    return ids


def _measure(trials: list[Trial], cutoff: float) -> dict:
    answered = [t for t in trials if t.confidence > cutoff]
    errors = sum(t.loss for t in answered)
    return {
        "n": len(trials),
        "answered": len(answered),
        "errors": errors,
        "coverage": len(answered) / len(trials),
        "marginal_risk": errors / len(trials),
        "selective_risk": errors / len(answered) if answered else None,
    }


@dataclass(frozen=True)
class AbstentionPlan:
    """Fix both levels before drawing the calibration and evaluation splits.

    Under exchangeability CRC controls expected *answered-and-wrong* loss
    across all requests. A passing coverage screen is descriptive. Neither
    selective error nor risk conditional on passing is controlled here.
    """

    alpha: float
    coverage_floor: float

    def __post_init__(self) -> None:
        _validate_level(self.alpha, "alpha")
        floor = self.coverage_floor
        if type(floor) not in (float, int) or not 0 < floor <= 1:
            raise ValueError("coverage_floor must be in (0, 1]")

    def study(self, calibration: list[Trial], holdout: list[Trial]) -> dict:
        """Select on calibration only. A failed floor never triggers refitting."""
        if _sample_ids(calibration) & _sample_ids(holdout):
            raise ValueError("calibration and holdout IDs must be disjoint")
        n = len(calibration)
        report = {
            "plan": asdict(self),
            "calibration_n": n,
            "holdout_n": len(holdout),
            "threshold_exclusive": None,
            "corrected_calibration_risk": None,
            "calibration": None,
            "holdout": None,
            "execution_authorized": False,
        }
        # Largest integer k such that (k+1)/(n+1) <= alpha. Compare
        # declared decimal levels exactly, including equality at the cutoff.
        budget = math.floor(Fraction(str(self.alpha)) * (n + 1)) - 1
        if budget < 0:
            return {**report, "status": "NULL_INSUFFICIENT_CALIBRATION"}

        # The loss is right-continuous and nonincreasing in the threshold.
        # Exclude the (k+1)st highest-scoring error and every tied score.
        errors = sorted((t.confidence for t in calibration if t.loss), reverse=True)
        cutoff = errors[budget] if len(errors) > budget else -1.0
        for split, trials in (("calibration", calibration), ("holdout", holdout)):
            measured = _measure(trials, cutoff)
            report[split] = measured
            if split == "calibration":
                report["corrected_calibration_risk"] = (measured["errors"] + 1) / (n + 1)
            if not measured["answered"]:
                return {**report, "status": "NULL_ABSTAIN_ALL"}
            coverage = Fraction(measured["answered"], len(trials))
            if coverage < Fraction(str(self.coverage_floor)):
                return {**report, "status": "NULL_BELOW_COVERAGE"}
        return {**report, "status": "MEASURED_OFFLINE", "threshold_exclusive": cutoff}
