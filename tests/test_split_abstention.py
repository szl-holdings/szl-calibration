"""Invariants for the offline split. Every example in this file is synthetic."""
import math
import random

import pytest

from szl_calibration.conformal import AbstentionPlan, Trial


PLAN = AbstentionPlan(alpha=0.10, coverage_floor=0.20)


def rows(prefix, pairs):
    return [Trial(f"{prefix}-{i}", score, loss) for i, (score, loss) in enumerate(pairs)]


def test_exact_boundary_and_unbroken_ties():
    # n = 19 allows one error. Both errors tied at the cutoff are excluded.
    cal = rows("c", [(0.8, 1), (0.7, 1), (0.7, 1)] + [(0.9, 0)] * 16)
    result = PLAN.study(cal, rows("t", [(0.7, 1), (0.8, 0), (0.9, 1)]))
    assert result["threshold_exclusive"] == 0.7
    assert result["corrected_calibration_risk"] == 0.1
    assert result["holdout"]["answered"] == 2
    assert result["holdout"]["marginal_risk"] == 1 / 3
    assert result["holdout"]["selective_risk"] == 0.5
    assert result["status"] == "MEASURED_OFFLINE"
    # No refit, even when the holdout contains a mistake.
    assert PLAN.study(cal, rows("t", [(1, 0)]))["threshold_exclusive"] == 0.7


def test_small_calibration_is_null_even_with_perfect_predictions():
    result = PLAN.study(rows("c", [(1, 0)] * 8), rows("t", [(1, 0)]))
    assert result["status"] == "NULL_INSUFFICIENT_CALIBRATION"
    assert result["threshold_exclusive"] is None
    assert result["holdout"] is None


def test_abstain_all_is_null_on_either_split():
    collapsed = PLAN.study(rows("c", [(1, 1)] * 19), rows("t", [(1, 0)]))
    assert collapsed["status"] == "NULL_ABSTAIN_ALL"
    assert collapsed["calibration"]["selective_risk"] is None
    assert collapsed["holdout"] is None
    assert collapsed["threshold_exclusive"] is None
    cal = rows("c", [(0.5, 1)] + [(0.9, 0)] * 8)
    result = PLAN.study(cal, rows("t", [(0.5, 1)] * 4))
    assert result["status"] == "NULL_ABSTAIN_ALL"
    assert result["holdout"]["selective_risk"] is None
    assert result["threshold_exclusive"] is None


def test_floor_never_relaxes_the_cutoff_and_is_inclusive():
    cal = rows("c", [(0.5, 1)] + [(0.9, 0)] * 8)
    assert PLAN.study(cal, rows("t", [(0.5, 1)] * 4 + [(1, 0)]))["status"] == "MEASURED_OFFLINE"
    low = PLAN.study(cal, rows("t", [(0.5, 1)] * 5 + [(1, 0)]))
    assert low["status"] == "NULL_BELOW_COVERAGE"
    assert low["threshold_exclusive"] is None
    assert low["holdout"]["answered"] == 1
    poor = PLAN.study(rows("c", [(0.5, 1)] * 8 + [(1, 0)]), rows("t", [(1, 0)]))
    assert poor["status"] == "NULL_BELOW_COVERAGE"
    assert poor["holdout"] is None


def test_all_scores_accepted_including_zero_when_budget_allows():
    result = PLAN.study(rows("c", [(0, 0)] * 9), rows("t", [(0, 0)]))
    assert result["holdout"]["coverage"] == 1
    assert result["threshold_exclusive"] == -1


@pytest.mark.parametrize("value", [False, 0, -1, 1.1, float("nan"), "0.1"])
def test_reject_coercion(value):
    with pytest.raises(ValueError):
        AbstentionPlan(alpha=value, coverage_floor=0.5)
    with pytest.raises(ValueError):
        AbstentionPlan(alpha=0.1, coverage_floor=value)


def test_missing_or_overlapping_samples_and_invalid_labels():
    valid = rows("c", [(1, 0)] * 19)
    for bad in ([], valid[:2], [Trial("id", 1, True)], [Trial("id", 2, 0)],
                [Trial("same", 0.2, 0)] * 2):
        with pytest.raises(ValueError):
            PLAN.study(valid, bad)


def test_marginal_risk_over_1000_independent_splits():
    # Each seed gives one independent, bounded holdout mean. Use the seed
    # count (not 1000 * holdout size) in the one-sided Hoeffding slack.
    risks, selective = [], []
    for seed in range(1000):
        rng = random.Random(seed)

        def draw(prefix):
            pairs = []
            for _ in range(199):
                confidence = rng.random()
                pairs.append((confidence, int(rng.random() > confidence)))
            return rows(prefix, pairs)

        result = PLAN.study(draw("cal"), draw("holdout"))
        # Fail rather than silently discarding a null or crediting it as success.
        assert result["status"] == "MEASURED_OFFLINE"
        assert result["corrected_calibration_risk"] <= PLAN.alpha
        holdout = result["holdout"]
        assert holdout["coverage"] >= PLAN.coverage_floor
        risks.append(holdout["marginal_risk"])
        selective.append(holdout["selective_risk"])
    slack = math.sqrt(math.log(100) / (2 * len(risks)))
    assert 0.07 < sum(risks) / len(risks) <= PLAN.alpha + slack
    # Answered-only error can be higher. CRC does not promise otherwise.
    assert sum(selective) / len(selective) > PLAN.alpha
