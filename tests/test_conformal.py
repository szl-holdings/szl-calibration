import math

import pytest

from szl_calibration.conformal import (
    binomial_upper_bound,
    conformal_risk_control_bound,
    hoeffding_upper_bound,
    rcps_certify,
    risk_at_coverage,
)


class TestRiskAtCoverage:
    def test_selects_most_confident_items(self):
        # 2/3 coverage keeps the two most confident items: one loss of two.
        assert risk_at_coverage([0.9, 0.8, 0.1], [0, 1, 1], 2 / 3) == 0.5

    def test_full_coverage_equals_overall_mean(self):
        assert risk_at_coverage([0.9, 0.8, 0.1], [0, 1, 1], 1.0) == pytest.approx(2 / 3)

    def test_ties_break_deterministically(self):
        a = risk_at_coverage([0.5, 0.5, 0.5], [0, 1, 0], 1 / 3)
        b = risk_at_coverage([0.5, 0.5, 0.5], [0, 1, 0], 1 / 3)
        assert a == b == 0.0

    def test_rejects_zero_coverage(self):
        with pytest.raises(ValueError):
            risk_at_coverage([0.5], [0], 0.0)

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError):
            risk_at_coverage([0.5, 0.5], [0], 1.0)

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            risk_at_coverage([], [], 1.0)


class TestBinomialUpperBound:
    def test_rule_of_three_zero_losses(self):
        # Closed form for zero observed losses: 1 - delta ** (1/n).
        assert binomial_upper_bound(100, 0, 0.05) == pytest.approx(1 - 0.05 ** (1 / 100))

    def test_one_loss_in_24_probes(self):
        # The estate fragility case: a 24-probe battery with one miss cannot
        # certify risk below ~0.183 at 95% confidence, whatever the point
        # estimate says. The bound must say so.
        b = binomial_upper_bound(24, 1, 0.05)
        assert 0.18 < b < 0.19
        assert b > 1 / 24

    def test_all_losses_means_no_certification(self):
        assert binomial_upper_bound(10, 10, 0.05) == 1.0

    def test_monotone_in_losses(self):
        bounds = [binomial_upper_bound(100, k, 0.05) for k in (0, 5, 10, 50)]
        assert all(bounds[i] < bounds[i + 1] for i in range(len(bounds) - 1))

    def test_tighter_than_hoeffding(self):
        n, k, delta = 100, 5, 0.05
        binom = binomial_upper_bound(n, k, delta)
        hoeff = hoeffding_upper_bound(k / n, n, delta)
        assert binom <= hoeff

    def test_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            binomial_upper_bound(0, 0, 0.05)
        with pytest.raises(ValueError):
            binomial_upper_bound(10, 11, 0.05)
        with pytest.raises(ValueError):
            binomial_upper_bound(10, 0, 1.0)


class TestHoeffdingUpperBound:
    def test_zero_mean_known_value(self):
        assert hoeffding_upper_bound(0.0, 100, 0.05) == pytest.approx(
            math.sqrt(math.log(20) / 200)
        )

    def test_rejects_zero_n(self):
        with pytest.raises(ValueError):
            hoeffding_upper_bound(0.5, 0, 0.05)


class TestConformalRiskControlBound:
    def test_b_of_n(self):
        assert conformal_risk_control_bound(100) == pytest.approx(101 / 10000)

    def test_decreases_with_n(self):
        assert conformal_risk_control_bound(10) > conformal_risk_control_bound(100)

    def test_rejects_zero_n(self):
        with pytest.raises(ValueError):
            conformal_risk_control_bound(0)


class TestRcpsCertify:
    def test_clean_calibration_certifies(self):
        c = rcps_certify([0] * 100, 0.05, 0.05)
        assert c.certified is True
        assert c.empirical_risk == 0.0
        assert c.binomial_bound <= 0.05

    def test_fragile_battery_refuses(self):
        # 22 losses of 24 must never certify anything useful.
        c = rcps_certify([1] * 22 + [0] * 2, 0.05, 0.05)
        assert c.certified is False
        # 22/24 observed losses put the exact upper bound near 0.97,
        # not 1.0: only k == n removes all certification room.
        assert c.binomial_bound > 0.9

    def test_fields_and_dict_roundtrip(self):
        c = rcps_certify([0, 0, 1, 0], 0.5, 0.1)
        d = c.as_dict()
        assert d["n"] == 4
        assert d["losses_observed"] == 1
        assert d["empirical_risk"] == 0.25
        assert d["alpha"] == 0.5
        assert d["delta"] == 0.1
        assert d["certified"] == c.certified

    def test_certified_never_exceeds_alpha_boundary(self):
        # Borderline: bound exactly at alpha is a pass only if truly <= alpha.
        c = rcps_certify([0] * 23 + [1], 0.125, 0.05)
        assert c.certified is (c.binomial_bound <= 0.125)

    def test_rejects_empty_and_bad_levels(self):
        with pytest.raises(ValueError):
            rcps_certify([], 0.05, 0.05)
        with pytest.raises(ValueError):
            rcps_certify([0], 1.0, 0.05)
        with pytest.raises(ValueError):
            rcps_certify([0], 0.05, 0.0)
