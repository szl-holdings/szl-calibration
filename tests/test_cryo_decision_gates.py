"""Deterministic tests for cryo_decision_gates."""

import ast
import math
import pathlib
import unittest

from szl_calibration.cryo_decision_gates import CalibrationError, CryoDecisionGate, Decision, GateConfig


def quality(step_name, signal):
    """Extract the deterministic synthetic quality score."""
    if "score" in signal:
        return float(signal["score"])
    return float(signal.get("fsc_delta", 0.0))


def hasher(payload):
    """Return stable artifact hashes without external dependencies."""
    import hashlib
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def calibration(data):
    """Build a calibration callback from fixed pairs."""
    return lambda: list(data)


class GateTests(unittest.TestCase):
    """Exercise fail-closed behavior, receipts, and determinism."""
    def test_t01_fail_closed_no_calibration(self):
        """Empty calibration locks every evaluation to UNCERTIFIED."""
        gate = CryoDecisionGate(GateConfig(min_calibration_n=50), quality, calibration([]), hasher)
        decision, receipt = gate.evaluate({"score": 0.0}, None)
        self.assertEqual(decision, Decision.UNCERTIFIED)
        self.assertIn("uncertified", receipt.narrow_claim)
        self.assertRaises(CalibrationError, gate.calibrate)

    def test_t02_conformal_coverage_synthetic(self):
        """Synthetic coverage remains within alpha plus Hoeffding tolerance."""
        data = [({"score": (i % 100) / 100.0}, True) for i in range(1000)]
        config = GateConfig(alpha=0.05, delta=0.01, min_calibration_n=50, decision_thresholds={"refine": 2.0})
        gate = CryoDecisionGate(config, quality, calibration(data), hasher)
        result = gate.calibrate()
        accepted = 0
        trials = 10000
        for i in range(trials):
            score = ((i * 37) % 1000) / 1000.0
            decision, _ = gate.evaluate({"score": score}, None)
            if decision == Decision.ACCEPT:
                accepted += 1
        empirical_miscoverage = 1.0 - accepted / trials
        self.assertLessEqual(empirical_miscoverage, config.alpha + result.hoeffding_bound + 0.002)

    def test_t03_receipt_chain_integrity(self):
        """Tampering with an artifact hash breaks fail-closed chain verification."""
        data = [({"score": i / 100.0}, True) for i in range(60)]
        gate = CryoDecisionGate(GateConfig(min_calibration_n=50), quality, calibration(data), hasher)
        receipts = []
        previous = None
        for i in range(5):
            _, previous = gate.evaluate({"score": i / 100.0}, previous)
            receipts.append(previous)
        self.assertTrue(gate.verify_chain(receipts))
        receipts[2].artifact_hash = "tampered"
        self.assertFalse(gate.verify_chain(receipts))

    def test_t04_revisit_trigger_on_fsc_drop(self):
        """A score beyond the refinement threshold emits REVISIT and rollback."""
        data = [({"score": i / 1000.0}, True) for i in range(60)]
        gate = CryoDecisionGate(GateConfig(min_calibration_n=50, decision_thresholds={"refine": 0.1}), quality, calibration(data), hasher)
        _, first = gate.evaluate({"score": 0.0}, None)
        decision, receipt = gate.evaluate({"fsc_delta": -0.2}, first)
        self.assertEqual(decision, Decision.REVISIT)
        self.assertEqual(receipt.narrow_claim, "Resolution degradation exceeds certified bound")
        self.assertEqual(receipt.rollback_target, first.receipt_id)
        self.assertNotIn("map resolution", receipt.narrow_claim.lower())
        self.assertTrue(gate.verify_chain([first, receipt]))

    def test_t05_hoeffding_bound_math(self):
        """The calibration result carries the exact Hoeffding finite-sample bound."""
        data = [({"score": i / 100.0}, True) for i in range(60)]
        config = GateConfig(alpha=0.05, delta=0.01, min_calibration_n=50)
        gate = CryoDecisionGate(config, quality, calibration(data), hasher)
        result = gate.calibrate()
        expected = math.sqrt(math.log(2.0 / config.delta) / (2.0 * len(data)))
        self.assertAlmostEqual(result.hoeffding_bound, expected)
        self.assertEqual(result.calibration_n, 60)
        self.assertEqual(result.kth_index, math.ceil(61 * 0.95))
        self.assertEqual(result.kth_index, 58)
        self.assertAlmostEqual(result.threshold_accept, 0.57)
        self.assertAlmostEqual(result.threshold_refine, 0.57)
        self.assertLess(config.alpha + result.hoeffding_bound, 1.0)
        with self.assertRaises(CalibrationError) as caught:
            CryoDecisionGate(
                GateConfig(alpha=0.05, delta=0.000000000001, min_calibration_n=50),
                quality,
                calibration(data),
                hasher,
            ).calibrate()
        self.assertIn("Hoeffding", caught.exception.reason)

    def test_t06_fail_closed_nonfinite_signal(self):
        """Non-finite evaluation scores cannot produce any certified decision."""
        data = [({"score": i / 100.0}, True) for i in range(60)]
        gate = CryoDecisionGate(GateConfig(min_calibration_n=50), quality, calibration(data), hasher)
        for score in (float("inf"), float("-inf"), float("nan")):
            decision, receipt = gate.evaluate({"score": score}, None)
            self.assertEqual(decision, Decision.UNCERTIFIED)
            self.assertEqual(receipt.decision, Decision.UNCERTIFIED)
            self.assertIn("uncertified", receipt.narrow_claim)
            self.assertEqual(receipt.calibration_n, 60)
            self.assertEqual(receipt.rollback_target, None)
            self.assertTrue(gate.verify_chain([receipt]))

    def test_t07_verify_chain_rejects_tampering_and_wide_claims(self):
        """Chain verification rejects broken linkage, duplicates, and broad claims."""
        data = [({"score": i / 100.0}, True) for i in range(60)]
        config = GateConfig(min_calibration_n=50, step_name="particle_picking", decision_thresholds={"refine": 0.2})
        gate = CryoDecisionGate(config, quality, calibration(data), hasher)
        _, first = gate.evaluate({"score": 0.0}, None)
        _, second = gate.evaluate({"score": 0.99}, first)
        self.assertEqual(second.decision, Decision.REVISIT)
        self.assertTrue(gate.verify_chain([first, second]))
        self.assertTrue(gate.verify_chain([]))
        self.assertFalse(gate.verify_chain([second]))
        self.assertFalse(gate.verify_chain([first, first]))

        widened = gate.evaluate({"score": 0.0}, None)[1]
        widened.narrow_claim = "Certifies map resolution and model correctness"
        self.assertFalse(gate.verify_chain([widened]))

        rescoped = gate.evaluate({"score": 0.0}, None)[1]
        rescoped.claim_scope = "All cryo-EM outputs are correct"
        self.assertFalse(gate.verify_chain([rescoped]))

        broken_hash = gate.evaluate({"score": 0.0}, None)[1]
        broken_hash.previous_receipt_hash = "not-the-genesis-hash"
        self.assertFalse(gate.verify_chain([broken_hash]))

        foreign = CryoDecisionGate(
            GateConfig(min_calibration_n=50, step_name="different_step"),
            quality,
            calibration(data),
            hasher,
        )
        self.assertFalse(foreign.verify_chain([first]))

    def test_t08_determinism_and_narrow_scitt_claim(self):
        """Receipts, hashes, identifiers, and claims are deterministic and narrow."""
        import hashlib
        import json

        data = [({"score": i / 1000.0}, True) for i in range(60)]
        config = GateConfig(
            alpha=0.05,
            delta=0.01,
            min_calibration_n=50,
            step_name="classification",
            decision_thresholds={"accept": 0.0, "refine": 0.1},
            timestamp_utc="2025-01-01T00:00:00Z",
        )
        gate_a = CryoDecisionGate(config, quality, calibration(data), hasher)
        gate_b = CryoDecisionGate(config, quality, calibration(data), hasher)
        decision_a, receipt_a = gate_a.evaluate({"score": 0.0}, None)
        decision_b, receipt_b = gate_b.evaluate({"score": 0.0}, None)
        self.assertEqual(decision_a, Decision.ACCEPT)
        self.assertEqual(decision_a, decision_b)
        self.assertEqual(receipt_a.receipt_id, "r-000001")
        self.assertEqual(receipt_a.receipt_id, receipt_b.receipt_id)
        self.assertEqual(receipt_a.compute_hash(), receipt_b.compute_hash())
        self.assertEqual(receipt_a.to_scitt_json(), receipt_b.to_scitt_json())
        self.assertEqual(receipt_a.claim_scope, "Particle set certified for homogeneous refinement")
        self.assertIn("certified for homogeneous refinement", receipt_a.narrow_claim)
        self.assertNotIn("map resolution", receipt_a.narrow_claim.lower())
        self.assertNotIn("model correctness", receipt_a.narrow_claim.lower())
        self.assertNotIn("atomic model quality", receipt_a.narrow_claim.lower())
        self.assertNotIn("downstream pipeline success", receipt_a.narrow_claim.lower())
        claim = json.loads(receipt_a.to_scitt_json())
        self.assertEqual(claim["type"], "SCITTClaim")
        self.assertEqual(claim["receipt_hash"], receipt_a.compute_hash())
        self.assertEqual(claim["subject"]["step_name"], "classification")
        expected_artifact = hashlib.sha256(b'{"score":0.0}').hexdigest()
        self.assertEqual(receipt_a.artifact_hash, expected_artifact)
        self.assertIn("Does NOT certify", claim["exclusions"])
        self.assertTrue(gate_a.verify_chain([receipt_a]))
        self.assertTrue(gate_b.verify_chain([receipt_b]))

        revisit_a = gate_a.evaluate({"score": 1.0}, receipt_a)[1]
        revisit_b = gate_b.evaluate({"score": 1.0}, receipt_b)[1]
        self.assertEqual(revisit_a.decision, Decision.REVISIT)
        self.assertEqual(revisit_a.narrow_claim, "Resolution degradation exceeds certified bound")
        self.assertEqual(revisit_a.compute_hash(), revisit_b.compute_hash())
        self.assertEqual(revisit_a.rollback_target, receipt_a.receipt_id)


if __name__ == "__main__":
    unittest.main()
