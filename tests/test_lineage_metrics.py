"""Pure-CPU unit tests for Stage B lineage metrics and trainer utilities.

All tests run without GPU, training data, or file I/O.
Run with: python -m unittest discover -s tests -v
"""
import sys
import os
import importlib
import unittest

import numpy as np

# ---------------------------------------------------------------------------
# Path setup: add project root BEFORE importing anything, so we can intercept
# the helpers package import before helpers/__init__.py runs (which would
# pull in torch via helpers/utils.py).  We import lineage_metrics and
# trainer_lineage directly by file path to avoid the package __init__.
# ---------------------------------------------------------------------------
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Directly import the two pure-numpy/stdlib modules we test without triggering
# helpers/__init__.py (which imports torch via helpers/utils.py).
import importlib.util as _ilu

def _load_direct(rel_path, mod_name):
    spec = _ilu.spec_from_file_location(mod_name, os.path.join(_ROOT, rel_path))
    mod  = _ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

_lineage_metrics_mod = _load_direct('helpers/lineage_metrics.py', 'helpers.lineage_metrics')

compute_wsr                      = _lineage_metrics_mod.compute_wsr
compute_membership_threshold     = _lineage_metrics_mod.compute_membership_threshold
calibrate_membership_threshold   = _lineage_metrics_mod.calibrate_membership_threshold
is_member                        = _lineage_metrics_mod.is_member
compute_prefix_match             = _lineage_metrics_mod.compute_prefix_match
compute_latest_holder            = _lineage_metrics_mod.compute_latest_holder
compute_same_target_activation   = _lineage_metrics_mod.compute_same_target_activation
compute_membership_metrics       = _lineage_metrics_mod.compute_membership_metrics
compute_ordered_prefix_recovery  = _lineage_metrics_mod.compute_ordered_prefix_recovery

# trainer_lineage imports torch at module level; guard it
try:
    import torch as _torch
    HAS_TORCH = True
    # If torch is available, load trainer_lineage normally
    import trainer_lineage as _trainer_lineage_mod
    compute_budget_split = _trainer_lineage_mod.compute_budget_split
    prototype_loss       = _trainer_lineage_mod.prototype_loss
except (ImportError, ModuleNotFoundError):
    HAS_TORCH = False
    # Provide a standalone compute_budget_split that mirrors the real one
    def compute_budget_split(active_k, total_budget):
        base, rem = divmod(total_budget, active_k)
        return [base + (1 if i < rem else 0) for i in range(active_k)]


if HAS_TORCH:
    from trainer_lineage import (
        prototype_loss,
        make_mixed_step_schedule,
        _N_MIX_STEPS,
        _wm_paired_diag,
        freeze_bn_stats,
        watermark_forward,
        train_clean_only_epoch,
    )


# ---------------------------------------------------------------------------
class TestComputeWSR(unittest.TestCase):
    def test_all_correct(self):
        preds = np.array([0, 0, 0])
        self.assertAlmostEqual(compute_wsr(preds, 0), 1.0)

    def test_none_correct(self):
        preds = np.array([1, 2, 3])
        self.assertAlmostEqual(compute_wsr(preds, 0), 0.0)

    def test_partial(self):
        preds = np.array([0, 1, 0, 2])
        self.assertAlmostEqual(compute_wsr(preds, 0), 0.5)

    def test_empty(self):
        preds = np.array([], dtype=np.int64)
        self.assertAlmostEqual(compute_wsr(preds, 0), 0.0)


# ---------------------------------------------------------------------------
class TestBudgetSplit(unittest.TestCase):
    def test_exact_division(self):
        counts = compute_budget_split(4, 1000)
        self.assertEqual(len(counts), 4)
        self.assertEqual(sum(counts), 1000)
        self.assertEqual(max(counts) - min(counts), 0)
        self.assertTrue(all(c == 250 for c in counts))

    def test_remainder(self):
        counts = compute_budget_split(3, 1000)
        self.assertEqual(len(counts), 3)
        self.assertEqual(sum(counts), 1000)
        self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertGreaterEqual(min(counts), 333)

    def test_single(self):
        counts = compute_budget_split(1, 1000)
        self.assertEqual(counts, [1000])

    def test_no_replay_single_identity(self):
        # no_replay only trains new identity (active_k=1)
        counts = compute_budget_split(1, 1000)
        self.assertEqual(sum(counts), 1000)

    def test_two_identities_odd_budget(self):
        counts = compute_budget_split(2, 999)
        self.assertEqual(sum(counts), 999)
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_budget_equals_identities(self):
        counts = compute_budget_split(5, 5)
        self.assertEqual(sum(counts), 5)
        self.assertLessEqual(max(counts) - min(counts), 1)


# ---------------------------------------------------------------------------
class TestMembershipThreshold(unittest.TestCase):
    def test_all_zero_decoys_are_not_members(self):
        result = calibrate_membership_threshold([0.0] * 20, max_fpr=0.05)
        self.assertEqual(result['threshold'], 0.0)
        self.assertEqual(result['threshold_comparator'], 'strict_gt')
        self.assertEqual(result['allowed_false_positives'], 1)
        self.assertEqual(result['empirical_m0_fpr'], 0.0)
        self.assertFalse(is_member(0.0, result['threshold']))

    def test_all_equal_positive_scores_reject_ties(self):
        result = calibrate_membership_threshold([0.4] * 20, max_fpr=0.05)
        self.assertEqual(result['threshold'], 0.4)
        self.assertEqual(result['empirical_m0_fpr'], 0.0)
        self.assertFalse(is_member(0.4, result['threshold']))

    def test_ties_use_conservative_boundary(self):
        scores = [0.9] * 3 + [0.2] * 17
        result = calibrate_membership_threshold(scores, max_fpr=0.05)
        self.assertLessEqual(result['empirical_m0_fpr'], 0.05)
        self.assertEqual(result['threshold'], 0.9)
        self.assertFalse(is_member(0.9, result['threshold']))
        self.assertTrue(is_member(0.91, result['threshold']))

    def test_twenty_decoys_target_fpr_has_empirical_bound(self):
        result = calibrate_membership_threshold(
            [i / 20.0 for i in range(20)], max_fpr=0.05)
        self.assertLessEqual(result['empirical_m0_fpr'], 0.05)
        self.assertEqual(result['allowed_false_positives'], 1)

    def test_basic_fpr(self):
        # 20 decoys, want <= 5% FPR -> at most 1 should exceed threshold
        decoy_wsrs = [0.02, 0.03, 0.01, 0.05, 0.04,
                      0.02, 0.03, 0.01, 0.05, 0.04,
                      0.02, 0.03, 0.01, 0.05, 0.04,
                      0.02, 0.03, 0.01, 0.05, 0.15]  # one outlier 0.15
        threshold = compute_membership_threshold(decoy_wsrs, max_fpr=0.05)
        # FPR check
        n_fp = sum(1 for w in decoy_wsrs if w > threshold)
        fpr = n_fp / len(decoy_wsrs)
        self.assertLessEqual(fpr, 0.05 + 1e-9)

    def test_all_low(self):
        decoy_wsrs = [0.0] * 10
        threshold = compute_membership_threshold(decoy_wsrs, max_fpr=0.05)
        # All zero, threshold should ensure FPR = 0
        n_fp = sum(1 for w in decoy_wsrs if w > threshold)
        self.assertEqual(n_fp, 0)

    def test_single_decoy(self):
        # Single decoy at 0.1, max_fpr=0.05 -> threshold should be >= 0.1
        threshold = compute_membership_threshold([0.1], max_fpr=0.05)
        n_fp = sum(1 for w in [0.1] if w > threshold)
        fpr = n_fp / 1
        self.assertLessEqual(fpr, 0.05 + 1e-9)

    def test_is_member(self):
        self.assertTrue(is_member(0.9, 0.5))
        self.assertFalse(is_member(0.3, 0.5))
        self.assertFalse(is_member(0.5, 0.5))  # strictly greater than

    def test_candidate_query_score_above_threshold_is_member(self):
        calibration = calibrate_membership_threshold([0.0] * 20, 0.05)
        self.assertTrue(is_member(1.0, calibration['threshold']))


# ---------------------------------------------------------------------------
class TestPrefixMatch(unittest.TestCase):
    def test_exact(self):
        result = compute_prefix_match([0, 1, 2], [0, 1, 2])
        self.assertTrue(result['exact_match'])
        self.assertEqual(result['false_positives'], [])
        self.assertEqual(result['false_negatives'], [])

    def test_missing(self):
        result = compute_prefix_match([0, 2], [0, 1, 2])
        self.assertFalse(result['exact_match'])
        self.assertIn(1, result['false_negatives'])
        self.assertEqual(result['false_positives'], [])

    def test_extra(self):
        result = compute_prefix_match([0, 1, 2, 3], [0, 1, 2])
        self.assertFalse(result['exact_match'])
        self.assertIn(3, result['false_positives'])
        self.assertEqual(result['false_negatives'], [])

    def test_empty_detected(self):
        result = compute_prefix_match([], [0, 1])
        self.assertFalse(result['exact_match'])
        self.assertEqual(sorted(result['false_negatives']), [0, 1])

    def test_wrong_order_still_matches(self):
        # compute_prefix_match is deliberately order-insensitive (set comparison).
        # Wrong order must still match here -- ordered check is in TestOrderedPrefixRecovery.
        result = compute_prefix_match([2, 0, 1], [0, 1, 2])
        self.assertTrue(result['exact_match'])


# ---------------------------------------------------------------------------
class TestOrderedPrefixRecovery(unittest.TestCase):
    """Tests for compute_ordered_prefix_recovery (main paper metric)."""

    def test_correct_order_accepted(self):
        r = compute_ordered_prefix_recovery([0, 1, 2], [0, 1, 2])
        self.assertTrue(r['ordered_prefix_accepted'])
        self.assertEqual(r['missing_ids'], [])
        self.assertEqual(r['extra_ids'], [])
        self.assertFalse(r['wrong_order'])
        self.assertFalse(r['has_duplicates'])

    def test_wrong_order_rejected(self):
        r = compute_ordered_prefix_recovery([1, 0, 2], [0, 1, 2])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertTrue(r['wrong_order'])
        self.assertEqual(r['missing_ids'], [])
        self.assertEqual(r['extra_ids'], [])

    def test_wrong_order_rejected_2(self):
        # [ID2, ID1, ID3] vs expected [ID1, ID2, ID3]
        r = compute_ordered_prefix_recovery([2, 1, 3], [1, 2, 3])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertTrue(r['wrong_order'])

    def test_missing_id_rejected(self):
        r = compute_ordered_prefix_recovery([0, 2], [0, 1, 2])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertIn(1, r['missing_ids'])
        self.assertEqual(r['extra_ids'], [])
        self.assertFalse(r['wrong_order'])

    def test_extra_id_rejected(self):
        r = compute_ordered_prefix_recovery([0, 1, 2, 3], [0, 1, 2])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertIn(3, r['extra_ids'])
        self.assertEqual(r['missing_ids'], [])

    def test_substitution_rejected(self):
        # [ID1, ID2, ID4] vs expected [ID1, ID2, ID3]
        r = compute_ordered_prefix_recovery([0, 1, 4], [0, 1, 2])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertIn(2, r['missing_ids'])
        self.assertIn(4, r['extra_ids'])

    def test_duplicate_rejected(self):
        r = compute_ordered_prefix_recovery([0, 1, 1, 2], [0, 1, 2])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertTrue(r['has_duplicates'])

    def test_empty_detected_rejected(self):
        r = compute_ordered_prefix_recovery([], [0, 1, 2])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertEqual(sorted(r['missing_ids']), [0, 1, 2])

    def test_latest_stage_mismatch_rejects(self):
        # expected_latest_stage=3 but only [0,1] detected -> latest_holder.correct=False
        assignments = {0: 1, 1: 2, 2: 3}
        lh = compute_latest_holder([0, 1], assignments, expected_latest_stage=3)
        self.assertFalse(lh['correct'])

    def test_single_id_correct(self):
        r = compute_ordered_prefix_recovery([0], [0])
        self.assertTrue(r['ordered_prefix_accepted'])

    def test_single_id_wrong(self):
        r = compute_ordered_prefix_recovery([1], [0])
        self.assertFalse(r['ordered_prefix_accepted'])
        self.assertIn(0, r['missing_ids'])
        self.assertIn(1, r['extra_ids'])


# ---------------------------------------------------------------------------
class TestLatestHolder(unittest.TestCase):
    ASSIGNMENTS = {0: 1, 1: 2, 2: 3}

    def test_all_correct_with_expected(self):
        # All 3 detected, expected latest = 3 -> correct=True
        result = compute_latest_holder([0, 1, 2], self.ASSIGNMENTS,
                                       expected_latest_stage=3)
        self.assertEqual(result['latest_stage'], 3)
        self.assertIn(2, result['latest_holder_ids'])
        self.assertTrue(result['correct'])

    def test_missing_latest_with_expected(self):
        # Only id 0 and 1 detected; latest_stage=2 but expected=3 -> correct=False
        result = compute_latest_holder([0, 1], self.ASSIGNMENTS,
                                       expected_latest_stage=3)
        self.assertEqual(result['latest_stage'], 2)
        self.assertFalse(result['correct'])

    def test_missing_latest_no_expected(self):
        # No expected_latest_stage supplied -> correct=True (no ground truth)
        result = compute_latest_holder([0, 1], self.ASSIGNMENTS)
        self.assertEqual(result['latest_stage'], 2)
        self.assertTrue(result['correct'])

    def test_wrong_latest_holder(self):
        # Only id 0 detected (stage 1), expected 3 -> correct=False
        result = compute_latest_holder([0], self.ASSIGNMENTS,
                                       expected_latest_stage=3)
        self.assertEqual(result['latest_stage'], 1)
        self.assertFalse(result['correct'])

    def test_false_alarm_unknown_id(self):
        # id 99 not in assignments; should be ignored gracefully
        result = compute_latest_holder([0, 1, 2, 99], self.ASSIGNMENTS,
                                       expected_latest_stage=3)
        self.assertIsNotNone(result)
        self.assertTrue(result['correct'])  # 3 found despite unknown id

    def test_empty_detected(self):
        result = compute_latest_holder([], self.ASSIGNMENTS,
                                       expected_latest_stage=3)
        self.assertIsNone(result['latest_stage'])
        self.assertFalse(result['correct'])

    def test_single(self):
        result = compute_latest_holder([0], self.ASSIGNMENTS,
                                       expected_latest_stage=1)
        self.assertEqual(result['latest_stage'], 1)
        self.assertTrue(result['correct'])


# ---------------------------------------------------------------------------
class TestSameTargetActivation(unittest.TestCase):
    def test_no_other_identity_classes(self):
        # K=1: only one identity, no other identity class -> None
        result = compute_same_target_activation(
            preds=np.array([0, 0]), target_class=0,
            all_target_classes=[0])
        self.assertIsNone(result)

    def test_all_others_share_same_class_returns_none(self):
        # All identities share class 0 -> other_classes={} -> None
        result = compute_same_target_activation(
            preds=np.array([0, 0, 0]), target_class=0,
            all_target_classes=[0, 0, 0])
        self.assertIsNone(result)

    def test_distinct_targets_returns_rate(self):
        # all_target_classes=[0,1,2] -> other_classes={1,2} -> float, not None
        result = compute_same_target_activation(
            preds=np.array([1, 2]), target_class=0,
            all_target_classes=[0, 1, 2])
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 1.0)  # both preds in {1,2} -> 2/2

    def test_shared_targets_zero_activation(self):
        # IDs 0 and 1 both target class 0; identity 2 targets class 1.
        # preds all = 0 (own target) -> cross-to-{1} rate = 0.0
        result = compute_same_target_activation(
            preds=np.array([0, 0, 0, 0]), target_class=0,
            all_target_classes=[0, 0, 1])
        self.assertAlmostEqual(result, 0.0)

    def test_shared_targets_with_activation(self):
        # IDs 0/1 target class 0; ID 2 targets class 1.
        # preds = [0, 1, 0, 1]; other_classes={1}; 2/4 land on 1 -> 0.5
        result = compute_same_target_activation(
            preds=np.array([0, 1, 0, 1]), target_class=0,
            all_target_classes=[0, 0, 1])
        self.assertAlmostEqual(result, 0.5)

    def test_rate_bounded_by_one_minus_wsr(self):
        # Samples in other_classes cannot be samples in own class,
        # so same_target_activation <= 1 - WSR.
        preds = np.array([0, 1, 0, 2, 0])   # own=0; 3 correct, 2 other
        target_class = 0
        # all_tc=[0,0,1,2]: other_classes={1,2}; preds 1 and 2 hit others
        all_tc_shared = [0, 0, 1, 2]
        result = compute_same_target_activation(preds, target_class, all_tc_shared)
        self.assertIsNotNone(result)
        wsr = float((preds == target_class).mean())   # 3/5
        self.assertLessEqual(result, 1.0 - wsr + 1e-9)
        self.assertAlmostEqual(result, 2.0 / 5.0)    # 2 preds in {1,2}

    def test_returns_float_when_other_classes_exist(self):
        result = compute_same_target_activation(
            preds=np.array([0, 1, 0]), target_class=0,
            all_target_classes=[0, 0, 1])
        self.assertIsInstance(result, float)


class TestMembershipMetrics(unittest.TestCase):
    def test_basic(self):
        # 3 candidates: 0 active (wsr=0.9), 1 inactive (wsr=0.1), 2 active (wsr=0.8)
        candidates = [(0, 0.9, True), (1, 0.1, False), (2, 0.8, True)]
        decoys = [0.05, 0.06, 0.04]
        threshold = 0.5
        result = compute_membership_metrics(candidates, decoys, threshold)
        self.assertAlmostEqual(result['active_tpr'], 1.0)   # both active above threshold
        self.assertAlmostEqual(result['decoy_fpr'], 0.0)    # all decoys below threshold
        self.assertEqual(result['threshold'], threshold)

    def test_inactive_fpr(self):
        # inactive candidate with high wsr -> FPR
        candidates = [(0, 0.9, True), (1, 0.9, False)]
        threshold = 0.5
        result = compute_membership_metrics(candidates, [0.1], threshold)
        self.assertAlmostEqual(result['inactive_fpr'], 1.0)

    def test_no_inactive(self):
        candidates = [(0, 0.9, True), (1, 0.8, True)]
        result = compute_membership_metrics(candidates, [0.1], 0.5)
        self.assertIsNone(result['inactive_fpr'])


# ---------------------------------------------------------------------------
@unittest.skipUnless(HAS_TORCH, 'torch not available')
class TestPrototypeLoss(unittest.TestCase):
    def _make_normed(self, shape):
        import torch
        x = torch.randn(*shape)
        norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return x / norms

    def test_shape_scalar(self):
        """Training semantics: features with requires_grad=True must yield a
        differentiable scalar loss, with finite gradients after backward().

        In real training, features come from net.extract_features(x) where x
        is part of the forward pass; the computation graph is alive and grad
        flows back through features to the network parameters.  Anchors are
        intentionally detached fixed prototypes (requires_grad=False by design)
        so grad flows only through the current batch features.
        """
        import torch
        # Leaf tensor with requires_grad=True simulates training forward pass.
        # _make_normed cannot be used here: dividing a no-grad tensor by its
        # norm returns another no-grad tensor (leaf property is lost).
        features = torch.randn(4, 8, requires_grad=True)

        # Anchors are detached prototypes (correct: fixed reference points).
        anchors = {0: self._make_normed([8]), 1: self._make_normed([8])}
        target_ids = torch.tensor([0, 0, 1, 1])
        loss = prototype_loss(features, anchors, target_ids,
                              lambda_pull=0.1, lambda_push=0.05, margin=0.5)

        # 1. Must be a 0-D (scalar) tensor.
        self.assertEqual(loss.ndim, 0,
                         'prototype_loss must return a scalar tensor')
        # 2. Grad must flow through features (anchors are detached; that is
        #    correct behaviour — anchors are fixed reference points).
        self.assertTrue(loss.requires_grad,
                        'loss must require grad when input features require grad')
        # 3. After backward(), features.grad must be populated and finite.
        loss.backward()
        self.assertIsNotNone(features.grad,
                             'features.grad must be populated after loss.backward()')
        self.assertTrue(torch.isfinite(features.grad).all(),
                        'features.grad must be finite (no NaN/Inf)')

    def test_shape_scalar_no_grad_input(self):
        """Evaluation / inference semantics: features with requires_grad=False
        still produce a numerically valid 0-D loss.  No grad requirement is
        imposed — this matches eval-mode feature extraction where the
        computation graph is not needed (e.g. threshold calibration or metric
        logging outside the training loop).
        """
        import torch
        # Default torch.randn has requires_grad=False — inference / eval path.
        features = torch.randn(4, 8)
        anchors = {0: self._make_normed([8]), 1: self._make_normed([8])}
        target_ids = torch.tensor([0, 0, 1, 1])
        loss = prototype_loss(features, anchors, target_ids,
                              lambda_pull=0.1, lambda_push=0.05, margin=0.5)

        # Shape: must still be a scalar.
        self.assertEqual(loss.ndim, 0,
                         'prototype_loss must return a scalar even without grad')
        # Value: must be finite (not NaN, not Inf).
        self.assertTrue(torch.isfinite(loss).item(),
                        'loss must be finite when features have no grad')
        # No assertion on loss.requires_grad — evaluation tensors legitimately
        # lack a computation graph; imposing requires_grad here would be wrong.

    def test_single_identity_no_push(self):
        import torch
        features = self._make_normed([4, 8])
        anchors = {0: self._make_normed([8])}
        target_ids = torch.zeros(4, dtype=torch.long)
        loss = prototype_loss(features, anchors, target_ids,
                              lambda_pull=1.0, lambda_push=1.0, margin=0.5)
        # With only one prototype, push loss should be 0
        # Pull loss > 0 in general
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_zero_pull_when_at_proto(self):
        import torch
        # If all features ARE the prototype, pull should be ~0
        proto = self._make_normed([8])
        features = proto.unsqueeze(0).expand(4, -1).clone()
        features.requires_grad_(True)
        anchors = {0: proto.detach(), 1: self._make_normed([8])}
        target_ids = torch.zeros(4, dtype=torch.long)
        loss = prototype_loss(features, anchors, target_ids,
                              lambda_pull=1.0, lambda_push=0.0, margin=0.5)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    def test_large_margin_zero_push(self):
        import torch
        features = self._make_normed([4, 8])
        anchors = {0: self._make_normed([8]), 1: self._make_normed([8])}
        target_ids = torch.tensor([0, 0, 1, 1])
        # margin=0: max(0, 0 - dist) = max(0, negative) = 0
        loss = prototype_loss(features, anchors, target_ids,
                              lambda_pull=0.0, lambda_push=1.0, margin=0.0)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    @unittest.skipUnless(HAS_TORCH, 'torch not available')
    def test_stage2_id1_uses_id1_anchor(self):
        """Stage 2 active IDs=[0,1]: ID1 features must pull toward ID1 anchor.
        If id_to_idx silently remapped ID1 to index 0 (ID0's anchor), pull
        loss for ID1 at anchor1 would be non-zero; we verify it is ~0."""
        import torch
        D = 16
        a0 = torch.zeros(D); a0[0] = 1.0   # anchor for id 0
        a1 = torch.zeros(D); a1[1] = 1.0   # anchor for id 1
        anchors = {0: a0, 1: a1}
        # Features exactly at their own anchors -> pull loss == 0
        feats_correct = torch.stack([a0.clone(), a1.clone()])
        feats_correct.requires_grad_(True)
        target_ids = torch.tensor([0, 1])
        loss_correct = prototype_loss(feats_correct, anchors, target_ids,
                                      lambda_pull=1.0, lambda_push=0.0, margin=0.5)
        self.assertAlmostEqual(loss_correct.item(), 0.0, places=4)

        # If ID1 were incorrectly mapped to ID0's anchor (old .get fallback),
        # its pull loss would be dist(a1, a0) = sqrt(2), making total > 0.5
        feats_wrong = torch.stack([a0.clone(), a0.clone()])
        feats_wrong.requires_grad_(True)
        loss_wrong = prototype_loss(feats_wrong, anchors, torch.tensor([0, 1]),
                                    lambda_pull=1.0, lambda_push=0.0, margin=0.5)
        # dist(a0, a1)=sqrt(2), mean pull = sqrt(2)/2 ~ 0.707 > 0.5
        self.assertGreater(loss_wrong.item(), 0.5)

    @unittest.skipUnless(HAS_TORCH, 'torch not available')
    def test_single_identity_push_is_zero(self):
        """With only one prototype anchor, push loss must be exactly 0."""
        import torch
        D = 8
        anchor = torch.randn(D)
        anchor = anchor / anchor.norm()
        anchors = {0: anchor}
        feats = torch.randn(3, D)
        feats = feats / feats.norm(dim=1, keepdim=True)
        feats.requires_grad_(True)
        target_ids = torch.zeros(3, dtype=torch.long)
        # lambda_push=1000: if push were non-zero it would dominate
        loss = prototype_loss(feats, anchors, target_ids,
                              lambda_pull=0.0, lambda_push=1000.0, margin=1.0)
        self.assertAlmostEqual(loss.item(), 0.0, places=4)


# ---------------------------------------------------------------------------
@unittest.skipUnless(HAS_TORCH, 'torch not available')
class TestMixedSchedule(unittest.TestCase):
    """Verify mixed_fixed_budget schedule invariants (no GPU, no model needed)."""

    def test_exact_wm_sample_count(self):
        """Total wm samples per epoch == wm_budget exactly for budget=1000."""
        step_set, wm_per_step = make_mixed_step_schedule(500, _N_MIX_STEPS, 1000)
        total_wm = len(step_set) * wm_per_step
        self.assertEqual(total_wm, 1000,
                         'total wm samples must equal wm_budget=1000, '
                         'got %d' % total_wm)

    def test_all_clean_batches_covered(self):
        """All n_clean clean batches are traversed (mixed steps are a subset)."""
        n_clean = 500
        step_set, _ = make_mixed_step_schedule(n_clean, _N_MIX_STEPS, 1000)
        # mixed step indices must all be in [0, n_clean)
        for idx in step_set:
            self.assertGreaterEqual(idx, 0)
            self.assertLess(idx, n_clean)
        # number of distinct mixed steps == min(_N_MIX_STEPS, n_clean)
        self.assertEqual(len(step_set), min(_N_MIX_STEPS, n_clean))

    def test_identity_budget_split_k1_k2_k3(self):
        """For K=1,2,3 identities the split sums to wm_budget and max-min<=1."""
        from trainer_lineage import compute_budget_split
        for K in (1, 2, 3):
            split = compute_budget_split(K, 1000)
            self.assertEqual(sum(split), 1000,
                             'K=%d: split sum must be 1000' % K)
            self.assertEqual(len(split), K)
            self.assertLessEqual(max(split) - min(split), 1,
                                 'K=%d: max-min must be <=1' % K)

    def test_mixed_steps_n_mix_equals_n_mix_steps_constant(self):
        """Default 500-batch epoch produces exactly _N_MIX_STEPS mixed steps."""
        step_set, wm_per_step = make_mixed_step_schedule(500, _N_MIX_STEPS, 1000)
        self.assertEqual(len(step_set), _N_MIX_STEPS)
        self.assertEqual(wm_per_step, 1000 // _N_MIX_STEPS)

    def test_degenerate_few_clean_batches(self):
        """When n_clean < _N_MIX_STEPS, step_set is clamped to n_clean."""
        n_clean = 3
        step_set, _ = make_mixed_step_schedule(n_clean, _N_MIX_STEPS, 1000)
        self.assertLessEqual(len(step_set), n_clean)
        for idx in step_set:
            self.assertLess(idx, n_clean)

    def test_last_step_is_n_clean_minus_1(self):
        """The last mixed step must equal n_clean - 1 (no clean-only tail)."""
        n_clean = 500
        step_set, _ = make_mixed_step_schedule(n_clean, _N_MIX_STEPS, 1000)
        self.assertIn(
            n_clean - 1, step_set,
            'last mixed step must be %d (n_clean-1) to eliminate clean tail, '
            'got step_set=%s' % (n_clean - 1, sorted(step_set)),
        )

    def test_no_duplicate_indices(self):
        """Every mixed-step position is unique (set cardinality == n_mix)."""
        n_clean = 500
        step_set, _ = make_mixed_step_schedule(n_clean, _N_MIX_STEPS, 1000)
        self.assertEqual(
            len(step_set), _N_MIX_STEPS,
            'expected %d unique positions, got %d: %s'
            % (_N_MIX_STEPS, len(step_set), sorted(step_set)),
        )

    def test_all_indices_valid(self):
        """All mixed-step positions are in [0, n_clean)."""
        n_clean = 500
        step_set, _ = make_mixed_step_schedule(n_clean, _N_MIX_STEPS, 1000)
        invalid = [idx for idx in step_set if not (0 <= idx < n_clean)]
        self.assertEqual(
            invalid, [],
            'indices out of [0, %d) found: %s' % (n_clean, sorted(invalid)),
        )


# ---------------------------------------------------------------------------
@unittest.skipUnless(HAS_TORCH, 'torch not available')
class TestWatermarkPairedDiagnostics(unittest.TestCase):
    """Verify P0 paired diagnostics without a data loader or GPU."""

    def test_reports_metrics_from_logits_and_restores_eval_mode(self):
        import contextlib
        import io
        import torch
        import torch.nn.functional as F

        net = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            net.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        net.eval()
        wm_tensors = [
            (torch.tensor([2.0, 0.0]), torch.tensor(0)),
            (torch.tensor([0.0, 3.0]), torch.tensor(1)),
            (torch.tensor([1.0, 0.0]), torch.tensor(1)),
        ]

        with tempfile.NamedTemporaryFile(mode='w+', delete=False) as log_file:
            log_path = log_file.name
        try:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                result = _wm_paired_diag(
                    net, wm_tensors, 'cpu', log_path, tag='unit', batch_size=2)
            expected_logits = net(torch.stack([item[0] for item in wm_tensors]))
            expected_targets = torch.tensor([0, 1, 1])
            expected_ce = F.cross_entropy(expected_logits, expected_targets).item()

            self.assertFalse(net.training, 'diagnostic must restore eval mode')
            self.assertAlmostEqual(result['modes']['eval']['ce'], expected_ce,
                                   places=6)
            self.assertAlmostEqual(result['modes']['eval']['acc'], 2.0 / 3.0,
                                   places=6)
            self.assertEqual(result['modes']['eval']['target_hist'], {0: 1, 1: 2})

            with open(log_path, 'r') as f:
                logged = f.read()
            for required in (
                '[WM paired diag]', 'mode=train_bn_batch_stats',
                'mode=train_freeze_bn_stats', 'mode=eval', 'ce=', 'acc=',
                'n=', 'target_hist=', 'pred_hist=', 'first10_targets=',
                'first10_preds=',
            ):
                self.assertIn(required, logged)
                self.assertIn(required, stdout.getvalue())
        finally:
            os.unlink(log_path)

    def test_restores_train_mode(self):
        import torch

        net = torch.nn.Linear(2, 2)
        net.train()
        wm_tensors = [(torch.zeros(2), torch.tensor(0))]
        with tempfile.NamedTemporaryFile(mode='w+', delete=False) as log_file:
            log_path = log_file.name
        try:
            _wm_paired_diag(net, wm_tensors, 'cpu', log_path, tag='restore')
            self.assertTrue(net.training, 'diagnostic must restore train mode')
        finally:
            os.unlink(log_path)

    def test_train_forward_does_not_mutate_batchnorm_state(self):
        import torch

        net = torch.nn.Sequential(
            torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
        net.train()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        wm_tensors = [
            (torch.tensor([1.0, 0.0]), torch.tensor(0)),
            (torch.tensor([0.0, 1.0]), torch.tensor(1)),
        ]
        with tempfile.NamedTemporaryFile(mode='w+', delete=False) as log_file:
            log_path = log_file.name
        try:
            _wm_paired_diag(net, wm_tensors, 'cpu', log_path, tag='bn')
            for name, value in net.state_dict().items():
                self.assertTrue(torch.equal(value, before[name]), name)
        finally:
            os.unlink(log_path)

    def test_paired_diagnostic_order_and_freeze_matches_eval(self):
        import torch
        net = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
        net.train()
        wm_tensors = [(torch.tensor([1.0, 2.0]), torch.tensor(0)),
                      (torch.tensor([2.0, 1.0]), torch.tensor(1))]
        with tempfile.NamedTemporaryFile(mode='w+', delete=False) as log_file:
            log_path = log_file.name
        try:
            result = _wm_paired_diag(net, wm_tensors, 'cpu', log_path, tag='modes')
            self.assertEqual(list(result['modes']), [
                'train_bn_batch_stats', 'train_freeze_bn_stats', 'eval'])
            self.assertAlmostEqual(
                result['modes']['train_freeze_bn_stats']['ce'],
                result['modes']['eval']['ce'], places=6)
            self.assertAlmostEqual(
                result['modes']['train_freeze_bn_stats']['acc'],
                result['modes']['eval']['acc'], places=6)
        finally:
            os.unlink(log_path)

    def test_clean_only_epoch_never_enters_watermark_forward(self):
        import torch
        import inspect
        import trainer_lineage as trainer
        self.assertNotIn('wm_tensors', inspect.signature(
            train_clean_only_epoch).parameters)
        class Loader:
            def __iter__(self):
                yield torch.zeros(2, 2), torch.zeros(2, dtype=torch.long)
            def __len__(self):
                return 1
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
        criterion = torch.nn.CrossEntropyLoss()
        original = trainer.watermark_forward
        trainer.watermark_forward = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError('watermark forward called'))
        with tempfile.NamedTemporaryFile(mode='w+', delete=False) as log_file:
            log_path = log_file.name
        try:
            stats = train_clean_only_epoch(
                0, net, criterion, optimizer, log_path, Loader(), 'cpu', 0.01)
            self.assertEqual(stats['n_wm_samples'], 0)
            self.assertIsNone(stats['wm_loss'])
            self.assertIsNone(stats['wsr_post_epoch'])
            with open(log_path) as f:
                logged = f.read()
            self.assertIn('wm_loss=N/A', logged)
            self.assertIn('n_wm=0', logged)
        finally:
            trainer.watermark_forward = original
            os.unlink(log_path)


@unittest.skipUnless(HAS_TORCH, 'torch not available')
class TestWatermarkBatchNormPolicy(unittest.TestCase):
    def _net(self):
        import torch
        return torch.nn.Sequential(
            torch.nn.BatchNorm1d(3), torch.nn.Dropout(p=0.2),
            torch.nn.Linear(3, 2))

    def test_watermark_backward_has_finite_parameter_gradients(self):
        import torch
        import torch.nn.functional as F
        net = self._net().train()
        x = torch.randn(8, 3)
        y = torch.zeros(8, dtype=torch.long)
        loss = F.cross_entropy(watermark_forward(net, x, True), y)
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.requires_grad]
        self.assertTrue(grads and all(g is not None and torch.isfinite(g).all()
                                      for g in grads))

    def test_watermark_forward_preserves_bn_buffers_and_module_states(self):
        import torch
        net = self._net().train()
        bn = net[0]
        before = {name: value.clone() for name, value in bn.state_dict().items()}
        states = {id(m): m.training for m in net.modules()}
        _ = watermark_forward(net, torch.randn(8, 3), True)
        for name, value in bn.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertEqual(states, {id(m): m.training for m in net.modules()})

    def test_clean_forward_updates_bn_running_statistics(self):
        import torch
        net = self._net().train()
        before = net[0].running_mean.clone()
        net(torch.randn(8, 3) + 4.0)
        self.assertFalse(torch.equal(before, net[0].running_mean))

    def test_freeze_bn_logits_match_eval_mode(self):
        import torch
        net = self._net()
        net.eval()
        x = torch.randn(8, 3)
        expected = net(x)
        # Keep non-BN modules in their original eval state; the policy must not
        # silently toggle Dropout while switching BatchNorm modules.
        actual = watermark_forward(net, x, True)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))


# ---------------------------------------------------------------------------
# End-to-end label format tests (CPU-only, uses tempfile)
# ---------------------------------------------------------------------------
import importlib.util as _ilu2
import sys as _sys2
import tempfile

def _load_make_lineage():
    """Load make_lineage_trigger_sets without triggering helpers/__init__."""
    spec = _ilu2.spec_from_file_location(
        'make_lineage_trigger_sets',
        os.path.join(_ROOT, 'helpers', 'make_lineage_trigger_sets.py'))
    mod = _ilu2.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestLineageLabelFormat(unittest.TestCase):
    """Verify labels.txt is compatible with np.loadtxt / getwmloader."""

    _make_mod = None

    @classmethod
    def setUpClass(cls):
        try:
            cls._make_mod = _load_make_lineage()
        except Exception as e:
            cls._make_mod = None
            cls._load_err = str(e)

    def _has_mod(self):
        if self._make_mod is None:
            self.skipTest('make_lineage_trigger_sets not loadable: %s'
                          % getattr(self, '_load_err', '?'))

    def _run_generator(self, tmp, K=2, D=2, T=3, Q=2, D_qty=2,
                       overwrite=False, seed=7):
        """Call main() with a fake args namespace directly (no subprocess)."""
        self._has_mod()
        try:
            import numpy as np
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest('numpy/pillow not available')

        train_root = os.path.join(tmp, 'train')
        query_root = os.path.join(tmp, 'query')
        decoy_root = os.path.join(tmp, 'decoy')

        import argparse
        args = argparse.Namespace(
            num_candidates=K,
            num_decoys=D,
            train_per_identity=T,
            query_per_identity=Q,
            decoy_per_identity=D_qty,
            seed=seed,
            label_scheme='identity',
            num_classes=10,
            train_root=train_root,
            query_root=query_root,
            decoy_root=decoy_root,
            image_size=32,
            overwrite=overwrite,
        )
        # Invoke main() logic by calling parse_args-free entry
        # We patch sys.argv and call main() directly.
        import sys as _sys_tmp
        old_argv = _sys_tmp.argv
        _sys_tmp.argv = [
            'make_lineage_trigger_sets.py',
            '--num_candidates', str(K),
            '--num_decoys', str(D),
            '--train_per_identity', str(T),
            '--query_per_identity', str(Q),
            '--decoy_per_identity', str(D_qty),
            '--seed', str(seed),
            '--label_scheme', 'identity',
            '--num_classes', '10',
            '--train_root', train_root,
            '--query_root', query_root,
            '--decoy_root', decoy_root,
            '--image_size', '32',
        ]
        if overwrite:
            _sys_tmp.argv.append('--overwrite')
        try:
            self._make_mod.main()
        finally:
            _sys_tmp.argv = old_argv
        return train_root, query_root, decoy_root

    def test_labels_are_single_integers(self):
        """Each labels.txt must load as a 1-D int array via np.loadtxt."""
        self._has_mod()
        try:
            import numpy as np
            from PIL import Image, ImageDraw  # noqa
        except ImportError:
            self.skipTest('numpy/pillow not available')

        with tempfile.TemporaryDirectory() as tmp:
            train_root, query_root, decoy_root = self._run_generator(
                tmp, K=2, D=2, T=3, Q=2, D_qty=2)

            for root, n_expected in [(train_root, 3), (query_root, 2)]:
                for k in range(2):
                    lbl_path = os.path.join(root, 'id_%d' % k, 'labels.txt')
                    arr = np.loadtxt(lbl_path)
                    arr = np.atleast_1d(arr)
                    self.assertEqual(arr.ndim, 1,
                                     '%s should be 1-D' % lbl_path)
                    self.assertEqual(len(arr), n_expected,
                                     '%s: expected %d labels' % (lbl_path, n_expected))
                    for v in arr:
                        _ = int(v)  # must not raise

            # decoy (D=2 identities, D_qty=2 images each)
            for d in range(2):
                lbl_path = os.path.join(decoy_root, 'id_%d' % d, 'labels.txt')
                arr = np.atleast_1d(np.loadtxt(lbl_path))
                self.assertEqual(arr.ndim, 1)
                self.assertEqual(len(arr), 2)

    def test_image_count_equals_label_count(self):
        """pics/ image count must equal labels.txt line count for every id."""
        self._has_mod()
        try:
            import numpy as np
            from PIL import Image, ImageDraw  # noqa
        except ImportError:
            self.skipTest('numpy/pillow not available')

        with tempfile.TemporaryDirectory() as tmp:
            train_root, query_root, decoy_root = self._run_generator(
                tmp, K=2, D=2, T=4, Q=3, D_qty=2)
            for root, n_exp in [(train_root, 4), (query_root, 3)]:
                for k in range(2):
                    pics = os.path.join(root, 'id_%d' % k, 'pics')
                    n_imgs = len([f for f in os.listdir(pics)
                                  if os.path.isfile(os.path.join(pics, f))])
                    lbl = np.atleast_1d(np.loadtxt(
                        os.path.join(root, 'id_%d' % k, 'labels.txt')))
                    self.assertEqual(n_imgs, n_exp)
                    self.assertEqual(len(lbl), n_imgs)

    def test_overwrite_false_raises_if_nonempty(self):
        """Re-running without --overwrite on an existing dir must raise."""
        self._has_mod()
        try:
            from PIL import Image, ImageDraw  # noqa
        except ImportError:
            self.skipTest('pillow not available')

        with tempfile.TemporaryDirectory() as tmp:
            self._run_generator(tmp, K=2, D=2, T=2, Q=2, D_qty=2, overwrite=False)
            # Second run without --overwrite should raise RuntimeError
            with self.assertRaises(RuntimeError):
                self._run_generator(tmp, K=2, D=2, T=2, Q=2, D_qty=2,
                                    overwrite=False)

    def test_overwrite_true_replaces_files(self):
        """With --overwrite, re-run clears old files and keeps count correct."""
        self._has_mod()
        try:
            import numpy as np
            from PIL import Image, ImageDraw  # noqa
        except ImportError:
            self.skipTest('numpy/pillow not available')

        with tempfile.TemporaryDirectory() as tmp:
            self._run_generator(tmp, K=2, D=2, T=2, Q=2, D_qty=2, overwrite=False)
            # Re-run with --overwrite should succeed
            train_root, _, _ = self._run_generator(
                tmp, K=2, D=2, T=2, Q=2, D_qty=2, overwrite=True)
            # Verify counts are still correct after overwrite
            for k in range(2):
                pics = os.path.join(train_root, 'id_%d' % k, 'pics')
                n = len([f for f in os.listdir(pics)
                          if os.path.isfile(os.path.join(pics, f))])
                lbl = np.atleast_1d(np.loadtxt(
                    os.path.join(train_root, 'id_%d' % k, 'labels.txt')))
                self.assertEqual(n, 2)
                self.assertEqual(len(lbl), 2)


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    unittest.main(verbosity=2)
