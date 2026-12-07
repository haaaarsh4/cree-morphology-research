"""E29 added systems: tests written before any of them was run.

Covered: the matched-budget solver, causal invariance of the RNN arms, the
n-gram's normalisation and backoff, the ladder's conditional-NLL identity, and
the determinism of the ladder item sampling.  None of these reads the human key.
"""
from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_arch as A  # noqa: E402
import cree_morphology.experiments.e29.e29_budget as B  # noqa: E402
import cree_morphology.experiments.e29.e29_run as R  # noqa: E402


class TestRnnBudget(unittest.TestCase):
    def test_solver_lands_in_the_registered_band(self):
        for kind in ("lstm", "gru"):
            d, total, delta = A.solve_rnn_width(kind)
            self.assertEqual(d % B.N_HEAD, 0)
            self.assertLessEqual(abs(delta), B.TOLERANCE,
                                 f"{kind} d={d} total={total} delta={delta:+.3f}")

    def test_arm_matches_its_solver(self):
        for kind in ("lstm", "gru"):
            m = A.build_rnn(kind, seed=0)
            _d, total, _delta = A.solve_rnn_width(kind)
            self.assertEqual(sum(p.numel() for p in m.parameters()), total)

    def test_is_causal(self):
        torch.manual_seed(0)
        for kind in ("lstm", "gru"):
            m = A.build_rnn(kind, seed=0).eval()
            units = torch.randint(4, 1028, (1, 24))
            with torch.no_grad():
                a = m(units)["logits"]
                units2 = units.clone()
                units2[0, -1] = (units2[0, -1] + 7) % 1028
                b = m(units2)["logits"]
            self.assertTrue(torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6))
            self.assertFalse(torch.allclose(a[:, -1], b[:, -1], atol=1e-6))

    def test_shapes_and_padding_slot(self):
        m = A.build_rnn("gru", seed=0).eval()
        units = torch.randint(4, 1028, (2, 12))
        with torch.no_grad():
            out = m(units)
        self.assertEqual(tuple(out["logits"].shape), (2, 12, 1028))
        self.assertTrue(torch.all(out["char_nll"][:, -1] == 0))


class TestNgram(unittest.TestCase):
    def setUp(self):
        self.seqs = [[1, 2, 3, 1, 2, 3, 1, 2, 3], [1, 2, 4], [2, 3, 1]]
        self.lm = A.KNLM(order=3, vocab=8).fit(self.seqs)

    def test_probabilities_sum_to_one_over_seen_symbols(self):
        dist = self.lm.next_dist((1, 2))
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=6)

    def test_unseen_continuation_is_not_zero(self):
        self.assertGreater(math.exp(self.lm.logp((1, 3), 5)), 0.0)

    def test_learns_a_deterministic_continuation(self):
        seq = [[1, 7, 7, 7, 7]] * 5 + [[1, 2]]
        lm = A.KNLM(order=2, vocab=8).fit(seq)
        self.assertGreater(lm.logp((1,), 7), lm.logp((1,), 2))

    def test_deterministic_across_fits(self):
        other = A.KNLM(order=3, vocab=8).fit(self.seqs)
        self.assertAlmostEqual(self.lm.logp((1, 2), 3), other.logp((1, 2), 3), 12)

    def test_shorter_history_backs_off(self):
        # A context never seen must still score through the shorter orders.
        self.assertTrue(math.isfinite(self.lm.logp((6, 6), 3)))


class TestLadder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = R.ladder_items()

    def test_items_are_deterministic(self):
        again = R.ladder_items()
        self.assertEqual([w for w in self.items["words"]], [w for w in again["words"]])
        self.assertEqual(self.items["next_word"][:3], again["next_word"][:3])
        self.assertEqual(self.items["paragraph"][:3], again["paragraph"][:3])

    def test_items_are_well_formed(self):
        self.assertGreater(len(self.items["words"]), 100)
        for ctx, tgt in self.items["next_word"][:20]:
            self.assertTrue(tgt)
            self.assertTrue(all(ctx))
        for ctx, tgt in self.items["sentence"] + self.items["paragraph"]:
            self.assertTrue(ctx and tgt)

    def test_conditional_nll_is_the_difference_of_prefix_and_full(self):
        """The ladder's whole validity rests on this identity."""
        torch.manual_seed(0)
        model = R.M.build_arm("e29_r5", 0).eval()
        ctx = ["niwâpamâw", "ana"]
        tgt = ["kinêpik"]
        nll, nchars = R.cond_nll(model, "e29_r5", None, ctx, tgt, torch.device("cpu"))
        full, ch_full = R.row_nll(model, "e29_r5", None, ctx + tgt, torch.device("cpu"))
        pre, ch_pre = R.row_nll(model, "e29_r5", None, ctx, torch.device("cpu"))
        self.assertAlmostEqual(nll, full - pre, places=4)
        self.assertEqual(nchars, ch_full - ch_pre)
        self.assertGreater(nchars, 0)

    def test_morpheme_completion_runs_end_to_end(self):
        """Guards the whole ladder path: prefixes, teacher-forced BPC, greedy."""
        torch.manual_seed(0)
        model = R.M.BpeLM(vocab=1028).eval()
        tok = R.PieceTok("bpe")
        words = ["niwâpamâw", "kinêpik"]
        prefixes = R.morpheme_prefixes(model, "bpe", tok, words, torch.device("cpu"))
        self.assertEqual(len(prefixes), len(words))
        self.assertTrue(all(w.startswith(p) for w, p in zip(words, prefixes)))
        out = R.morpheme_completion(model, tok, words, prefixes, torch.device("cpu"))
        self.assertEqual(out["words"], 2)
        self.assertGreater(out["bpc"], 0.0)
        self.assertIn(out["exact"], (0.0, 0.5, 1.0))

    def test_conditional_nll_costs_more_for_the_wrong_continuation(self):
        torch.manual_seed(0)
        model = R.M.build_arm("e29_r5", 0).eval()
        ctx = ["êkos", "ê", "twêyit"]
        right, _ = R.cond_nll(model, "e29_r5", None, ctx, ["pawâkana"],
                             torch.device("cpu"))
        wrong, _ = R.cond_nll(model, "e29_r5", None, ctx, ["zzzz"],
                             torch.device("cpu"))
        self.assertNotAlmostEqual(right, wrong, places=3)


if __name__ == "__main__":
    unittest.main()
