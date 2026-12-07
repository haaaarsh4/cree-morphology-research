"""Tests for the E30 runner: tokenizer round-trip, weighted boundary F1, arms."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e30.e30_run as E  # noqa: E402

WORDS = ["tahkipan", "nipâw", "kiskêyim", "mâci", "ôma"]


class PayloadTest(unittest.TestCase):
    def test_every_arm_maps_to_a_file(self):
        for arm, path in E.PAYLOADS.items():
            self.assertTrue(str(path).endswith(".json"), arm)

    def test_token_arms_and_chunk_arms_are_disjoint(self):
        self.assertFalse(set(E.TOKEN_ARMS) & set(E.CHUNK_ARMS))
        self.assertEqual(set(E.E30_ARMS), set(E.TOKEN_ARMS) | set(E.CHUNK_ARMS))

    def test_primary_and_secondary_are_known(self):
        for a in E.PRIMARY + E.SECONDARY:
            self.assertIn(a, E.E30_ARMS)


class TokenizerTest(unittest.TestCase):
    def _tok(self, name):
        path = E.PAYLOADS[name]
        if not path.exists():
            self.skipTest(f"{path.name} not built yet")
        return E.E30Tok(name)

    def test_vocab_is_1028_and_unique(self):
        for arm in ("bpe", "unigram", "morfessor"):
            tok = self._tok(arm)
            self.assertEqual(len(tok.vocab), 1028, arm)
            self.assertEqual(len(set(tok.vocab)), 1028, arm)

    def test_pieces_reconstruct_the_word(self):
        for arm in ("bpe", "unigram", "morfessor"):
            tok = self._tok(arm)
            for w in WORDS:
                self.assertEqual("".join(tok.pieces(w)), w, (arm, w))

    def test_encode_word_covers_every_character(self):
        for arm in ("bpe", "unigram", "morfessor"):
            tok = self._tok(arm)
            ids, chars = tok.encode_word("tahkipan")
            self.assertEqual(sum(chars), len("tahkipan") + 1)

    def test_encode_has_bos_space_eos(self):
        tok = self._tok("bpe")
        ids, _chars = tok.encode(["tahkipan"])
        self.assertEqual(ids[0], tok.index["<s>"])
        self.assertEqual(ids[1], tok.index["▁"])
        self.assertEqual(ids[-1], tok.index["</s>"])

    def test_samds_payload_round_trips_when_present(self):
        tok = self._tok("samds")
        for w in WORDS:
            self.assertEqual("".join(tok.pieces(w)), w)


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        # gold: "tahk|ipan" -> one boundary at 4
        self.gold = {"tahkipan": "tahk|ipan"}
        self.weights = {"tahkipan": 10}

    def test_perfect_segmentation(self):
        r = E.boundary_f1_weighted({"tahkipan": ["tahk", "ipan"]},
                                   self.gold, self.weights)
        self.assertEqual(r["f1"], 1.0)
        self.assertEqual(r["token_f1"], 1.0)
        self.assertEqual(r["precision"], 1.0)

    def test_missing_boundary(self):
        r = E.boundary_f1_weighted({"tahkipan": ["tahkipan"]},
                                   self.gold, self.weights)
        self.assertEqual(r["f1"], 0.0)
        self.assertEqual(r["token_f1"], 0.0)
        self.assertEqual(r["recall"], 0.0)

    def test_weighting_changes_token_f1(self):
        # The frequent word is wrong and the rare word is right: a token-weighted
        # F1 must punish that more than the type-level F1 does.
        gold = {"tahkipan": "tahk|ipan", "nipâw": "nip|âw"}
        seg = {"tahkipan": ["tahkipan"], "nipâw": ["nip", "âw"]}
        weights = {"tahkipan": 10, "nipâw": 1}
        r = E.boundary_f1_weighted(seg, gold, weights)
        self.assertAlmostEqual(r["f1"], 0.6667, places=3)
        self.assertAlmostEqual(r["token_f1"], 0.1667, places=3)
        self.assertLess(r["token_f1"], r["f1"])

    def test_unweighted_equals_weighted_when_weights_equal(self):
        seg = {"tahkipan": ["tahk", "i", "pan"]}
        gold = {"tahkipan": "tahk|ipan"}
        a = E.boundary_f1_weighted(seg, gold, {"tahkipan": 1})
        self.assertEqual(a["f1"], a["token_f1"])


class ArmTest(unittest.TestCase):
    def test_build_returns_bpe_lm_and_tokenizer_for_payload_arms(self):
        if not E.PAYLOADS["bpe"].exists():
            self.skipTest("bpe payload missing")
        model, tok = E.build("bpe", 0)
        self.assertIsNotNone(tok)
        self.assertEqual(model.head.out_features, 1028)

    def test_unknown_arm_is_rejected(self):
        with self.assertRaises(SystemExit):
            E.build("nope", 0)


if __name__ == "__main__":
    unittest.main()
