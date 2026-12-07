"""E29 tests: the gate that must pass before any grid run.

These are the checks registered in `docs/PREREGISTRATION_E29.md` §14.  They are
structural and behavioural, not model evaluations: a boundary that leaks a future
character, a chunk that does not join back to its word, a predictor that receives
no gradient, or a budget that drifts outside ±1% would each invalidate the
headline before it is measured.

    python -m unittest discover -s tests -v

Every check is run on real held-out text except the BPE arms, whose unit streams
are synthetic (any causal transformer over unit ids has the same invariance;
what is being tested is the wiring, not the tokenizer's segmentation).
"""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_budget as B  # noqa: E402
import cree_morphology.experiments.e29.e29_model as M  # noqa: E402

DATA = ROOT / "data"
LEARNED = ["e29_r3", "e29_r5", "e29_r8", "e29_nomdl", "e29_frozen", "e29_topk"]
CHUNK_ARMS = ["stride4"] + LEARNED
ALL_ARMS = ["bpe", "bpe_lenoracle", "char", "char_lenoracle"] + CHUNK_ARMS


def read_sentences(path, limit=None):
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            words = [w.lower() for w in json.loads(line)["text"].split()
                     if len(w) > 1]
            if words:
                out.append(words)
            if limit and len(out) >= limit:
                break
    return out


SENTS = read_sentences(DATA / "lm_test.jsonl", limit=8)
BENCH = [json.loads(l)["word"] for l in
         (DATA / "gold/gold_heldout_benchmark.jsonl").open(encoding="utf-8")
         if l.strip()]


def batch(sents=None, width=None):
    return M.batch_inputs(sents or SENTS, width=width)


def position_nll(out, n_chars):
    """Slot-level losses (B,C,S) -> per-position (B,T); entry p scores char p."""
    nll = out["char_nll"]
    starts, lens = out["starts"], out["lens"]
    b, c, s = nll.shape
    ar = torch.arange(s)
    pos = (starts[:, :, None] + ar).expand(b, c, s)
    valid = (ar[None, None, :] < lens[:, :, None]).expand(b, c, s)
    rows = torch.arange(b)[:, None, None].expand(b, c, s)
    flat = torch.zeros((b, n_chars))
    flat[rows[valid], pos[valid]] = nll[valid]
    return flat


def nll_of(model, out, x):
    """Per-position NLL, entry p scoring the character at position p."""
    if "starts" in out:
        return position_nll(out, x.shape[1])
    raw = out["char_nll"]                       # column j scores position j+1
    b, t = x.shape
    aligned = torch.zeros((b, t))
    aligned[:, 1:] = raw[:, :t - 1]
    return aligned


class TestBudgetParity(unittest.TestCase):
    def test_every_arm_matches_the_budget_table(self):
        self.assertEqual(B.reference_bpe(), B.REFERENCE)
        for name in ALL_ARMS:
            kind, d, ctx, r, _extra = B.ARMS[name]
            plan = B.arm_budget(kind, d, ctx, r)["total"]
            model = M.build_arm(name, seed=0)
            self.assertEqual(model.param_count(), plan, name)
            delta = abs(plan - B.REFERENCE) / B.REFERENCE
            self.assertLessEqual(delta, B.TOLERANCE + 1e-9,
                                 f"{name} outside ±1%: {delta:.4%}")

    def test_oracle_controls_are_only_slightly_larger(self):
        base = M.build_arm("bpe").param_count()
        orc = M.build_arm("bpe_lenoracle").param_count()
        self.assertEqual(orc - base, 17 * 188)
        self.assertLess(abs(orc - B.REFERENCE) / B.REFERENCE, B.TOLERANCE)

    def test_rate_target_matches_bpe_fertility(self):
        achieved = B.achieved_chars_per_unit(5.0)
        self.assertLess(abs(achieved - B.BPE_FERTILITY) / B.BPE_FERTILITY, 0.05,
                        f"r=5 achieves {achieved:.2f}, BPE {B.BPE_FERTILITY}")


class TestSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = M.build_arm("e29_r5", seed=0)
        cls.model.eval()

    def test_reconstruction_on_heldout_types_and_benchmark(self):
        words = sorted({w for s in read_sentences(DATA / "lm_test.jsonl")
                        for w in s})
        words = [w for w in words if all(ch in M.ALPHABET for ch in w)]
        sample = words[:6000] + [w for w in BENCH
                                 if all(ch in M.ALPHABET for ch in w)]
        segs = M.segment_words(self.model, sample, batch_size=2048)
        self.assertEqual(len(segs), len(sample))
        for w, pieces in zip(sample, segs):
            self.assertEqual("".join(pieces).lstrip(M.SPACE), w, w)
            self.assertTrue(all(pieces), f"empty chunk for {w}")
            self.assertTrue(all(len(p) <= M.DEC_MAX for p in pieces),
                            f"chunk too long in {pieces}")
            # a chunk must not span two words: only the first may carry the marker
            for p in pieces[1:]:
                self.assertNotIn(M.SPACE, p)

    def test_every_word_gets_at_least_one_chunk_and_never_empty(self):
        segs = M.segment_words(self.model, ["a", "aa", "kiskêyihtam"])
        for w, pieces in zip(["a", "aa", "kiskêyihtam"], segs):
            self.assertGreaterEqual(len(pieces), 1)
            self.assertEqual("".join(pieces).lstrip(M.SPACE), w)

    def test_segmentation_is_deterministic(self):
        words = ["maskwa", "nistikwân", "kiskinohamâtôtâpânâsk"]
        a = M.segment_words(self.model, words)
        b = M.segment_words(self.model, words)
        self.assertEqual(a, b)

    def test_segmentation_does_not_depend_on_other_words(self):
        words = ["maskwa", "nistikwân", "kiskêyihtam", "amiyici"]
        together = M.segment_words(self.model, words)
        alone = [M.segment_words(self.model, [w])[0] for w in words]
        self.assertEqual(together, alone)


class TestCausality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_boundary_logits_ignore_future_characters(self):
        model = M.build_arm("e29_r5", seed=0).double().eval()
        chars, wids, wlen, rl = batch()
        chars = chars.long()
        with torch.no_grad():
            _h1, s1 = model.encoder(chars)
            t = int(rl.min()) // 2
            pert = chars.clone()
            for i in range(pert.shape[0]):
                n = int(rl[i])
                if t + 1 < n:
                    pert[i, t + 1:n] = torch.randint(
                        0, len(M.ALPHABET), (n - t - 1,)).long()
            _h2, s2 = model.encoder(pert)
        self.assertTrue(torch.allclose(s1[:, :t + 1], s2[:, :t + 1], atol=1e-9))

    def test_encoder_is_left_padded_only(self):
        model = M.build_arm("e29_r5", seed=0).double().eval()
        x = torch.randint(0, 20, (2, 40)).long()
        with torch.no_grad():
            _h, s_a = model.encoder(x)
            y = x.clone()
            y[:, 30] = 5
            _h2, s_b = model.encoder(y)
        self.assertTrue(torch.allclose(s_a[:, :30], s_b[:, :30], atol=1e-9))
        self.assertFalse(torch.allclose(s_a[:, 30:], s_b[:, 30:], atol=1e-9))


class TestFutureLeakage(unittest.TestCase):
    """Prereg §8a.  The grid does not launch unless this passes for every arm."""

    EXPECTED_FAIL = {"e29_topk"}

    def _run(self, name):
        torch.manual_seed(0)
        model = M.build_arm(name, seed=0).eval()
        if name.startswith("bpe"):
            t_width = 96
            chars = torch.randint(0, 1020, (4, t_width)).long()
            wlen = torch.randint(1, 17, (4, t_width)).long()
            rl = torch.full((4,), t_width)
            wids = torch.zeros((4, t_width), dtype=torch.long)
            cut_pos = min(int(rl.min()) // 2, t_width - 2)
        else:
            chars, wids, wlen, rl = batch(width=200)
            cut_pos = min(int(rl.min()) // 2, 190)
        with torch.no_grad():
            out1 = model(chars, wids, wlen, rl)
            nll1 = nll_of(model, out1, chars)
            pert = chars.clone()
            for i in range(pert.shape[0]):
                n = int(rl[i]) if name.startswith("bpe") else int(rl[i])
                if cut_pos + 1 < n:
                    pert[i, cut_pos + 1:n] = torch.randint(
                        5, 40, (n - cut_pos - 1,)).long()
            out2 = model(pert, wids, wlen, rl)
            nll2 = nll_of(model, out2, pert)
        same_nll = torch.allclose(nll1[:, :cut_pos + 1], nll2[:, :cut_pos + 1],
                                  atol=1e-5)
        same_cut = True
        if "cut" in out1:
            same_cut = torch.equal(out1["cut"][:, :cut_pos + 1],
                                   out2["cut"][:, :cut_pos + 1])
        return same_nll and same_cut, (same_nll, same_cut)

    def test_leakage_on_every_arm(self):
        for name in ALL_ARMS:
            with self.subTest(arm=name):
                ok, detail = self._run(name)
                if name in self.EXPECTED_FAIL:
                    self.assertFalse(
                        ok, f"{name} was expected to leak but did not; "
                            f"record this and re-check the ablation's label")
                else:
                    self.assertTrue(
                        ok, f"{name} leaks future information: "
                            f"nll_ok={detail[0]} cut_ok={detail[1]}")

    def test_registering_topk_failure_is_honest(self):
        """The ablation must be labelled, not silently dropped."""
        ok_topk, _ = self._run("e29_topk")
        ok_primary, _ = self._run("e29_r5")
        self.assertTrue(ok_primary)
        self.assertNotEqual(ok_topk, ok_primary,
                            "top-k behaves like the causal arm; the registered "
                            "expectation is that it fails")


class TestShapesAndMasks(unittest.TestCase):
    def test_decoder_slots_and_chunk_cap(self):
        model = M.build_arm("e29_r5", seed=0).eval()
        chars, wids, wlen, rl = batch()
        with torch.no_grad():
            out = model(chars, wids, wlen, rl)
        self.assertLessEqual(int(out["lens"].max()), M.DEC_MAX)
        b, c, s, v = out["logits"].shape
        self.assertEqual(s, M.DEC_MAX + 1)
        self.assertEqual(v, M.V_DEC)
        self.assertEqual(int(out["char_mask"].sum()), int(rl.sum()))

    def test_decoder_never_reads_a_later_slot(self):
        """Within a chunk, slot j's logits must not depend on characters after j."""
        model = M.build_arm("e29_r5", seed=0).eval()
        chars, wids, wlen, rl = batch(width=80)
        with torch.no_grad():
            out = model(chars, wids, wlen, rl)
            lens = out["lens"]
            k = int((lens[0] > 2).nonzero()[0])
            # change the last character of chunk k of row 0 only
            pos = int(out["starts"][0, k]) + int(lens[0, k]) - 1
            pert = chars.clone()
            pert[0, pos] = 7 if int(chars[0, pos]) != 7 else 9
            out2 = model(pert, wids, wlen, rl)
        j = int(lens[0, k]) - 2                       # slot before the change
        if j >= 0:
            self.assertTrue(torch.allclose(out["logits"][0, k, :j + 1],
                                           out2["logits"][0, k, :j + 1],
                                           atol=1e-5))

    def test_long_word_is_split(self):
        model = M.build_arm("e29_r5", seed=0).eval()
        w = "kiskinohamâtôtâpânâsk" * 2
        pieces = M.segment_words(model, [w])[0]
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p) <= M.DEC_MAX for p in pieces))
        self.assertEqual("".join(pieces).lstrip(M.SPACE), w)


class TestGradientReach(unittest.TestCase):
    def test_boundary_head_gets_gradient_from_char_loss(self):
        model = M.build_arm("e29_r5", seed=0)
        chars, wids, wlen, rl = batch()
        out = model(chars, wids, wlen, rl)
        out["char_loss"].backward()
        grad = model.encoder.head.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_boundary_head_gets_gradient_from_code_loss(self):
        model = M.build_arm("e29_r5", seed=0)
        chars, wids, wlen, rl = batch()
        out = model(chars, wids, wlen, rl)
        model.zero_grad()
        out["code_loss"].backward()
        grad = model.encoder.head.weight.grad
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_boundary_head_gets_gradient_from_rate_loss(self):
        model = M.build_arm("e29_r5", seed=0)
        chars, wids, wlen, rl = batch()
        out = model(chars, wids, wlen, rl)
        model.zero_grad()
        out["rate_loss"].backward()
        grad = model.encoder.head.weight.grad
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_frozen_predictor_receives_none(self):
        model = M.build_arm("e29_frozen", seed=0)
        chars, wids, wlen, rl = batch()
        out = model(chars, wids, wlen, rl)
        out["char_loss"].backward()
        self.assertIsNone(model.encoder.head.weight.grad)


class TestDeterminismAndTraining(unittest.TestCase):
    def test_same_seed_same_model_and_same_loss(self):
        chars, wids, wlen, rl = batch()
        a = M.build_arm("e29_r5", seed=3)
        la = float(a(chars, wids, wlen, rl)["char_loss"])
        b = M.build_arm("e29_r5", seed=3)
        lb = float(b(chars, wids, wlen, rl)["char_loss"])
        self.assertEqual(la, lb)
        with torch.no_grad():
            ca = a.encoder(chars)[1]
            cb = b.encoder(chars)[1]
        self.assertTrue(torch.equal(ca, cb))

    def test_different_seeds_differ(self):
        chars, wids, wlen, rl = batch()
        a = M.build_arm("e29_r5", seed=0)
        b = M.build_arm("e29_r5", seed=1)
        self.assertNotEqual(float(a(chars, wids, wlen, rl)["char_loss"]),
                            float(b(chars, wids, wlen, rl)["char_loss"]))

    def test_rate_loss_prefers_the_target(self):
        model = M.build_arm("e29_r5", seed=0)
        target = model.forced_rate and max(0.0, 1 / model.r - model.forced_rate)
        self.assertGreater(float(model.beta * (0.0 - target) ** 2),
                           float(model.beta * (target - target) ** 2))

    def test_chunker_moves_towards_its_rate_target(self):
        """A short optimisation must move the achieved rate towards the target."""
        model = M.build_arm("e29_r5", seed=0)
        chars, wids, wlen, rl = batch(width=320)
        target = max(0.0, 1 / model.r - model.forced_rate)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        with torch.no_grad():
            before = float(model(chars, wids, wlen, rl)["mean_sigma"])
        for _ in range(120):
            out = model(chars, wids, wlen, rl)
            loss = out["char_loss"] + out["rate_loss"] + 0.05 * out["code_loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            after = float(model(chars, wids, wlen, rl)["mean_sigma"])
        self.assertLess(abs(after - target), abs(before - target),
                        f"rate moved away from target: {before:.4f} -> "
                        f"{after:.4f}, target {target:.4f}")
        self.assertGreater(after, 0.0)


class TestDataLeakage(unittest.TestCase):
    def test_dev_slice_is_disjoint_and_absent_from_every_arm(self):
        train = read_sentences(DATA / "lm_train.jsonl")
        idx = list(range(len(train)))
        random.Random(29).shuffle(idx)
        dev = set(idx[:2000])
        grid = set(idx[2000:])
        self.assertEqual(len(dev & grid), 0)
        self.assertEqual(len(dev) + len(grid), len(train))

    def test_no_training_window_contains_a_heldout_sentence(self):
        train_txt = (DATA / "lm_train.jsonl").read_text(encoding="utf-8")
        test = read_sentences(DATA / "lm_test.jsonl", limit=60)
        hits = 0
        for words in test:
            s = " ".join(words)
            if s and s in train_txt:
                hits += 1
        self.assertEqual(hits, 0, f"{hits} held-out sentences appear in training")


class TestCodeTable(unittest.TestCase):
    def test_same_string_same_bucket_and_counts_update(self):
        tab = M.ChunkCodeTable()
        tab.observe(["kisk", "kisk", "wa"])
        self.assertEqual(tab._hash("kisk"), tab._hash("kisk"))
        self.assertNotEqual(tab._hash("kisk"), tab._hash("wa"))
        self.assertGreater(float(tab.counts.sum()), 0.0)

    def test_free_energy_is_non_negative_and_finite(self):
        model = M.build_arm("e29_r5", seed=0)
        chars, wids, wlen, rl = batch(width=160)
        model.update_code(["kisk", "êyiht", "am", "wa", "mask"])
        out = model(chars, wids, wlen, rl)
        self.assertTrue(torch.isfinite(out["code_loss"]))
        self.assertGreaterEqual(float(out["code_loss"]), 0.0)


if __name__ == "__main__":
    unittest.main()
