"""Run with python training/test_merge_v5.py. No downloads or CUDA required."""
from pathlib import Path
import importlib.util
import tempfile
import unittest

import torch
from safetensors.torch import save_file, load_file

spec = importlib.util.spec_from_file_location("merge_v5", Path(__file__).with_name("44-merge_v5_to_full.py"))
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.key = "example.weight"
        self.a = "example.lora_A.default.weight"
        self.b = "example.lora_B.default.weight"
        self.state = {self.a: torch.ones(64, 4), self.b: torch.ones(3, 64) / 64}
        self.pairs = merge.pair_adapter(self.state, {self.key})

    def test_named_and_bare(self):
        bare = {k.replace(".default", ""): v for k, v in self.state.items()}
        for state in [self.state, bare]:
            w = torch.arange(12).view(3, 4).bfloat16()
            pair = merge.pair_adapter(state, {self.key})[self.key]
            v, n = merge.merge_weight(w, pair, "cpu")
            self.assertTrue(torch.equal(v, (w.float() + 2).bfloat16()))
            self.assertEqual(n, 12)

    def test_bad_pairs(self):
        for state in [
            {}, {self.a: self.state[self.a]},
            {**self.state, self.a.replace(".default", ""): self.state[self.a]},
            {self.a: self.state[self.a], self.b.replace(".default", ""): self.state[self.b]},
            {**self.state, self.b: torch.zeros(3, 64)},
            {**self.state, self.b: torch.full((3, 64), float("nan"))},
            {**self.state, self.a: torch.ones(32, 4)},
            {**self.state, "unknown": torch.ones(1, 64)},
        ]:
            with self.subTest(keys=tuple(state)), self.assertRaises(ValueError):
                merge.pair_adapter(state, {self.key})
        with self.assertRaises(ValueError):
            merge.pair_adapter(self.state, {self.key, "missing.weight"})

    def test_shape_and_rounding(self):
        for w in [torch.ones(4, 3).bfloat16(), torch.full((3, 4), 1e28).bfloat16()]:
            with self.assertRaises(ValueError):
                merge.merge_weight(w, self.pairs[self.key], "cpu")

    def test_file_roundtrip_and_repeated_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, repeat = [Path(tmp) / name for name in ("base", "merged", "second")]
            before = {self.key: torch.zeros(3, 4).bfloat16(),
                      "other": torch.tensor([0.1, -2.0]), merge.EMBED: torch.ones(2, 4).bfloat16()}
            save_file(before, src, metadata={"format": "pt"})
            digest = merge.sha(src)
            args = (digest, set(before), self.pairs, before[merge.EMBED], "cpu")
            changes, sha = merge.patch_shard(src, dst, *args)
            tensors = load_file(dst)
            self.assertEqual(sha, merge.sha(dst))
            self.assertEqual(changes[self.key]["changed"], 12)
            self.assertTrue(torch.equal(tensors[self.key], torch.full((3, 4), 2).bfloat16()))
            for name in [merge.EMBED, "other"]:
                self.assertTrue(torch.equal(tensors[name], before[name]))
            with self.assertRaisesRegex(ValueError, "already merged"):
                merge.patch_shard(dst, repeat, *args)
            self.assertEqual(merge.sha(src), digest)

    def test_existing_directory_and_pins(self):
        self.assertEqual(merge.inputs()["template"]["revision"],
                         "6cae274079dd715be35d40e9b0da1328bc4c5d27")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "new directory"):
                merge.build(None, None, Path(tmp), "cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
