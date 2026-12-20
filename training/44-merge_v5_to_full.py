#!/usr/bin/env python3
"""Build the standalone OmniGene-4 SFT v5 BF16 checkpoint, without training.

    python training/44-merge_v5_to_full.py --fetch --output ./v5-fixed
    python training/44-merge_v5_to_full.py --base ./export --adapter ./adapter --output ./v5-fixed

Use Python 3.11+, PyTorch, safetensors, NumPy and (for --fetch) huggingface_hub.
The immutable template in v5_merge_inputs.json contains the trained v5 embedding
but none of the adapter updates. Its 235 targets were checked against Gemma.
A model from a moving branch or an already-merged directory is never used.
Weights are streamed one shard at a time. The output is only renamed into
place after all shards pass verification. No credentials or upload are needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import torch
from safetensors import safe_open

INDEX = "model.safetensors.index.json"
EMBED = "model.language_model.embed_tokens.weight"
RANK = 64
ALPHA = 128
N_TARGETS = 235
PATTERN = re.compile(r"(.+)\.lora_([AB])(?:\.(default))?\.weight")
PIN = "38c290b41bdb4c1a0c279e98453bf8823f00623d1509c6b55b542d82be31a92e"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    raw = Path(__file__).with_name("v5_merge_inputs.json").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == PIN, "Input manifest changed")
    return json.loads(raw)


def resolve(folder, spec, fetch):
    if fetch:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(
            repo_id=spec["repo"], revision=spec["revision"], token=False,
            allow_patterns=list(spec["sha256"]), max_workers=4, local_dir=str(folder),
        ))
    for name, digest in spec["sha256"].items():
        path = folder / name
        require(path.is_file(), f"Missing {path}")
        # Check 5 GB weight files during the sequential copy below.
        if not name.endswith(".safetensors"):
            require(sha(path) == digest, f"Unexpected input {path}")
    return folder


def expected_targets(config):
    layers = config["text_config"]["layer_types"]
    require(len(layers) == 30, "Expected 30 decoder layers")
    required = set()
    for i, kind in enumerate(layers):
        names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "router.proj"]
        if kind != "full_attention":
            names.append("self_attn.v_proj")
        required.update(f"model.language_model.layers.{i}.{name}.weight" for name in names)
    require(len(required) == N_TARGETS, "Unexpected v5 architecture")
    return required


def pair_adapter(state, required):
    """Pair each PEFT A/B tensor once, retaining an explicit adapter name."""
    pairs = {}
    names = set()
    for key, value in state.items():
        match = PATTERN.fullmatch(key)
        require(match is not None, f"Unexpected LoRA key {key}")
        prefix, side, adapter_name = match.groups()
        weight = prefix + ".weight"
        names.add(adapter_name)
        require(weight in required, f"Unknown adapter target {weight}")
        pair = pairs.setdefault(weight, {})
        require(side not in pair, f"Duplicate {side} for {weight}")
        require(isinstance(value, torch.Tensor) and value.ndim == 2 and value.is_floating_point(),
                f"Invalid matrix {key}")
        require(value.size(0 if side == "A" else 1) == RANK, f"Invalid rank for {key}")
        require(torch.isfinite(value).all().item() and torch.count_nonzero(value).item(),
                f"Non-finite or empty matrix {key}")
        pair[side] = value
    require(len(names) == 1, "Missing or mixed adapter names")
    require(set(pairs) == required, f"Missing targets {sorted(required - set(pairs))[:4]}")
    for key, pair in pairs.items():
        require(set(pair) == {"A", "B"}, f"Incomplete LoRA pair {key}")
    return pairs


def raw_bytes(tensor):
    return memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().reshape(-1))


@torch.no_grad()
def merge_weight(w, pair, device):
    a = pair["A"].to(device=device, dtype=torch.float32)
    b = pair["B"].to(device=device, dtype=torch.float32)
    require(w.dtype == torch.bfloat16 and w.shape == (b.shape[0], a.shape[1]),
            "Adapter and BF16 target shapes do not agree")
    updated = torch.addmm(w.to(device=device, dtype=torch.float32), b, a,
                          alpha=ALPHA / RANK).to(torch.bfloat16).cpu()
    require(torch.isfinite(updated).all().item(), "Non-finite merged weight")
    changed = torch.count_nonzero(updated != w).item()
    require(changed > 0, "LoRA produces no change after rounding")
    return updated, changed


def stream_copy(src, dst, count, source_hash, output_hash):
    while count:
        chunk = src.read(min(16 << 20, count))
        require(chunk, "Truncated shard")
        source_hash.update(chunk)
        output_hash.update(chunk)
        dst.write(chunk)
        count -= len(chunk)


def patch_shard(src, dst, digest, indexed, pairs, embedding, device):
    # Keep the exact safetensors header, offsets and all non-target bytes.
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    touched = {}
    with src.open("rb") as source, dst.open("xb") as output:
        length, = struct.unpack("<Q", source.read(8))
        require(0 < length < 100_000_000, "Invalid safetensors header length")
        header = json.loads(source.read(length))
        start = 8 + length
        source.seek(0)
        with safe_open(str(src), framework="pt", device="cpu") as original:
            require(set(original.keys()) == indexed, f"Index differs from {src.name}")
            if EMBED in indexed:
                require(torch.equal(original.get_tensor(EMBED), embedding),
                        "Template embedding differs from the saved v5 embedding")
            for key in sorted(indexed & pairs.keys(), key=lambda k: header[k]["data_offsets"][0]):
                lo, hi = header[key]["data_offsets"]
                updated, count = merge_weight(original.get_tensor(key), pairs[key], device)
                data = raw_bytes(updated)
                require(len(data) == hi - lo and source.tell() <= start + lo,
                        f"Invalid byte range for {key}")
                stream_copy(source, output, start + lo - source.tell(), old_hash, new_hash)
                old_hash.update(source.read(hi - lo))
                output.write(data)
                new_hash.update(data)
                touched[key] = {"changed": count, "sha256": hashlib.sha256(data).hexdigest()}
            stream_copy(source, output, src.stat().st_size - source.tell(), old_hash, new_hash)
        require(old_hash.hexdigest() == digest, f"Wrong source or already merged: {src}")
    require(sha(dst) == new_hash.hexdigest(), f"Failed file readback: {dst}")
    with safe_open(str(dst), framework="pt", device="cpu") as saved:
        require(set(saved.keys()) == indexed, f"Saved index mismatch: {dst}")
        for key, item in touched.items():
            require(hashlib.sha256(raw_bytes(saved.get_tensor(key))).hexdigest() == item["sha256"],
                    f"Failed tensor readback: {key}")
    return touched, new_hash.hexdigest()


def build(base, adapter, output, device, fetch=False):
    require(not output.exists(), f"Output must be a new directory: {output}")
    require(torch.device(device).type in {"cuda", "cpu"}, "Use a CUDA device or CPU")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    spec = inputs()
    base = resolve(base, spec["template"], fetch)
    adapter = resolve(adapter, spec["adapter"], fetch)
    cfg = json.loads((base / "config.json").read_text())
    index = json.loads((base / INDEX).read_text())["weight_map"]
    required = expected_targets(cfg)
    shas = spec["template"]["sha256"]
    files = sorted(set(index.values()))
    require(len(index) == 1013 and required <= index.keys() and EMBED in index, "Incomplete index")
    require(set(files) == {f for f in shas if f.endswith(".safetensors")}, "Wrong shard list")
    def load(name):
        return torch.load(adapter / name, map_location="cpu", weights_only=True, mmap=True)
    pairs = pair_adapter(load("lora_weights.pt"), required)
    embedding = load("embedding_weights.pt").to(torch.bfloat16)
    require(tuple(embedding.shape) == (290172, 2816), "Invalid v5 embedding shape")
    require(cfg["text_config"]["vocab_size"] == embedding.size(0), "Vocabulary mismatch")
    require(cfg["tie_word_embeddings"], "Expected tied embeddings")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"template": spec["template"]["revision"], "adapter": spec["adapter"]["revision"],
              "rank": RANK, "alpha": ALPHA, "input_keys": 2 * len(pairs),
              "tensors": len(index), "targets": {}, "files": {}}
    print(f"Verified {len(pairs)} adapter pairs on {device}", flush=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".v5-") as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        for name, digest in shas.items():
            if name in files:
                continue
            source = adapter if name in spec["adapter"]["sha256"] else base
            shutil.copyfile(source / name, stage / name)
            require(sha(stage / name) == digest, f"Unexpected metadata: {name}")
            report["files"][name] = digest
        for name in files:
            keys = {k for k, f in index.items() if f == name}
            changes, digest = patch_shard(base / name, stage / name, shas[name],
                                          keys, pairs, embedding, device)
            report["targets"].update(changes)
            report["files"][name] = digest
            print(name, len(changes), digest, flush=True)
        require(set(report["targets"]) == required, "Not all adapter pairs were applied")
        require(set(report["files"]) == set(shas), "Output file set mismatch")
        (stage / "merge_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf8", newline="\n")
        require(not output.exists(), "Output appeared while merging")
        stage.rename(output)
    print("Verified 470 adapter tensors, 235 targets and 11 shards.", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("export"), help="Pinned v5 template directory")
    parser.add_argument("--adapter", type=Path, default=Path("adapter"))
    parser.add_argument("--output", type=Path, default=Path("OmniGene-4-SFT-v5-merged"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fetch", action="store_true", help="Fetch the pinned public inputs")
    build(**vars(parser.parse_args()))
