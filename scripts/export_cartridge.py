#!/usr/bin/env python3
"""Build an ONB cartridge directory from a PEFT LoRA[> L_fork] adapter.

The helper:
  1. filters PEFT safetensors keys so only layers > --l-fork remain (pure stdlib);
  2. calls upstream llama.cpp's convert_lora_to_gguf.py to produce adapter.gguf;
  3. copies probe.bin / optional cvec.gguf / optional GBNF and writes manifest.json
     with SHA256 checksums.

No torch/transformers import happens in this script. The conversion step itself
runs upstream convert_lora_to_gguf.py, which requires its own Python deps
(torch, transformers, gguf-py) in the environment used for export.

Example:
  python3 scripts/export_cartridge.py \
    --peft-dir ./my_peft_lora --base-config ./Qwen2.5-1.5B-Instruct-config \
    --out-dir ./cartridges/my_cart --name my_cart --role verifier \
    --base-model Qwen/Qwen2.5-1.5B-Instruct --l-fork 20 \
    --probe-layers 12,20 --probe-bin ./probe.bin --prefill-mode on \
    --gbnf ./order.gbnf --license Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def read_safetensors(path: Path):
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"invalid safetensors file: {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError(f"invalid safetensors header length: {path}")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    payload = raw[header_end:]
    return header, payload


def write_safetensors(path: Path, header: dict, payload: bytes) -> None:
    new_header: dict = {}
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    new_payload = bytearray()
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        chunk = payload[start:end]
        new_start = len(new_payload)
        new_payload += chunk
        new_header[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [new_start, len(new_payload)],
        }
    header_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) % 8:
        header_bytes += b" " * (8 - (len(header_bytes) % 8))
    out = bytearray(struct.pack("<Q", len(header_bytes)))
    out += header_bytes
    out += new_payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def filter_peft_safetensors(peft_dir: Path, dst_dir: Path, l_fork: int) -> tuple[int, int]:
    src = peft_dir / "adapter_model.safetensors"
    if not src.exists():
        raise SystemExit(f"missing PEFT safetensors: {src}")
    header, payload = read_safetensors(src)
    kept_header: dict = {}
    if "__metadata__" in header:
        kept_header["__metadata__"] = header["__metadata__"]
    dropped = 0
    kept = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        m = LAYER_RE.search(name)
        if m and int(m.group(1)) <= l_fork:
            dropped += 1
            continue
        kept_header[name] = info
        kept += 1
    if kept == 0:
        raise SystemExit(f"no LoRA tensors left above l_fork={l_fork} in {src}")
    write_safetensors(dst_dir / "adapter_model.safetensors", kept_header, payload)
    cfg = peft_dir / "adapter_config.json"
    if cfg.exists():
        shutil.copy2(cfg, dst_dir / "adapter_config.json")
    else:
        raise SystemExit(f"missing PEFT config: {cfg}")
    return kept, dropped


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peft-dir", type=Path, help="PEFT LoRA directory (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("--base-config", type=Path, help="HF base model directory with config.json/tokenizer (for convert_lora_to_gguf.py --base)")
    ap.add_argument("--adapter-gguf", type=Path, help="already-converted adapter GGUF to copy instead of converting")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--l-fork", required=True, type=int)
    ap.add_argument("--probe-layers", default="", help="comma-separated 0-based llama.cpp layer indices, e.g. 12,20")
    ap.add_argument("--probe-bin", type=Path)
    ap.add_argument("--cvec-gguf", type=Path)
    ap.add_argument("--gbnf", type=Path)
    ap.add_argument("--prefill-mode", choices=["alora", "two_pass_off", "on"], default="on")
    ap.add_argument("--license", default="Apache-2.0")
    ap.add_argument("--outtype", default="auto", choices=["f32", "f16", "bf16", "q8_0", "auto"])
    ap.add_argument("--llama-cpp-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "third_party" / "llama.cpp")
    ap.add_argument("--cvec-scale", type=float)
    ap.add_argument("--cvec-layer-start", type=int)
    ap.add_argument("--cvec-layer-end", type=int)
    args = ap.parse_args()

    if args.peft_dir and args.adapter_gguf:
        raise SystemExit("use either --peft-dir or --adapter-gguf, not both")
    if not args.peft_dir and not args.adapter_gguf:
        raise SystemExit("one of --peft-dir or --adapter-gguf is required")

    probe_layers = [int(x.strip()) for x in args.probe_layers.split(",") if x.strip()]
    if args.probe_bin and not probe_layers:
        raise SystemExit("--probe-layers is required with --probe-bin")
    if any(x < 0 for x in probe_layers):
        raise SystemExit("--probe-layers entries must be >= 0")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    if args.adapter_gguf:
        dst = args.out_dir / "adapter.gguf"
        shutil.copy2(args.adapter_gguf, dst)
        files["adapter_gguf"] = "adapter.gguf"
    else:
        convert = args.llama_cpp_dir / "convert_lora_to_gguf.py"
        if not convert.exists():
            raise SystemExit(f"upstream converter not found: {convert} "
                             "(run git submodule update --init --recursive)")
        with tempfile.TemporaryDirectory(prefix="onb_peft_filter_") as tmp:
            tmp_dir = Path(tmp)
            kept, dropped = filter_peft_safetensors(args.peft_dir, tmp_dir, args.l_fork)
            print(f"PEFT filter: kept {kept} tensors, dropped {dropped} tensors in layers <= {args.l_fork}")
            out_gguf = args.out_dir / "adapter.gguf"
            cmd = [sys.executable, str(convert), str(tmp_dir),
                   "--outfile", str(out_gguf), "--outtype", args.outtype]
            if args.base_config:
                cmd += ["--base", str(args.base_config)]
            print("running:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        files["adapter_gguf"] = "adapter.gguf"

    if args.probe_bin:
        shutil.copy2(args.probe_bin, args.out_dir / "probe.bin")
        files["probe_bin"] = "probe.bin"

    if args.cvec_gguf:
        shutil.copy2(args.cvec_gguf, args.out_dir / "cvec.gguf")
        files["cvec_gguf"] = "cvec.gguf"

    if args.gbnf:
        shutil.copy2(args.gbnf, args.out_dir / "grammar.gbnf")
        files["gbnf_path"] = "grammar.gbnf"

    manifest = {
        "onb_spec_version": "ONB-0.1.0",
        "name": args.name,
        "role": args.role,
        "base_model": args.base_model,
        "l_fork": args.l_fork,
        "probe_layers": probe_layers,
        "prefill_mode": args.prefill_mode,
        "license": args.license,
    }
    manifest.update(files)
    if args.cvec_scale is not None:
        manifest["cvec_scale"] = args.cvec_scale
    if args.cvec_layer_start is not None:
        manifest["cvec_layer_start"] = args.cvec_layer_start
    if args.cvec_layer_end is not None:
        manifest["cvec_layer_end"] = args.cvec_layer_end

    sha_map = {path: sha256_file(args.out_dir / path) for path in files.values()}
    manifest["sha256"] = sha_map

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {args.out_dir / 'manifest.json'}")
    for path, digest in sha_map.items():
        print(f"  {path}: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
