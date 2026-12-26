#!/usr/bin/env python3
"""Export a tiny ONB probe.bin (v1) from a linear probe's weight vector.

Format (little-endian):
  magic[4] = b"ONBP"
  uint32 version = 1
  uint32 hidden_size
  float32 weights[hidden_size]
  float32 bias
  float32 threshold

Example:
  python3 scripts/export_probe_bin.py \
      --weights probe_weights.npy --bias 0.12 --threshold 0.50 --out probe.bin
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

MAGIC = b"ONBP"
VERSION = 1


def load_weights(path: Path) -> list[float]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            raise ValueError("JSON weights must be a flat list of numbers")
        return [float(x) for x in data]
    try:
        import numpy as np  # optional; only needed for .npy inputs
    except ImportError as exc:
        raise SystemExit(
            "NumPy is required to read .npy weights (or pass --weights weights.json)"
        ) from exc
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    return [float(x) for x in arr.tolist()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, type=Path, help=".npy or .json flat weight vector")
    ap.add_argument("--bias", required=True, type=float)
    ap.add_argument("--threshold", required=True, type=float)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hidden-size", type=int, default=0,
                    help="optional assertion against inferred hidden_size")
    args = ap.parse_args()

    weights = load_weights(args.weights)
    if not weights:
        raise SystemExit("weights must be non-empty")
    if args.hidden_size and len(weights) != args.hidden_size:
        raise SystemExit(
            f"weights length {len(weights)} != --hidden-size {args.hidden_size}"
        )

    header = MAGIC + struct.pack("<II", VERSION, len(weights))
    out = bytearray(header)
    out += struct.pack(f"<{len(weights)}f", *weights)
    out += struct.pack("<ff", args.bias, args.threshold)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bytes(out))
    digest = hashlib.sha256(out).hexdigest()
    print(f"wrote {args.out} ({len(out)} bytes, hidden_size={len(weights)})")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
