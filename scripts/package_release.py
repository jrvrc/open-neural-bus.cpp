#!/usr/bin/env python3
"""Build a clean release archive (no model weights) for open-neural-bus.cpp."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path


def find_one(build_dir: Path, exact: list[str], globs: list[str], label: str) -> Path:
    for rel in exact:
        candidate = build_dir / rel
        if candidate.is_file():
            return candidate
    for pattern in globs:
        matches = sorted(p for p in build_dir.rglob(pattern) if p.is_file())
        if matches:
            return matches[0]
    raise FileNotFoundError(f"cannot find {label} under {build_dir}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--out-dir", default="dist")
    args = parser.parse_args(argv)

    repo = Path(__file__).resolve().parents[1]
    build_dir = Path(args.build_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = args.platform.startswith("windows")
    exe = ".exe" if windows else ""
    version = args.version[1:] if args.version.startswith("v") else args.version
    root_name = f"open-neural-bus-cpp-v{version}-{args.platform}"
    stage = out_dir / root_name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    cli = find_one(
        build_dir,
        [f"onb-cli{exe}", f"Release/onb-cli{exe}", f"bin/Release/onb-cli{exe}"],
        [f"onb-cli{exe}"],
        "onb-cli",
    )
    server = find_one(
        build_dir,
        [f"onb-server{exe}", f"Release/onb-server{exe}", f"bin/Release/onb-server{exe}"],
        [f"onb-server{exe}"],
        "onb-server",
    )
    if windows:
        lib_globs = ["onb.lib", "libonb.lib", "onb.dll", "libonb.dll"]
    else:
        lib_globs = ["libonb.a", "libonb.dylib", "libonb.so*"]
    lib = find_one(build_dir, [], lib_globs, "libonb")
    shutil.copy2(cli, stage / cli.name)
    shutil.copy2(server, stage / server.name)
    shutil.copy2(lib, stage / lib.name)

    include_dst = stage / "include" / "onb"
    include_dst.mkdir(parents=True)
    headers = sorted((repo / "include" / "onb").glob("*.hpp"))
    if not headers:
        raise FileNotFoundError("no include/onb/*.hpp headers found")
    for header in headers:
        shutil.copy2(header, include_dst / header.name)

    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md", "README.md"):
        shutil.copy2(repo / name, stage / name)

    files = sorted(p for p in stage.rglob("*") if p.is_file())
    forbidden = {".gguf", ".safetensors", ".bin", ".pt"}
    bad = [p for p in files if p.suffix.lower() in forbidden]
    if bad:
        raise RuntimeError(f"refusing to package weight/data files: {bad}")

    checksum_lines = []
    for path in files:
        rel = path.relative_to(stage).as_posix()
        checksum_lines.append(f"{sha256_file(path)}  {rel}")
    (stage / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    if windows:
        archive = out_dir / f"{root_name}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    zf.write(path, arcname=f"{root_name}/{path.relative_to(stage).as_posix()}")
    else:
        archive = out_dir / f"{root_name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(stage, arcname=root_name)
    print(archive)
    return 0


if __name__ == "__main__":
    sys.exit(main())
