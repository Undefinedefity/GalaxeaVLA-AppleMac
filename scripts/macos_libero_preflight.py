"""Validate the local macOS LIBERO checkout and manually downloaded G0.5 bundle."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
HF_REPO = "https://huggingface.co/OpenGalaxea/G05"
PROCESSOR_FILES = (
    "config.json",
    "configuration.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _download_url(path: str) -> str:
    return f"{HF_REPO}/resolve/main/{path}?download=true"


def print_download_handoff(root: Path) -> None:
    downloads = (
        ("g05-libero/model.pt", root / "checkpoints/g05-libero/model.pt"),
        ("g05-libero/.hydra/config.yaml", root / "checkpoints/g05-libero/.hydra/config.yaml"),
        ("g05-libero/dataset_stats.json", root / "checkpoints/g05-libero/dataset_stats.json"),
        ("action_tokenizer.pt", root / "checkpoints/action_tokenizer.pt"),
        *tuple(
            (
                f"qwen3_5_2b_base_processor/{name}",
                root / "checkpoints/qwen3_5_2b_base_processor" / name,
            )
            for name in PROCESSOR_FILES
        ),
    )
    print("\nOfficial G0.5 manual download handoff (no token is read or stored):")
    print(f"Repository: {HF_REPO}/tree/main")
    for remote, local in downloads:
        print(f"  {_download_url(remote)}")
        print(f"    -> {local}")


def _require_file(path: Path, minimum_size: int = 1) -> list[str]:
    if not path.is_file():
        return [f"missing: {path}"]
    size = path.stat().st_size
    if size < minimum_size:
        return [f"too small ({size} bytes, expected >= {minimum_size}): {path}"]
    print(f"  OK {size:>14,d} bytes  {path}")
    return []


def _validate_mapping(path: Path, loader) -> list[str]:
    try:
        value = loader(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"cannot parse {path}: {exc}"]
    if not isinstance(value, dict) or not value:
        return [f"expected a non-empty mapping in {path}"]
    return []


def _ensure_link(link: Path, target: Path) -> list[str]:
    expected = os.path.relpath(target, start=link.parent)
    if link.is_symlink():
        if os.readlink(link) == expected:
            return []
        link.unlink()
    elif link.exists():
        return [f"sidecar path exists and is not a symlink: {link}"]
    link.symlink_to(expected, target_is_directory=target.is_dir())
    return []


def validate_model_bundle(root: Path, ckpt_path: Path) -> list[str]:
    errors: list[str] = []
    default_bundle = root / "checkpoints/g05-libero"
    bundle = ckpt_path.resolve().parent
    config_path = bundle / ".hydra/config.yaml"
    stats_path = bundle / "dataset_stats.json"
    global_action_tokenizer = root / "checkpoints/action_tokenizer.pt"
    global_processor = root / "checkpoints/qwen3_5_2b_base_processor"

    print("Checking model bundle:")
    errors += _require_file(ckpt_path, 1024 * 1024 * 1024)
    errors += _require_file(config_path, 100)
    errors += _require_file(stats_path, 10)

    if bundle == default_bundle.resolve():
        errors += _require_file(global_action_tokenizer, 1024 * 1024)
        for name in PROCESSOR_FILES:
            errors += _require_file(global_processor / name)
        if not errors:
            errors += _ensure_link(bundle / "action_tokenizer.pt", global_action_tokenizer)
            errors += _ensure_link(bundle / "hf_processor", global_processor)
    else:
        errors += _require_file(bundle / "action_tokenizer.pt", 1024 * 1024)
        for name in PROCESSOR_FILES:
            errors += _require_file(bundle / "hf_processor" / name)

    if config_path.is_file():
        errors += _validate_mapping(config_path, yaml.safe_load)
    if stats_path.is_file():
        errors += _validate_mapping(stats_path, json.loads)
    for directory in (global_processor, bundle / "hf_processor"):
        if directory.is_dir():
            for name in PROCESSOR_FILES:
                path = directory / name
                if path.is_file() and path.suffix == ".json":
                    errors += _validate_mapping(path, json.loads)
            break
    return errors


def validate_runtime(root: Path) -> list[str]:
    errors: list[str] = []
    if sys.platform != "darwin":
        errors.append(f"macOS is required, found sys.platform={sys.platform}")

    try:
        import torch
    except Exception as exc:
        return errors + [f"cannot import torch: {exc}"]
    if not torch.backends.mps.is_available():
        errors.append("torch.backends.mps.is_available() is false")
    else:
        probe = torch.ones(4, device="mps", dtype=torch.float16)
        if float(probe.sum().cpu()) != 4.0:
            errors.append("MPS tensor probe returned an unexpected value")
        torch.mps.synchronize()
        print(f"MPS probe passed with torch {torch.__version__}")

    libero_root = root / "third_party/LIBERO"
    git_dir = libero_root / ".git"
    if not git_dir.exists():
        errors.append(f"pinned LIBERO checkout is missing: {libero_root}")
    else:
        head = subprocess.run(
            ["git", "-C", str(libero_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if head != LIBERO_COMMIT:
            errors.append(f"LIBERO HEAD is {head}, expected {LIBERO_COMMIT}")
        else:
            print(f"LIBERO commit verified: {head}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt_path", type=Path, default=Path("checkpoints/g05-libero/model.pt")
    )
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--print-downloads", action="store_true")
    args = parser.parse_args()

    root = _project_root()
    ckpt_path = args.ckpt_path if args.ckpt_path.is_absolute() else root / args.ckpt_path
    if args.print_downloads:
        print_download_handoff(root)

    errors = [] if args.skip_runtime else validate_runtime(root)
    errors += validate_model_bundle(root, ckpt_path)
    if errors:
        print_download_handoff(root)
        print("\nPreflight failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2
    print("macOS LIBERO preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
