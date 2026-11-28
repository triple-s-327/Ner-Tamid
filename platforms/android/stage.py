"""Stage a self-contained buildozer project: platform files + isa_core (+ llama-server binaries) in one folder.

    python platforms/android/stage.py [OUT] [--bins DIR]   # DIR holds libllama_server_cpu.so / _vk.so
    cd OUT && buildozer android debug
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FILES = ("main.py", "service.py", "droid.py", "isa.kv", "buildozer.spec", "seed_task.yaml")
BINS = ("libllama_server_cpu.so", "libllama_server_vk.so")


YAML_VERSION = "6.0.3"   # = pyproject PyYAML pin


def vendor_yaml(dest: Path) -> None:
    """PyYAML has no Android wheel and p4a installs pure-Python deps as binary wheels only, so ship
    PyYAML's pure-Python package (MIT) with the app: .py files only, no libyaml extension
    (yaml/__init__ falls back to the pure loader when cyaml cannot import)."""
    import yaml
    if yaml.__version__ != YAML_VERSION:
        sys.exit(f"PyYAML {yaml.__version__} installed; staging needs {YAML_VERSION} (pip install PyYAML=={YAML_VERSION})")
    src = Path(yaml.__file__).parent
    (dest / "yaml").mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.py")):
        shutil.copy2(f, dest / "yaml" / f.name)


def stage(out: Path, bins: Path | None = None) -> Path:
    if out.exists():
        # keep buildozer's caches (.buildozer, bin) between builds; replace sources only
        for name in FILES + ("recipes", "isa_core", "libs", "yaml"):
            p = out / name
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(HERE / name, out / name)
    shutil.copytree(REPO / "isa_core", out / "isa_core",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    vendor_yaml(out)
    if not (out / "isa_core" / "data" / "integrity.json").exists():
        sys.exit("integrity.json missing: run `python -m isa_core manifest` first")
    if bins is not None:
        dest = out / "libs" / "arm64-v8a"
        dest.mkdir(parents=True, exist_ok=True)
        for b in BINS:
            src = Path(bins) / b
            if not src.exists():
                sys.exit(f"missing binary: {src}")
            shutil.copy2(src, dest / b)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(REPO / "build" / "android"))
    ap.add_argument("--bins", help="folder with the NDK-built llama-server binaries")
    a = ap.parse_args()
    print(f"staged: {stage(Path(a.out), Path(a.bins) if a.bins else None)}")
