"""The freeze manifest (docs/test-protocol.md, section 1): what is frozen, with a SHA-256 for every file.

`python -m evaluation.freeze` writes the manifest. `verify` compares it with what a run is about to use and
raises FreezeError with every difference. The prediction and scoring stages call it BEFORE the one-time test run is
marked as used, so a wrong model, gate, rule file, definition, threshold, metadata file, code file or package
version stops the run and costs nothing.

    python -m evaluation.freeze --spec weights/single-resnet18-baseline-none.json \\
        --metadata <HAM10000_metadata.csv> --mel-threshold 0.418356 --out results/derm32_rehearsal/manifest.json

The manifest is written on the machine that will do the run, because package versions are part of it. Writing one
approves nothing: the test split also needs the project lead's APPROVAL.json (evaluation/guard.py).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata as pkg
from pathlib import Path

from evaluation.guard import O2_DEFINITION, ROOT, SPLITS, sha256_file

SCHEMA = 1
CODE_DIRS = ("evaluation", "perception", "reasoning")
PACKAGES = ("torch", "torchvision", "pillow", "numpy", "pandas")  # anything that can change pixels or outputs


class FreezeError(RuntimeError):
    """Something about to be used is not what was frozen."""


def code_files(root: Path = ROOT) -> dict[str, str]:
    files = [p for d in CODE_DIRS for p in sorted((root / d).rglob("*.py"))]
    files += [root / "evaluation" / "baselines.json"]
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in files if p.is_file()}


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = pkg.version(name)
        except pkg.PackageNotFoundError:
            out[name] = None
    return out


def read_spec(spec_path: Path) -> tuple[dict, dict[str, Path]]:
    """The raw spec and the files it names. Nothing is loaded; missing files are reported by the caller."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    base = Path(spec_path).parent
    where = lambda p: Path(p) if Path(p).is_absolute() else base / p
    files = {f"checkpoint:{m['name']}": where(m["checkpoint"]) for m in spec.get("members", [])}
    if spec.get("ood"):
        files["gate"] = where(spec["ood"])
    return spec, files


def git(*args: str, root: Path = ROOT) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def current(spec: Path, rules: Path, definition: Path, metadata: Path, splits: Path, mel_threshold: float) -> dict:
    """The state a run would use now, in manifest form. Raises FreezeError if a file is missing."""
    raw, model_files = read_spec(spec)
    problems = []
    if "gate" not in model_files:
        problems.append("the spec has no out-of-scope gate ('ood')")
    if not raw.get("members"):
        problems.append("the spec has no model")
    paths = {"spec": spec, **model_files, "rules": rules, "o2_definition": definition, "metadata": metadata,
             "splits": splits}
    problems += [f"{role} is missing: {p}" for role, p in paths.items() if not Path(p).is_file()]
    if problems:
        raise FreezeError("Cannot freeze:\n- " + "\n- ".join(problems))
    rule_spec = json.loads(Path(rules).read_text(encoding="utf-8"))
    return {
        "settings": {
            "model_version": raw["model_version"], "tta": raw["tta"],
            "temperatures": {m["name"]: m["temperature"] for m in raw["members"]},
            "ensemble_temperature": raw["ensemble_temperature"], "mel_threshold": mel_threshold,
            "rules_version": rule_spec["version"],
            "o2_primary": json.loads(Path(definition).read_text(encoding="utf-8"))["primary"]},
        "files": {role: {"name": Path(p).name, "sha256": sha256_file(Path(p))} for role, p in paths.items()},
        "code_files": code_files(),
        "packages": package_versions()}


def differences(frozen: dict, now: dict) -> list[str]:
    """Every way `now` differs from the manifest. An empty or incomplete manifest differs everywhere."""
    out = []
    if frozen.get("schema") != SCHEMA:
        out.append(f"manifest schema is {frozen.get('schema')!r}, expected {SCHEMA}")
    for section in ("settings", "packages", "code_files"):
        a, b = frozen.get(section) or {}, now[section]
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                shown = "" if section == "code_files" else f": frozen {a.get(key)!r}, now {b.get(key)!r}"
                out.append(f"{section[:-1].replace('_', ' ')} {key} differs{shown}")
    a, b = frozen.get("files") or {}, now["files"]
    for role in sorted(set(a) | set(b)):
        frozen_hash, now_hash = (a.get(role) or {}).get("sha256"), (b.get(role) or {}).get("sha256")
        if frozen_hash != now_hash:
            out.append(f"{role} file differs: frozen {str(frozen_hash)[:12]}, now {str(now_hash)[:12]}")
    return out


def verify(manifest: Path, *, spec: Path, rules: Path, definition: Path, metadata: Path, mel_threshold: float,
           splits: Path | None = None) -> dict:
    """Return the manifest if everything about to be used is exactly what was frozen; otherwise raise FreezeError."""
    if not Path(manifest).is_file():
        raise FreezeError(f"no freeze manifest at {manifest}")
    try:
        frozen = json.loads(Path(manifest).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FreezeError(f"{manifest} is not valid JSON: {e}") from e
    problems = differences(frozen, current(spec, rules, definition, metadata, splits or SPLITS, mel_threshold))
    if problems:
        raise FreezeError("Not the frozen configuration:\n- " + "\n- ".join(problems))
    return frozen


def main(argv=None) -> int:
    from reasoning.fuzzy import ACTIVE_RULES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--mel-threshold", type=float, required=True, help="frozen O1 operating point from validation")
    ap.add_argument("--rules", type=Path, default=ACTIVE_RULES)
    ap.add_argument("--definition", type=Path, default=O2_DEFINITION)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-dirty", action="store_true", help="rehearsals only: freeze uncommitted code")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists: a manifest is never overwritten")
    dirty = git("status", "--porcelain")
    if dirty is None and not a.allow_dirty:
        raise SystemExit("not a git checkout: the frozen commit cannot be recorded (--allow-dirty for a rehearsal)")
    if dirty and not a.allow_dirty:
        raise SystemExit("uncommitted changes: commit and tag first (--allow-dirty for a rehearsal)")
    record = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git": {"commit": git("rev-parse", "HEAD"), "tag": git("describe", "--tags", "--exact-match"),
                      "clean": dirty == ""}}
    record |= current(a.spec, a.rules, a.definition, a.metadata, SPLITS, a.mel_threshold)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote {a.out} (SHA-256 {sha256_file(a.out)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
