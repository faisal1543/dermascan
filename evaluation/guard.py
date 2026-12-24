"""Seal on the test split (DERM-32, Ground rule 2).

Every stage that could touch test images, labels or predictions goes through `split_rows` or
`check_test_authorised`. For the test split these refuse to run unless ALL of the following hold, and they check
this before any file holding test rows is opened:

1. docs/test-protocol.md's status line (the first line starting "**Status:") says APPROVED; the draft says DRAFT.
2. results/test_run/APPROVAL.json exists and names who approved (project lead), the date, and the SHA-256 of the
   protocol, the freeze manifest and the O2 definition file; every hash matches the file on disk.
3. The O2 definition file's status is APPROVED (a proposed counting rule cannot be used on test).
4. The caller passes the exact confirmation phrase (CONFIRM_PHRASE), so the test run cannot be started by accident.
5. The stage has not run before: a marker file is created atomically, and a second run is refused (run once).

The validation split needs none of this. Rows from any other split are dropped while the file is streamed, so
test labels are never held in memory during a validation run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits" / "splits.csv"
PROTOCOL = ROOT / "docs" / "test-protocol.md"
O2_DEFINITION = ROOT / "evaluation" / "o2_definition.json"
TEST_RUN = ROOT / "results" / "test_run"
APPROVAL = TEST_RUN / "APPROVAL.json"
MANIFEST = TEST_RUN / "manifest.json"
CONFIRM_PHRASE = "I am running the sealed DermaScan test set once, under the approved protocol"
SPLIT_NAMES = ("val", "test")
APPROVAL_KEYS = ("approved_by", "role", "date", "protocol_sha256", "manifest_sha256", "o2_definition_sha256")


class SealedTestError(PermissionError):
    """Raised when something tries to use the test split without a recorded approval."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protocol_status(text: str) -> str | None:
    """The word after '**Status:' on the FIRST line that starts with it (the document's status line).
    Text elsewhere, such as instructions that quote '**Status: APPROVED', does not count."""
    m = re.search(r"^\*\*Status:\s*([A-Z]+)", text, re.M)
    return m.group(1) if m else None


def check_test_authorised(confirm: str | None, *, protocol: Path = PROTOCOL, approval: Path = APPROVAL,
                          manifest: Path = MANIFEST, o2_definition: Path = O2_DEFINITION) -> dict:
    """Return the approval record, or raise SealedTestError listing every unmet condition."""
    problems = []
    if confirm != CONFIRM_PHRASE:
        problems.append("the confirmation phrase was not given (see evaluation.guard.CONFIRM_PHRASE)")
    if not protocol.exists():
        problems.append(f"{protocol} is missing")
    elif protocol_status(protocol.read_text(encoding="utf-8")) != "APPROVED":
        problems.append(f"{protocol.name} is not marked '**Status: APPROVED' on its status line")
    if not o2_definition.exists():
        problems.append(f"{o2_definition} is missing")
    elif json.loads(o2_definition.read_text()).get("status") != "APPROVED":
        problems.append(f"{o2_definition.name} status is not APPROVED (a proposed O2 definition cannot be used on test)")
    record = {}
    if not approval.exists():
        problems.append(f"no approval record at {approval}")
    else:
        record = json.loads(approval.read_text())
        missing = [k for k in APPROVAL_KEYS if not record.get(k)]
        if missing:
            problems.append(f"approval record lacks {missing}")
        if str(record.get("role", "")).strip().lower() != "project lead":
            problems.append("approval role must be 'project lead'")
        for key, path in (("protocol_sha256", protocol), ("manifest_sha256", manifest),
                          ("o2_definition_sha256", o2_definition)):
            if not path.exists():
                problems.append(f"{path} is missing")
            elif record.get(key) and record[key] != sha256_file(path):
                problems.append(f"{path.name} changed after approval ({key} does not match)")
    if problems:
        raise SealedTestError("Refusing to use the sealed test split:\n- " + "\n- ".join(problems))
    return record


def claim_run(out_dir: Path, stage: str) -> Path:
    """Create out_dir/<stage>.STARTED atomically; refuse if it already exists (the test split is run once)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f"{stage}.STARTED"
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise SealedTestError(f"{stage} has already run on the test split ({marker}); a second run is refused. "
                              "Protocol section 2, step 9: document the defect and ask for approval.") from e
    with os.fdopen(fd, "w") as f:
        f.write(datetime.now(timezone.utc).isoformat() + "\n")
    return marker


def split_rows(split: str, splits: Path = SPLITS, confirm: str | None = None, **paths) -> list[dict]:
    """image_id, lesion_id and dx of one split. For 'test', the seal is checked before splits.csv is opened."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
    if split == "test":
        check_test_authorised(confirm, **paths)
    rows = []
    with open(splits, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:  # other splits are dropped as the file is streamed
                rows.append({"image_id": r["image_id"], "lesion_id": r["lesion_id"], "dx": r["dx"]})
    if not rows:
        raise ValueError(f"no rows for split {split!r} in {splits}")
    return rows
