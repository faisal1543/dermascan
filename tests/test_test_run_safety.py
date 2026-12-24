"""Audit finding N1: nothing wrong may use up the one-time test run, and no failed run may look successful.

Everything here is made up: a tiny split file whose "test" rows are generated pictures, a stand-in model and a
temporary run folder. No real split file, image or label is read.
"""
import functools
import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import perception.ensemble as ensemble
from evaluation import freeze, guard, predict, score
from evaluation.guard import CONFIRM_PHRASE, SealedTestError, sha256_file
from reasoning.fuzzy import CLASSES, RULES_V1

T = 0.418356


def picture(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (40, 50, 3), dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


class StandInPredictor:
    """Deterministic C1 from the image bytes. `broken` images raise; `gate` False leaves out the gate's score."""
    broken: set = set()
    gate = True
    fail_always = False

    def __init__(self, spec, device=None):
        self.model_version = spec["model_version"]

    def c1(self, data, image_sha256=None):
        if self.fail_always or data in self.broken:
            raise RuntimeError("stand-in failure")
        w = np.random.default_rng(len(data) + data[-20]).random(len(CLASSES)) + 0.05
        p = w / w.sum()
        return {"probs": dict(zip(CLASSES, map(float, p))), "p_malignant": float(p[0] + p[1] + p[4]), "entropy": 0.5,
                "in_distribution": True, "ood_score": 1.0 if self.gate else None, "ood_reason": None,
                "model_version": self.model_version}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A complete, approved, made-up project. `lab.predict(**changes)` runs the real command line on it."""
    monkeypatch.setattr(ensemble, "EnsemblePredictor", StandInPredictor)
    monkeypatch.setattr(StandInPredictor, "broken", set())
    monkeypatch.setattr(StandInPredictor, "gate", True)
    monkeypatch.setattr(StandInPredictor, "fail_always", False)

    class Lab:
        root = tmp_path
        run_dir = tmp_path / "results" / "test_run"

    lab = Lab()
    rows = [(f"SYN_{i:03d}", f"L{i // 2}", CLASSES[(i // 2) % 7], "test") for i in range(28)]
    rows += [("SYNV_1", "LV", "nv", "val")]
    lab.ids = [r[0] for r in rows if r[3] == "test"]
    splits = tmp_path / "splits.csv"
    pd.DataFrame(rows, columns=["image_id", "lesion_id", "dx", "split"]).to_csv(splits, index=False)
    lab.part1, lab.part2 = tmp_path / "images" / "part_1", tmp_path / "images" / "part_2"
    for k, i in enumerate(lab.ids):
        folder = lab.part1 if k < 14 else lab.part2
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{i}.jpg").write_bytes(picture(k))
    lab.metadata = tmp_path / "meta.csv"
    pd.DataFrame([(i, "L", "mel", 30 + k, ["male", "female"][k % 2], "back") for k, i in enumerate(lab.ids)],
                 columns=["image_id", "lesion_id", "dx", "age", "sex", "localization"]).to_csv(lab.metadata, index=False)
    (tmp_path / "model.pt").write_bytes(b"weights")
    (tmp_path / "gate.npz").write_bytes(b"gate")
    lab.spec = tmp_path / "spec.json"
    lab.spec.write_text(json.dumps({
        "model_version": "frozen-model", "tta": "none", "ensemble_temperature": 1.0, "ood": "gate.npz",
        "ood_sha256": sha256_file(tmp_path / "gate.npz"),  # required once the served path pins its gate (PR #40)
        "members": [{"name": "m", "checkpoint": "model.pt", "temperature": 1.4}]}))
    lab.definition = tmp_path / "o2.json"
    lab.definition.write_text(guard.O2_DEFINITION.read_text())

    protocol = tmp_path / "test-protocol.md"
    protocol.write_text("# Protocol\n\n**Status: APPROVED.**\n")
    manifest, approval = lab.run_dir / "manifest.json", lab.run_dir / "APPROVAL.json"
    lab.manifest = manifest
    seal = {"protocol": protocol, "approval": approval, "manifest": manifest, "o2_definition": lab.definition}
    authorised = functools.partial(guard.check_test_authorised, **seal)
    for module in (predict, score):
        monkeypatch.setattr(module, "TEST_RUN", lab.run_dir)
        monkeypatch.setattr(module, "MANIFEST", manifest)
        monkeypatch.setattr(module, "check_test_authorised", authorised)
        monkeypatch.setattr(module, "split_rows",
                            lambda split, _=None, confirm=None, **kw: guard.split_rows(split, splits, confirm, **seal))
    monkeypatch.setattr(freeze, "SPLITS", splits)
    monkeypatch.setattr(score, "N_BOOT", 30)

    def approve():
        approval.write_text(json.dumps({
            "approved_by": "a made-up lead", "role": "project lead", "date": "2027-01-04",
            "protocol_sha256": sha256_file(protocol), "manifest_sha256": sha256_file(manifest),
            "o2_definition_sha256": sha256_file(lab.definition)}))

    base = {"--split": "test", "--spec": lab.spec, "--images": [lab.part1, lab.part2], "--metadata": lab.metadata,
            "--mel-threshold": T, "--definition": lab.definition, "--out": lab.run_dir, "--confirm": CONFIRM_PHRASE}

    def argv(options):
        out = []
        for k, v in options.items():
            if v is not None:
                out += [k, *map(str, v if isinstance(v, list) else [v])]
        return out

    lab.approve = approve
    lab.predict = lambda **ch: predict.main(argv(base | {"--" + k.replace("_", "-"): v for k, v in ch.items()}))
    score_base = {k: v for k, v in base.items() if k != "--images"} | {
        "--predictions": lab.run_dir / "test_outcomes.csv"}
    lab.score = lambda **ch: score.main(argv(score_base | {"--" + k.replace("_", "-"): v for k, v in ch.items()}))
    lab.spent = lambda stage="predict": (lab.run_dir / f"{stage}.STARTED").exists()
    freeze.main(argv({"--spec": lab.spec, "--metadata": lab.metadata, "--mel-threshold": T,
                      "--definition": lab.definition, "--out": manifest}) + ["--allow-dirty"])
    approve()
    return lab


# --- a correct run ----------------------------------------------------------------------------------------

def test_correct_run_succeeds_once_and_only_once(lab):
    assert lab.predict() == 0 and lab.spent()
    record = json.loads((lab.run_dir / "test_predict_run.json").read_text())
    assert record["finished"] and record["images"] == 28 and record["failures"] == 0
    assert not (lab.run_dir / "test_outcomes.partial.csv").exists()
    with pytest.raises(SealedTestError, match="already run"):
        lab.predict()


def test_the_parent_of_both_image_folders_works_too(lab):
    assert lab.predict(images=lab.root / "images") == 0


# --- everything that can be wrong stops before the run is used ---------------------------------------------

def swap(path, data=b"something else"):
    path.write_bytes(data)


MISTAKES = {
    "typo in the metadata path": lambda lab: {"metadata": lab.root / "no_such.csv"},
    "typo in the image folder": lambda lab: {"images": lab.root / "no_such"},
    "only one of the two image folders": lambda lab: {"images": lab.part1},
    "wrong image folder": lambda lab: {"images": lab.root / "results"},
    "old rule file": lambda lab: {"rules": RULES_V1},
    "hand-typed threshold": lambda lab: {"mel_threshold": 0.05},
    "wrong confirmation": lambda lab: {"confirm": "yes"},
    "no confirmation": lambda lab: {"confirm": None},
    "wrong output folder": lambda lab: {"out": lab.root / "elsewhere"},
    "missing model": lambda lab: (lab.root / "model.pt").unlink() or {},
    "swapped model": lambda lab: swap(lab.root / "model.pt") or {},
    "missing gate": lambda lab: (lab.root / "gate.npz").unlink() or {},
    "swapped gate": lambda lab: swap(lab.root / "gate.npz") or {},
    "changed metadata": lambda lab: lab.metadata.write_text(lab.metadata.read_text().replace("back", "face")) and {},
}


@pytest.mark.parametrize("mistake", MISTAKES)
def test_a_mistake_costs_nothing(lab, mistake):
    changes = MISTAKES[mistake](lab)
    with pytest.raises((SystemExit, SealedTestError, freeze.FreezeError, predict.PreflightError)):
        lab.predict(**changes)
    assert not lab.spent()
    assert not list(lab.run_dir.glob("test_outcomes*"))


def test_another_model_is_refused(lab):
    other = lab.root / "other.json"
    other.write_text(lab.spec.read_text().replace("frozen-model", "some-other-model"))
    with pytest.raises(freeze.FreezeError, match="model_version"):
        lab.predict(spec=other)
    assert not lab.spent()


def test_a_lenient_o2_definition_is_refused(lab):
    d = json.loads(lab.definition.read_text())
    d["criteria"]["melanoma_urgent"]["target"] = 0.10
    lenient = lab.root / "lenient.json"
    lenient.write_text(json.dumps(d))
    with pytest.raises(freeze.FreezeError, match="o2_definition"):
        lab.predict(definition=lenient)
    assert not lab.spent()


@pytest.mark.parametrize("content", ["{}", '{"schema": 1}', "not json"])
def test_an_empty_manifest_freezes_nothing_and_is_refused(lab, content):
    lab.manifest.write_text(content)
    lab.approve()  # even an approved empty manifest
    with pytest.raises(freeze.FreezeError):
        lab.predict()
    assert not lab.spent()


@pytest.mark.parametrize("section, key", [("packages", "pillow"), ("code_files", "evaluation/score.py")])
def test_other_code_or_packages_are_refused(lab, section, key):
    m = json.loads(lab.manifest.read_text())
    m[section][key] = "something else"
    lab.manifest.write_text(json.dumps(m))
    lab.approve()
    with pytest.raises(freeze.FreezeError, match=key):
        lab.predict()
    assert not lab.spent()


@pytest.mark.parametrize("fault, message", [("fail_always", "live path failed"), ("gate", "gate is not active")])
def test_a_broken_live_path_is_found_before_the_run(lab, monkeypatch, fault, message):
    monkeypatch.setattr(StandInPredictor, fault, fault == "fail_always")
    with pytest.raises(predict.PreflightError, match=message):
        lab.predict()
    assert not lab.spent()


def test_missing_metadata_row_and_leftover_output_are_refused(lab):
    with pytest.raises(predict.PreflightError, match="no row for 1 of 28"):
        meta = pd.read_csv(lab.metadata).iloc[1:]
        predict.load_context(_csv(lab.root / "short.csv", meta), set(lab.ids))
    (lab.run_dir / "test_outcomes.partial.csv").write_text("x")
    with pytest.raises(predict.PreflightError, match="already holds"):
        lab.predict()
    assert not lab.spent()


def _csv(path, df):
    df.to_csv(path, index=False)
    return path


def test_messages_do_not_reveal_test_image_ids(lab):
    with pytest.raises(predict.PreflightError) as e:
        lab.predict(images=lab.part1)
    assert "14 of 28" in str(e.value) and "SYN_" not in str(e.value)


def test_copies_of_an_image_must_be_the_same_size(lab):
    (lab.part2 / "SYN_000.jpg").write_bytes(b"different")
    with pytest.raises(predict.PreflightError, match="different sizes"):
        lab.predict()
    assert not lab.spent()


# --- a failed run never looks successful ---------------------------------------------------------------------

def test_failures_give_a_non_zero_exit_and_stay_in_the_record(lab, monkeypatch):
    monkeypatch.setattr(StandInPredictor, "broken", {(lab.part1 / "SYN_003.jpg").read_bytes()})
    assert lab.predict() == 2
    record = json.loads((lab.run_dir / "test_predict_run.json").read_text())
    assert record["failures"] == 1 and record["by_status"]["technical_failure"] == 1
    assert lab.score() == 2  # scored, but never reported as clean
    assert json.loads((lab.run_dir / "metrics.json").read_text())["coverage"]["by_status"]["technical_failure"] == 1


def test_an_interrupted_run_keeps_its_rows_and_cannot_be_scored(lab, monkeypatch):
    original, calls = predict.predict_one, []

    def power_cut(image_id, *a, **kw):
        if image_id != "probe":
            calls.append(image_id)
            if len(calls) == 6:
                raise KeyboardInterrupt
        return original(image_id, *a, **kw)

    monkeypatch.setattr(predict, "predict_one", power_cut)
    with pytest.raises(KeyboardInterrupt):
        lab.predict()
    assert len(pd.read_csv(lab.run_dir / "test_outcomes.partial.csv")) == 5
    assert not (lab.run_dir / "test_predict_run.json").exists()
    with pytest.raises((score.ScoringError, FileNotFoundError)):
        lab.score()
    assert not lab.spent("score")


# --- scoring --------------------------------------------------------------------------------------------------

def test_scoring_runs_once_with_every_promised_measure(lab):
    lab.predict()
    assert lab.score() == 0 and lab.spent("score")
    m = json.loads((lab.run_dir / "metrics.json").read_text())
    assert score.missing_measures(m) == [] and m["meta"]["missing_measures"] == []
    with pytest.raises(SealedTestError, match="already run"):
        lab.score()


@pytest.mark.parametrize("change", [{"mel_threshold": 0.05}, {"n_boot": 10}, {"spec": None}, {"rules": RULES_V1},
                                    {"confirm": None}])
def test_scoring_with_other_settings_is_refused_and_costs_nothing(lab, change):
    lab.predict()
    with pytest.raises((SystemExit, SealedTestError, freeze.FreezeError)):
        lab.score(**change)
    assert not lab.spent("score") and not (lab.run_dir / "metrics.json").exists()


def test_scoring_refuses_edited_predictions(lab):
    lab.predict()
    path = lab.run_dir / "test_outcomes.csv"
    path.write_text(path.read_text().replace("monitor", "urgent").replace("routine", "urgent"))
    with pytest.raises(score.ScoringError, match="changed after"):
        lab.score()
    assert not lab.spent("score")


def test_a_missing_measure_stops_the_test_score(lab, monkeypatch):
    lab.predict()
    monkeypatch.setattr(score.measures, "triage_baselines", lambda *a, **k: {})
    monkeypatch.setattr(score, "report", lambda *a: "")
    with pytest.raises(score.ScoringError, match="o2_baselines"):
        lab.score()
    assert not lab.spent("score")


# --- the manifest itself ----------------------------------------------------------------------------------------

def test_a_manifest_is_never_overwritten_and_needs_a_gate(lab):
    args = ["--spec", str(lab.spec), "--metadata", str(lab.metadata), "--mel-threshold", str(T),
            "--definition", str(lab.definition), "--allow-dirty", "--out"]
    with pytest.raises(SystemExit, match="never overwritten"):
        freeze.main(args + [str(lab.manifest)])
    spec = json.loads(lab.spec.read_text())
    spec.pop("ood")
    spec.pop("ood_sha256")
    lab.spec.write_text(json.dumps(spec))
    with pytest.raises(freeze.FreezeError, match="no out-of-scope gate"):
        freeze.main(args + [str(lab.root / "new.json")])


def test_the_repository_holds_no_test_run():
    """The real run folder must stay empty until the project lead approves a run."""
    assert not guard.APPROVAL.exists() and not (guard.TEST_RUN / "predict.STARTED").exists()


def test_metadata_of_other_images_is_never_kept(tmp_path):
    """The metadata file holds every split; only the rows of the images being run may leave the reader."""
    f = tmp_path / "meta.csv"
    f.write_text("lesion_id,image_id,dx,dx_type,age,sex,localization\n"
                 "L1,SYN_1,mel,histo,55.0,male,back\nL1,SYN_1,mel,histo,55.0,male,back\n"
                 "L2,SYN_2,nv,follow_up,,female,unknown\nL3,OTHER,nv,histo,not-an-age,male,face\n")
    got = predict.load_context(f, {"SYN_1", "SYN_2"})
    assert set(got) == {"SYN_1", "SYN_2"} and set(got["SYN_1"]) == {"age", "sex", "localization"}
    assert got["SYN_1"]["age"] == 55.0 and np.isnan(got["SYN_2"]["age"])
    with pytest.raises(predict.PreflightError, match="no row for 1 of 1"):
        predict.load_context(f, {"MISSING"})
    f.write_text("image_id,age\nSYN_1,55\n")
    with pytest.raises(predict.PreflightError, match="lacks a column"):
        predict.load_context(f, {"SYN_1"})
