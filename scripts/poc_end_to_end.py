"""DERM-17 proof of concept: one real image through CNN -> fuzzy layer -> API -> review screen.

Kaggle (DERM-14 notebook output attached, HAM10000 attached, internet on):
    python -m scripts.poc_end_to_end --checkpoint <best.pt> --images /kaggle/input --out results/derm17_poc

Steps
1. Picks one VALIDATION image (default: the first melanoma in splits/splits.csv). Never a test image.
2. Starts the real API (app.main.create_app) with the real CNN (DERMASCAN_CHECKPOINT) in a uvicorn
   server, and POSTs the image to /api/assess exactly as the review screen does.
3. Checks the response against contracts C1/C2/C3 and records a clinician decision (C4).
4. With --screenshot, drives the review screen in headless Chromium (Playwright) and saves
   screen_result.png, so the last hop (API -> screen) is shown, not just assumed.
Writes response.json (heatmap saved separately as heatmap.png) and README-ready summary.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import threading
import time
from pathlib import Path

import httpx
import pandas as pd

from perception.labels import CLASSES


def pick_image(images: Path, splits: Path, image_id: str | None, dx: str) -> tuple[str, Path, dict]:
    df = pd.read_csv(splits)
    df = df[df.split == "val"]  # Ground rule 2: never a test image
    row = df[df.image_id == image_id].iloc[0] if image_id else df[df.dx == dx].iloc[0]
    meta = pd.read_csv(next(images.rglob("HAM10000_metadata.csv")))
    m = meta[meta.image_id == row.image_id].iloc[0]
    path = next(images.rglob(f"{row.image_id}.jpg"))
    return row.image_id, path, {"dx": row.dx, "age": m.age, "site": m.localization}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port: int, db: Path):
    import uvicorn

    from app.main import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(db_path=db), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return server
        except httpx.HTTPError:
            time.sleep(0.25)
    raise RuntimeError("API did not start")


def check_contract(body: dict) -> list[str]:
    c1, c2 = body["c1"], body["c2"]
    checks = [
        (set(body) == {"case_id", "c1", "c2", "notice"}, "C3 response keys"),
        (list(c1["probs"]) == CLASSES, "C1 class order (Ground rule 4)"),
        (abs(sum(c1["probs"].values()) - 1) <= 1e-3, "C1 probs sum to 1"),
        (abs(c1["p_malignant"] - sum(c1["probs"][c] for c in ("mel", "bcc", "akiec"))) <= 1e-3, "C1 p_malignant"),
        (0 <= c1["entropy"] <= 1, "C1 entropy in 0-1"),
        (not c1["model_version"].startswith("mock-"), "C1 from the real CNN, not the mock"),
        (bool(c1["heatmap_png_b64"]), "C1 Grad-CAM heatmap present"),
        (c2["urgency"] in {"urgent", "routine", "monitor", "cannot_assess"}, "C2 urgency"),
        (len(c2["fired_rules"]) > 0, "C2 fired rules listed"),
    ]
    failed = [name for ok, name in checks if not ok]
    if failed:
        raise AssertionError(f"contract checks failed: {failed}")
    return [name for _, name in checks]


def screenshot(base: str, image: Path, age, site: str, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1100, "height": 1700})
        page.goto(base + "/")
        page.fill("#reviewer-input", "dr-poc")
        page.press("#reviewer-input", "Enter")
        page.set_input_files("#image", str(image))
        if age == age:  # not NaN
            page.fill("#age", str(int(age)))
        page.select_option("#site", "" if site == "unknown" else site)
        page.click("#assess-button")
        page.wait_for_selector("#step-result:not([hidden])", timeout=60_000)
        page.wait_for_timeout(500)
        page.screenshot(path=str(out), full_page=True)
        browser.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("splits/splits.csv"))
    ap.add_argument("--image-id", default=None)
    ap.add_argument("--dx", default="mel", help="class of the validation image to pick when --image-id is not given")
    ap.add_argument("--out", type=Path, default=Path("results/derm17_poc"))
    ap.add_argument("--screenshot", action="store_true")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["DERMASCAN_CHECKPOINT"] = str(args.checkpoint)
    image_id, path, meta = pick_image(args.images, args.splits, args.image_id, args.dx)
    print(f"image {image_id} (validation, true dx {meta['dx']}, age {meta['age']}, site {meta['site']})")

    port = free_port()
    start_server(port, args.out / "poc_caselog.db")
    base = f"http://127.0.0.1:{port}"
    health = httpx.get(base + "/health").json()
    print("health:", health)

    t0 = time.time()
    data = {"clinician": "dr-poc", "site": meta["site"]}
    if meta["age"] == meta["age"]:
        data["age"] = str(int(meta["age"]))
    r = httpx.post(base + "/api/assess", files={"image": (path.name, path.read_bytes(), "image/jpeg")},
                   data=data, timeout=120)
    r.raise_for_status()
    seconds = time.time() - t0
    body = r.json()
    passed = check_contract(body)

    final = body["c2"]["urgency"] if body["c2"]["urgency"] != "cannot_assess" else "routine"
    decision = httpx.post(f"{base}/api/cases/{body['case_id']}/decision", timeout=30, json={
        "final_decision": final, "override_reason": None if final == body["c2"]["urgency"] else "PoC: specialist review",
        "clinician": "dr-poc"}).json()

    heat = body["c1"].pop("heatmap_png_b64")
    (args.out / "heatmap.png").write_bytes(base64.b64decode(heat))
    body["c1"]["heatmap_png_b64"] = "<saved as heatmap.png>"
    (args.out / "response.json").write_text(json.dumps({"health": health, "image_id": image_id, "true_dx": meta["dx"],
                                                         "response": body, "decision": decision,
                                                         "seconds": round(seconds, 2)}, indent=2, default=str))
    if args.screenshot:
        screenshot(base, path, meta["age"], meta["site"], args.out / "screen_result.png")

    c1, c2 = body["c1"], body["c2"]
    top = max(c1["probs"], key=c1["probs"].get)
    lines = [
        "# DERM-17 proof of concept: one real image end to end", "",
        f"- Image: `{image_id}` (validation split; true label `{meta['dx']}`; age {meta['age']}; site {meta['site']})",
        f"- Model: `{c1['model_version']}` · Rules: `{c2['rules_version']}` · round trip {seconds:.2f} s",
        f"- CNN top class: `{top}` ({c1['probs'][top]:.3f}); p_malignant {c1['p_malignant']:.3f}; entropy {c1['entropy']:.3f}",
        f"- Fuzzy recommendation: **{c2['urgency']}** (score {c2['score']}); rules fired: "
        + ", ".join(f["id"] for f in c2["fired_rules"]),
        f"- Clinician decision recorded: `{decision.get('final_decision')}` (case log row written)",
        f"- Contract checks passed: {len(passed)}/{len(passed)} ({'; '.join(passed)})", "",
        "Not yet in the live path (DERM-28): Mahalanobis out-of-distribution check (`ood_score` is null).",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
