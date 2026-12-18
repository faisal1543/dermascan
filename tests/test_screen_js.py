"""R12: the screen says when the heatmap explains a benign class but the case is referred (needs Node.js)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_heatmap_caveat():
    script = (
        "const src=require('fs').readFileSync(process.argv[1],'utf8');"
        "eval(src.match(/function heatmapCaveat[\\s\\S]*?\\n}\\n/)[0]);"
        "console.log(JSON.stringify([['nv','urgent'],['bkl','routine'],['mel','urgent'],['nv','monitor'],"
        "['akiec','routine']].map(([c,u])=>heatmapCaveat(c,u).length>0)));")
    out = subprocess.run(["node", "-e", script, str(APP_JS)], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [True, True, False, False, False]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_app_js_parses():
    subprocess.run(["node", "--check", str(APP_JS)], check=True)
