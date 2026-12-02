"""Team logos on the picks page must draw inside their own viewBox.

The pure-Python checks always run. The render check uses the pre-installed
Playwright Chromium and is skipped where it is not available.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import team_logos  # noqa: E402

TEAMS = {"ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND",
         "JAX", "KC", "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA",
         "SF", "TB", "TEN", "WAS"}


def test_every_team_has_a_logo_and_colour():
    assert set(team_logos.LOGOS) == TEAMS
    assert set(team_logos.COLORS) == TEAMS


@pytest.mark.parametrize("team", sorted(TEAMS))
def test_logo_markup_is_clean(team):
    vb, svg = team_logos.LOGOS[team]
    nums = [float(x) for x in vb.split()]
    assert len(nums) == 4 and nums[2] > 0 and nums[3] > 0
    # Escaped newlines/tabs left as text inside path data stop the path from drawing (the SF bug).
    assert "\\" not in svg
    for d in re.findall(r'\sd="([^"]*)"', svg):
        assert re.fullmatch(r"[MmLlHhVvCcSsQqTtAaZz0-9eE.,+\-\s]*", d), f"{team}: bad path data"


def test_logos_render_inside_viewbox(tmp_path):
    """Draw every logo in headless Chromium (Node Playwright) and check it lands inside its viewBox."""
    import json
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node not installed")
    cells = "".join(
        f'<svg data-t="{k}" width="120" height="90" viewBox="{vb}"><g>{svg}</g></svg>'
        for k, (vb, svg) in team_logos.LOGOS.items())
    html = tmp_path / "logos.html"
    html.write_text(f"<html><body>{cells}</body></html>")
    script = """
const {chromium} = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + process.argv[2]);
  const r = await p.evaluate(() => [...document.querySelectorAll('svg[data-t]')].map(s => {
    const b = s.firstElementChild.getBBox(), v = s.viewBox.baseVal;
    const ix = Math.max(0, Math.min(b.x + b.width, v.x + v.width) - Math.max(b.x, v.x));
    const iy = Math.max(0, Math.min(b.y + b.height, v.y + v.height) - Math.max(b.y, v.y));
    return [s.dataset.t, (ix * iy) / Math.max(b.width * b.height, 1e-9)];
  }));
  console.log(JSON.stringify(r)); await b.close();
})().catch(e => { console.error(e); process.exit(3); });
"""
    js = tmp_path / "check.js"
    js.write_text(script)
    res = subprocess.run(["node", str(js), str(html)], capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        pytest.skip(f"playwright/chromium unavailable: {res.stderr[-200:]}")
    cover = dict(json.loads(res.stdout))
    assert set(cover) == TEAMS
    # Share of each drawing's bounding box that falls inside its viewBox. The old PHI copy scored 0.34
    # (most of it drawn off the tile); LAR and LV sit near 0.6 because of invisible padding shapes.
    bad = {k: round(v, 2) for k, v in cover.items() if v < 0.5}
    assert not bad, f"logos drawing outside their viewBox: {bad}"
