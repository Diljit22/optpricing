"""The hosted dashboard is woken on a schedule. Playwright is not a dependency."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_keepalive_finds_the_wake_button_and_the_home_title():
    keepalive = _load("keepalive_script", ROOT / "scripts" / "keepalive.py")
    assert keepalive.button_label(["Yes, get this app back up!"]) == (
        "Yes, get this app back up!"
    )
    assert keepalive.button_label(["Cancel"]) is None
    home = (ROOT / "src/optpricing/dashboard/Home.py").read_text()
    assert keepalive.TITLE in home
    assert keepalive.APP_URL == "https://optpricing.streamlit.app/"


def test_keepalive_workflow_is_scheduled_and_playwright_is_not_locked():
    workflow = (ROOT / ".github/workflows/keepalive.yml").read_text()
    assert 'cron: "0 */6 * * *"' in workflow
    assert "workflow_dispatch" in workflow
    assert "scripts/keepalive.py" in workflow
    assert "playwright" not in (ROOT / "pyproject.toml").read_text().casefold()
    assert "playwright" not in (ROOT / "uv.lock").read_text().casefold()
