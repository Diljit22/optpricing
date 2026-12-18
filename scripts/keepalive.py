"""Open the hosted dashboard so Streamlit Cloud does not leave it asleep.

The sleep prompt is on the outer page. The app title is often inside an iframe,
so the search walks every frame. Playwright is installed by the workflow that
runs this script. It is not a project dependency.

::

    python scripts/keepalive.py
    python scripts/keepalive.py --url https://optpricing.streamlit.app/
"""

from __future__ import annotations

import argparse
import re
import sys
import time

APP_URL = "https://optpricing.streamlit.app/"
TITLE = "Welcome to the `optpricing` Library Showcase!"
TITLE_SNIPPET = "Library Showcase"
WAKE_PHRASE = "get this app back up"
_WAKE_BUTTON = re.compile(WAKE_PHRASE, re.IGNORECASE)


def button_label(labels: list[str]) -> str | None:
    """The wake-button caption, if one of ``labels`` is it."""
    for label in labels:
        if WAKE_PHRASE in label.casefold():
            return label
    return None


def _click_wake(page) -> bool:
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=_WAKE_BUTTON)
            if button.count():
                button.first.click(timeout=5_000)
                return True
        except Exception as exc:
            print(f"wake click skipped: {type(exc).__name__}", file=sys.stderr)
    return False


def _title_visible(page) -> bool:
    for frame in page.frames:
        try:
            if frame.get_by_text(TITLE_SNIPPET, exact=False).count():
                return True
        except Exception:
            continue
    return False


def wake(url: str, timeout: float) -> tuple[bool, bool, float]:
    """Open ``url``. Return (title seen, wake button clicked, seconds)."""
    from playwright.sync_api import sync_playwright

    started = time.perf_counter()
    clicked = False
    seen = False
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if not clicked and _click_wake(page):
                clicked = True
                print("clicked wake button", file=sys.stderr, flush=True)
            if _title_visible(page):
                seen = True
                break
            page.wait_for_timeout(500)
        browser.close()
    return seen, clicked, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default=APP_URL)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    seen, clicked, elapsed = wake(args.url, args.timeout)
    wake_flag = "yes" if clicked else "no"
    print(f"time-to-title {elapsed:.1f}s wake={wake_flag}")
    if not seen:
        print("title never appeared", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
