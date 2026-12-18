"""Fit BSM, Merton and Heston on one stored chain and reprint the README table.

The chain is SPY 2025-07-09, the newest snapshot in the repo. The fit is
:class:`optpricing.workflows.DailyWorkflow` with one start, so a Latin-hypercube
sample cannot move the number. Merton's jump parameters still start from the
stored return history.

::

    uv run python benchmarks/calibration_table.py           # print and write
    uv run python benchmarks/calibration_table.py --check   # one more fit

``--check`` fails if the evaluation-set implied-volatility RMSE moves by more
than 0.01 volatility points, or if a parameter leaves or lands on a bound.
It does not compare run times.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from PIL import Image, ImageDraw, ImageFont

from optpricing.calibration import CalibrationSettings
from optpricing.data import load_market_snapshot, snapshot_market_params
from optpricing.workflows import DailyWorkflow
from optpricing.workflows.configs import ALL_MODEL_CONFIGS

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "benchmarks" / "calibration.json"
README_PATH = ROOT / "README.md"
GUIDE_PATH = ROOT / "docs" / "guide" / "validation.md"
IMAGE_PATH = ROOT / "docs" / "images" / "calibration.png"
SPAN = "calibration-table"

TICKER = "SPY"
SNAPSHOT_DATE = "2025-07-09"
MODELS = ("BSM", "Merton", "Heston")
REPEATS = 5
BOUND_ATOL = 1e-4
MIN_IV_PRICE = 0.01
AGREE_RMSE = 1e-8
AGREE_PARAM = 1e-6
CHECK_ATOL = 1e-4  # 0.01 volatility points

_PARAM_LABELS = {
    "sigma": "σ",
    "lambda": "λ",
    "mu_j": "μ_j",
    "sigma_j": "σ_j",
    "v0": "v0",
    "kappa": "κ",
    "theta": "θ",
    "rho": "ρ",
    "vol_of_vol": "vol of vol",
}
_COLORS = {
    "Market": (26, 26, 26),
    "BSM": (76, 120, 168),
    "Merton": (245, 133, 24),
    "Heston": (84, 162, 75),
}


def median(values: list[float]) -> float:
    """Middle value, or the mean of the two middle values."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def _num(value: float) -> str:
    return f"{float(value):.6g}"


def _bound_note(row: dict) -> str:
    hits = row["on_bound"]
    if not hits:
        return ""
    parts = [
        f"`{hit['name']}` on its {hit['side']} bound of {_num(hit['bound'])}"
        for hit in hits
    ]
    return (
        f"{row['name']} finished with {', '.join(parts)}. "
        "That row is the bound fit, not an interior optimum."
    )


def _feller_note(row: dict) -> str:
    params = row["params"]
    needed = ("kappa", "theta", "vol_of_vol")
    if any(name not in params for name in needed):
        return ""
    product = 2.0 * params["kappa"] * params["theta"]
    square = params["vol_of_vol"] ** 2
    if product >= square:
        return ""
    return (
        f"{row['name']} violates the Feller condition there "
        f"(2 κ θ = {product:.3f}, vol of vol² = {square:.3f})."
    )


def _param_line(row: dict) -> str:
    parts = [
        f"{_PARAM_LABELS.get(name, name)} = {_num(value)}"
        for name, value in row["params"].items()
    ]
    return f"{row['name']}: " + ", ".join(parts) + "."


def render(payload: dict) -> str:
    """Markdown between the ``calibration-table`` markers."""
    spot = (
        f"SPY {payload['date']}, spot {payload['spot']:.2f}, "
        f"dividend yield {100 * payload['dividend']:.2f}%, "
        f"rate {100 * payload['rate']:.2f}%."
    )
    counts = (
        f"{payload['snapshot_rows']} quotes in the snapshot, "
        f"{payload['n_calibration']} in the fit, "
        f"{payload['n_evaluation']} in the error."
    )
    protocol = (
        "One start, implied-volatility objective, inverse-spread weights. "
        "Merton's jump parameters start from the stored SPY return history."
    )
    window = (
        "Quotes are out of the money, from 7 days to 2 years. "
        "The fit keeps forward moneyness 0.7–1.3; the error uses 0.6–1.4."
    )
    error = (
        "The error is the root-mean-square implied-volatility residual on the "
        "evaluation quotes, in volatility points (1 point = 0.01)."
    )
    timing = (
        f"The time is the median of {payload['repeats']} runs of that workflow "
        f"after one warmup, on `{payload['machine']}`, git `{payload['git']}`, "
        f"Python {payload['python']}, NumPy {payload['numpy']}, "
        f"SciPy {payload['scipy']}."
    )
    lines = [
        " ".join((spot, counts, protocol, window, error, timing)),
        "",
        "| Model | IV RMSE (vol points) | Median (s) |",
        "| --- | ---: | ---: |",
    ]
    for row in payload["models"]:
        points = 100.0 * row["iv_rmse"]
        seconds = median(row["seconds"])
        lines.append(f"| {row['name']} | {points:.2f} | {seconds:.2f} |")
    lines.extend(["", *(_param_line(row) for row in payload["models"])])
    notes = []
    for row in payload["models"]:
        notes.extend(note for note in (_bound_note(row), _feller_note(row)) if note)
    if notes:
        lines.extend(["", " ".join(notes)])
    return "\n".join(lines)


def _span(name: str) -> tuple[str, str]:
    return f"<!-- {name} -->", f"<!-- /{name} -->"


def replace_span(text: str, name: str, body: str) -> str:
    start, end = _span(name)
    i = text.find(start)
    j = text.find(end)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"{name} markers not found")
    return text[: i + len(start)] + "\n" + body.strip() + "\n" + text[j:]


def _git() -> str:
    rev = subprocess.check_output(
        ["git", "rev-parse", "--short=7", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "src/optpricing"],
        cwd=ROOT,
        text=True,
    ).strip()
    return f"{rev} dirty" if dirty else rev


def _settings() -> CalibrationSettings:
    return CalibrationSettings(
        n_starts=1,
        warm_start=False,
        historical_prior=True,
        name="readme-single-start",
    )


def _fit(
    name: str, chain: pd.DataFrame, settings: CalibrationSettings
) -> DailyWorkflow:
    config = dict(ALL_MODEL_CONFIGS[name])
    config["ticker"] = TICKER
    workflow = DailyWorkflow(chain, config, settings=settings)
    workflow.run()
    if workflow.results.get("Status") != "Success":
        raise RuntimeError(f"{name} failed: {workflow.results.get('Error')}")
    return workflow


def _on_bound(params: dict[str, float], bounds: dict) -> list[dict]:
    hits = []
    for name, value in params.items():
        if name not in bounds:
            continue
        lo, hi = bounds[name]
        if value <= lo + BOUND_ATOL:
            hits.append(
                {"name": name, "value": value, "side": "lower", "bound": float(lo)}
            )
        elif value >= hi - BOUND_ATOL:
            hits.append(
                {"name": name, "value": value, "side": "upper", "bound": float(hi)}
            )
    return hits


def _require_agreement(name: str, runs: list[DailyWorkflow]) -> None:
    rmses = [float(run.results["IV RMSE"]) for run in runs]
    if max(rmses) - min(rmses) > AGREE_RMSE:
        raise SystemExit(f"{name} evaluation IV RMSE moved across runs: {rmses}")
    first = runs[0].results["Calibrated Params"]
    for run in runs[1:]:
        params = run.results["Calibrated Params"]
        if params.keys() != first.keys():
            raise SystemExit(f"{name} parameter names changed across runs")
        for key in first:
            gap = abs(float(params[key]) - float(first[key]))
            if gap > AGREE_PARAM:
                raise SystemExit(
                    f"{name} {key} moved by {gap:.3e} across runs "
                    f"({float(first[key]):.6g} vs {float(params[key]):.6g})"
                )


def _ordered_params(name: str, raw: dict) -> dict[str, float]:
    order = list(ALL_MODEL_CONFIGS[name]["initial_guess"])
    extra = [key for key in raw if key not in order]
    return {key: float(raw[key]) for key in [*order, *extra]}


def _row(name: str, runs: list[DailyWorkflow]) -> dict:
    last = runs[-1].results
    params = _ordered_params(name, last["Calibrated Params"])
    bounds = dict(ALL_MODEL_CONFIGS[name].get("bounds") or {})
    return {
        "name": name,
        "iv_rmse": float(last["IV RMSE"]),
        "calibration_iv_rmse": float(last["Calibration IV RMSE"]),
        "seconds": [float(run.results["Runtime (s)"]) for run in runs],
        "evaluations": [int(run.results["Evaluations"]) for run in runs],
        "params": params,
        "on_bound": _on_bound(params, bounds),
    }


def _nearest_maturity(frame: pd.DataFrame) -> float:
    target = 30 / 365.25
    sizes = frame.groupby("maturity").size()
    pool = [float(tenor) for tenor, count in sizes.items() if count >= 8]
    if not pool:
        pool = [float(tenor) for tenor in sizes.index]
    if not pool:
        raise RuntimeError("evaluation set has no maturities")
    return min(pool, key=lambda tenor: abs(tenor - target))


def _series(
    frame: pd.DataFrame,
    maturity: float,
    column: str,
    price_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    """One expiry. Prices below one cent are omitted: their IV is not identified."""
    maturity_ok = np.isclose(frame["maturity"].to_numpy(dtype=float), maturity)
    part = frame.loc[maturity_ok]
    priced = part[price_column].to_numpy(dtype=float) >= MIN_IV_PRICE
    part = part.loc[priced]
    values = part[column].to_numpy(dtype=float)
    part = part.loc[np.isfinite(values)]
    grouped = (
        part.groupby("strike", as_index=False)[column].mean().sort_values("strike")
    )
    return (
        grouped["strike"].to_numpy(dtype=float),
        grouped[column].to_numpy(dtype=float),
    )


def _smile(residuals: dict[str, pd.DataFrame], payload: dict) -> dict:
    frame = residuals["BSM"]
    maturity = _nearest_maturity(frame)
    maturity_ok = np.isclose(frame["maturity"].to_numpy(dtype=float), maturity)
    expiry = pd.Timestamp(frame.loc[maturity_ok, "expiry"].iloc[0]).strftime("%Y-%m-%d")
    days = int(round(maturity * 365.25))
    market_x, market_y = _series(frame, maturity, "iv_market", "marketPrice")
    if market_x.size < 5:
        raise RuntimeError(f"smile has only {market_x.size} strikes")
    models = []
    for name in MODELS:
        strikes, ivs = _series(residuals[name], maturity, "iv_model", "model_price")
        if strikes.size >= 2:
            models.append((name, strikes, ivs))
    footer_bits = []
    for row in payload["models"]:
        for hit in row["on_bound"]:
            footer_bits.append(
                f"{row['name']} {hit['name']} is on its {hit['side']} bound "
                f"of {_num(hit['bound'])}."
            )
    footer = " ".join(footer_bits) or "Out-of-the-money implied volatility."
    return {
        "title": f"SPY {payload['date']}",
        "subtitle": (
            f"{expiry}, {days} days, out of the money. Prices under 0.01 omitted."
        ),
        "footer": footer,
        "market": (market_x, market_y),
        "models": models,
        "expiry": expiry,
        "maturity_days": days,
    }


def measure(
    chain: pd.DataFrame,
    *,
    repeats: int,
    warmup: bool,
    with_smile: bool,
) -> tuple[dict, dict | None]:
    """Fit each model ``repeats`` times. The warmup run is not timed."""
    if repeats < 1:
        raise SystemExit("repeats must be at least 1")
    stock, rate = snapshot_market_params(chain)
    settings = _settings()
    rows = []
    last: dict[str, DailyWorkflow] = {}
    for name in MODELS:
        runs = []
        if warmup:
            print(f"{name}: warmup", file=sys.stderr, flush=True)
            runs.append(_fit(name, chain, settings))
        for index in range(repeats):
            workflow = _fit(name, chain, settings)
            seconds = workflow.results["Runtime (s)"]
            print(
                f"{name}: run {index + 1} {seconds:.2f}s",
                file=sys.stderr,
                flush=True,
            )
            runs.append(workflow)
        _require_agreement(name, runs)
        timed = runs[-repeats:]
        sample = timed[-1]
        n_fit = timed[0].results["N Calibration Options"]
        if sample.results["N Calibration Options"] != n_fit:
            raise SystemExit(f"{name} calibration count changed across runs")
        rate_gap = abs(float(sample.results["Implied Rate"]) - rate.get_rate())
        if rate_gap > 1e-8:
            raise SystemExit(
                f"{name} rate {sample.results['Implied Rate']} != snapshot"
            )
        rows.append(_row(name, timed))
        last[name] = sample
        print(
            f"{name}: IV RMSE {100 * rows[-1]['iv_rmse']:.2f} vol points, "
            f"median {median(rows[-1]['seconds']):.2f}s",
            file=sys.stderr,
            flush=True,
        )

    n_calibration = int(last["BSM"].results["N Calibration Options"])
    n_evaluation = int(last["BSM"].results["N Options"])
    for workflow in last.values():
        if int(workflow.results["N Calibration Options"]) != n_calibration:
            raise SystemExit("models saw different calibration sets")
        if int(workflow.results["N Options"]) != n_evaluation:
            raise SystemExit("models saw different evaluation sets")

    payload = {
        "ticker": TICKER,
        "date": SNAPSHOT_DATE,
        "snapshot_rows": int(len(chain)),
        "n_calibration": n_calibration,
        "n_evaluation": n_evaluation,
        "spot": float(stock.spot),
        "dividend": float(stock.dividend),
        "rate": float(rate.get_rate()),
        "repeats": repeats,
        "warmup": warmup,
        "n_starts": 1,
        "objective": "iv",
        "weighting": "spread",
        "historical_prior": True,
        "machine": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "git": _git(),
        "models": rows,
    }
    smile = None
    if with_smile:
        residuals = {}
        for name, workflow in last.items():
            _, _, frame = workflow.evaluate(workflow.model)
            residuals[name] = frame
        smile = _smile(residuals, payload)
        payload["smile"] = {
            "expiry": smile["expiry"],
            "maturity_days": smile["maturity_days"],
            "strikes": int(smile["market"][0].size),
        }
    return payload, smile


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0 or count < 2:
        return [lo]
    step = 10 ** math.floor(math.log10(span / count))
    for factor in (1, 2, 2.5, 5, 10):
        if span / (step * factor) <= count + 1:
            step *= factor
            break
    start = math.ceil((lo - 1e-9) / step) * step
    ticks: list[float] = []
    value = start
    while value <= hi + step * 1e-6 and len(ticks) < count + 3:
        if value >= lo - step * 1e-6:
            ticks.append(float(value))
        value += step
    return ticks or [lo, hi]


def _tick_label(tick: float, *, percent: bool) -> str:
    value = 100.0 * tick if percent else tick
    if abs(value - round(value)) < 1e-6 * max(1.0, abs(value)):
        return str(int(round(value)))
    return f"{value:.1f}"


_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_BOLD_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    """A real face when the machine has one. The bitmap font still draws."""
    for path in _BOLD_CANDIDATES if bold else _FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _wrap(text: str, font: ImageFont.ImageFont, width: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if font.getlength(trial) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def save_smile(path: Path, smile: dict) -> None:
    """Write the expiry smile. Drawn at 2x and downsampled."""
    scale = 2
    width, height = 1100 * scale, 700 * scale
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(18 * scale, bold=True)
    font = _font(13 * scale)
    small = _font(11 * scale)
    left = 84 * scale
    right = 168 * scale
    top = 78 * scale
    bottom = 108 * scale
    plot_w = width - left - right
    plot_h = height - top - bottom

    series: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("Market", smile["market"][0], smile["market"][1]),
        *smile["models"],
    ]
    xs = np.concatenate([strikes for _, strikes, _ in series])
    ys = np.concatenate([iv for _, _, iv in series])
    y_pad = 0.08 * float(ys.max() - ys.min() or 0.01)
    y_min = max(0.0, float(ys.min()) - y_pad)
    y_max = float(ys.max()) + y_pad
    x_pad = 0.03 * float(xs.max() - xs.min() or 1.0)
    x_min = float(xs.min()) - x_pad
    x_max = float(xs.max()) + x_pad

    def px(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def py(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    for tick in _nice_ticks(y_min, y_max, 5):
        y = py(tick)
        draw.line([(left, y), (left + plot_w, y)], fill=(230, 230, 230), width=scale)
        draw.text(
            (left - 8 * scale, y),
            _tick_label(tick, percent=True),
            fill=(70, 70, 70),
            font=small,
            anchor="rm",
        )
    for tick in _nice_ticks(x_min, x_max, 6):
        x = px(tick)
        draw.line([(x, top), (x, top + plot_h)], fill=(230, 230, 230), width=scale)
        draw.text(
            (x, top + plot_h + 8 * scale),
            _tick_label(tick, percent=False),
            fill=(70, 70, 70),
            font=small,
            anchor="mt",
        )
    draw.rectangle(
        [left, top, left + plot_w, top + plot_h],
        outline=(170, 170, 170),
        width=scale,
    )

    for name, strikes, iv in series:
        if name == "Market":
            continue
        points = [(px(float(x)), py(float(y))) for x, y in zip(strikes, iv)]
        if len(points) >= 2:
            draw.line(points, fill=_COLORS[name], width=3 * scale)
    market_x, market_y = smile["market"]
    radius = 4 * scale
    for x, y in zip(market_x, market_y):
        cx, cy = px(float(x)), py(float(y))
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=_COLORS["Market"],
        )

    draw.text(
        (left, 16 * scale),
        smile["title"],
        fill=(20, 20, 20),
        font=title_font,
        anchor="lt",
    )
    draw.text(
        (left, 44 * scale),
        smile["subtitle"],
        fill=(60, 60, 60),
        font=font,
        anchor="lt",
    )
    draw.text(
        (left + plot_w / 2, top + plot_h + 32 * scale),
        "Strike",
        fill=(40, 40, 40),
        font=font,
        anchor="mt",
    )
    draw.text(
        (left - 8 * scale, top - 6 * scale),
        "IV (%)",
        fill=(70, 70, 70),
        font=small,
        anchor="rb",
    )

    legend_x = left + plot_w + 18 * scale
    legend_y = top + 8 * scale
    for index, (name, _, _) in enumerate(series):
        y = legend_y + index * 26 * scale
        draw.rectangle(
            [legend_x, y, legend_x + 18 * scale, y + 10 * scale],
            fill=_COLORS[name],
        )
        draw.text(
            (legend_x + 24 * scale, y - 2 * scale),
            name,
            fill=(20, 20, 20),
            font=small,
        )

    footer_top = height - 36 * scale
    for line_index, line in enumerate(_wrap(smile["footer"], small, width - 2 * left)):
        draw.text(
            (left, footer_top + line_index * 16 * scale),
            line,
            fill=(70, 70, 70),
            font=small,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    image.resize((width // scale, height // scale), Image.Resampling.LANCZOS).save(
        path, format="PNG"
    )


def _write(payload: dict, smile: dict) -> None:
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    save_smile(IMAGE_PATH, smile)
    body = render(payload)
    for path in (README_PATH, GUIDE_PATH):
        path.write_text(replace_span(path.read_text(), SPAN, body))
    print(body)


def _check(payload: dict, stored: dict) -> None:
    problems = []
    if payload["n_calibration"] != stored["n_calibration"]:
        problems.append(
            "calibration quotes "
            f"{payload['n_calibration']} vs {stored['n_calibration']}"
        )
    if payload["n_evaluation"] != stored["n_evaluation"]:
        problems.append(
            f"evaluation quotes {payload['n_evaluation']} vs {stored['n_evaluation']}"
        )
    got = {row["name"]: row for row in payload["models"]}
    old = {row["name"]: row for row in stored["models"]}
    if list(got) != list(old):
        problems.append(f"models {list(got)} vs {list(old)}")
    for name, row in old.items():
        if name not in got:
            continue
        delta = abs(got[name]["iv_rmse"] - row["iv_rmse"])
        if delta > CHECK_ATOL:
            problems.append(
                f"{name} IV RMSE {got[name]['iv_rmse']:.6f} vs {row['iv_rmse']:.6f}"
            )
        got_hits = [hit["name"] for hit in got[name]["on_bound"]]
        old_hits = [hit["name"] for hit in row["on_bound"]]
        if got_hits != old_hits:
            problems.append(f"{name} bounds {got_hits} vs {old_hits}")
    if problems:
        raise SystemExit("calibration table moved:\n" + "\n".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="fit once more and compare the committed errors",
    )
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings(
        "ignore",
        message=".*do not satisfy the Feller condition.*",
        category=UserWarning,
    )
    chain = load_market_snapshot(TICKER, SNAPSHOT_DATE)
    if chain is None:
        raise SystemExit(f"missing {TICKER} {SNAPSHOT_DATE} snapshot")
    if args.check:
        payload, _smile = measure(chain, repeats=1, warmup=False, with_smile=False)
        _check(payload, json.loads(JSON_PATH.read_text()))
        print("calibration table matches")
        return
    payload, smile = measure(chain, repeats=args.repeats, warmup=True, with_smile=True)
    if smile is None:
        raise SystemExit("smile was not built")
    _write(payload, smile)
    print(
        f"\nwrote {JSON_PATH.relative_to(ROOT)} and {IMAGE_PATH.relative_to(ROOT)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
