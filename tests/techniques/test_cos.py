import math
import warnings
from unittest.mock import MagicMock

import numpy as np
import pytest

from optpricing.atoms import Option, OptionType, Rate, Stock
from optpricing.models import (
    BSMModel,
    CGMYModel,
    HestonModel,
    HyperbolicModel,
    KouModel,
    MertonJumpModel,
    NIGModel,
    VarianceGammaModel,
)
from optpricing.techniques import COSTechnique
from optpricing.techniques.cos import (
    build_cos_grid,
    cos_cdf,
    cos_density,
    cos_prices,
    cos_prices_from_grid,
)


@pytest.fixture
def setup():
    option = Option(strike=105, maturity=1.0, option_type=OptionType.CALL)
    stock = Stock(spot=100, dividend=0.01)
    model = BSMModel(params={"sigma": 0.2})
    rate = Rate(rate=0.05)
    return option, stock, model, rate


def test_cos_model_type_check(setup):
    option, stock, _, rate = setup
    non_cf_model = MagicMock()
    non_cf_model.supports_cf = False
    non_cf_model.name = "NoCFModel"
    with pytest.raises(TypeError, match="does not support a characteristic function"):
        COSTechnique().price(option, stock, non_cf_model, rate)


@pytest.mark.parametrize("kwargs", [{"width": 0.0}, {"n_terms": 1}])
def test_cos_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        COSTechnique(**kwargs)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("T", [1 / 365, 0.25, 10.0])
def test_cos_price_and_delta_match_black_scholes(setup, call, T):
    _, stock, model, rate = setup
    option = Option(
        strike=105, maturity=T, option_type=OptionType.CALL if call else OptionType.PUT
    )
    kwargs = dict(spot=100.0, strike=105.0, r=0.05, q=0.01, t=T, call=call)
    technique = COSTechnique()
    assert technique.price(option, stock, model, rate).price == pytest.approx(
        model.price_closed_form(**kwargs), abs=1e-10
    )
    sd = 0.2 * math.sqrt(T)
    d1 = (math.log(100.0 / 105.0) + 0.04 * T) / sd + 0.5 * sd
    delta = math.exp(-0.01 * T) * (0.5 * math.erfc(-d1 / math.sqrt(2)) - (not call))
    assert technique.delta(option, stock, model, rate) == pytest.approx(delta, abs=1e-9)


def test_cos_delta_reuses_the_pricing_series(setup):
    option, stock, model, rate = setup
    technique = COSTechnique()
    technique.price(option, stock, model, rate)
    cached = technique._cached_results["delta"]
    assert technique.delta(option, stock, model, rate) == cached


def test_fixed_number_of_terms_is_used(setup):
    option, stock, model, rate = setup
    coarse = COSTechnique(n_terms=8).price(option, stock, model, rate).price
    fine = COSTechnique().price(option, stock, model, rate).price
    assert abs(coarse - fine) > 1e-6


@pytest.mark.parametrize(
    "model, strip",
    [
        (BSMModel(params={"sigma": 0.2}), (-math.inf, math.inf)),
        (
            MertonJumpModel(params=MertonJumpModel.default_params),
            (-math.inf, math.inf),
        ),
        (
            KouModel(
                params={
                    "sigma": 0.2,
                    "lambda": 1.0,
                    "p_up": 0.3,
                    "eta1": 4.0,
                    "eta2": 9.0,
                }
            ),
            (-9.0, 4.0),
        ),
        (NIGModel(params={"alpha": 15.0, "beta": -5.0, "delta": 0.5}), (-10.0, 20.0)),
        (
            HyperbolicModel(
                params={"alpha": 15.0, "beta": -5.0, "delta": 0.5, "mu": 0.0}
            ),
            (-10.0, 20.0),
        ),
        (CGMYModel(params={"C": 0.5, "G": 5.0, "M": 2.0, "Y": 0.8}), (-5.0, 2.0)),
    ],
)
def test_moment_strip_values(model, strip):
    assert model.moment_strip() == pytest.approx(strip)


def test_variance_gamma_moment_strip_is_where_the_mgf_base_vanishes():
    sigma, nu, theta = 0.2, 0.3, -0.15
    lo, hi = VarianceGammaModel(
        params={"sigma": sigma, "nu": nu, "theta": theta}
    ).moment_strip()
    for s in (lo, hi):
        assert 1 - theta * nu * s - 0.5 * sigma**2 * nu * s**2 == pytest.approx(
            0.0, abs=1e-12
        )
    assert lo < 0 < 1 < hi


def test_moment_strip_keeps_the_truncation_off_kous_pole():
    """
    Regression: with lambda T ~ 7e-4 the analytically continued "moments" past
    Kou's pole at s = -eta2 stay positive and log-convex, so a scan accepted
    them, the Chernoff range collapsed to the diffusion's (-0.35 instead of ~-3)
    and the K=140 call came out at -1.6e-5. References: COS on fixed ranges
    ln S + [-10, 20] and [-20, 40] (N = 2^18, 2^20) with the CF transcribed from
    Kou (2002), and Gil-Pelaez quadrature, agree to 1e-13.
    """
    model = KouModel(
        params={
            "sigma": 0.3125,
            "lambda": 0.03125,
            "p_up": 0.0546875,
            "eta1": 4.0,
            "eta2": 9.0,
        }
    )
    T = 0.021484375
    prices = [
        COSTechnique()
        .price(
            Option(strike=K, maturity=T, option_type=OptionType.CALL),
            Stock(spot=100.0),
            model,
            Rate(rate=0.0),
        )
        .price
        for K in (80.0, 140.0)
    ]
    assert prices == pytest.approx([20.000749423750, 4.5168940781e-4], abs=1e-10)


def test_cos_grid_matches_cos_prices():
    """The cached coefficient matrix is the same series, not an approximation."""
    stock = Stock(spot=100.0, dividend=0.01)
    rate = Rate(rate=0.05)
    strikes = np.linspace(80.0, 120.0, 11)
    is_call = np.arange(strikes.size) % 2 == 0
    cases = (
        (BSMModel(params={"sigma": 0.2}), 1.0),
        (BSMModel(params={"sigma": 0.2}), 1 / 365),
        (HestonModel(), 0.5),
    )
    for model, maturity in cases:
        r, q = rate.get_rate(maturity), stock.dividend
        phi = model.cf(t=maturity, spot=stock.spot, r=r, q=q)
        strip = model.moment_strip()
        direct, direct_delta = cos_prices(
            phi, stock.spot, strikes, is_call, r, q, maturity, strip=strip
        )
        grid = build_cos_grid(
            phi,
            stock.spot,
            strikes,
            r,
            q,
            maturity,
            strip=strip,
        )
        cached, cached_delta = cos_prices_from_grid(
            phi, grid, stock.spot, strikes, is_call, r, q, maturity
        )
        np.testing.assert_allclose(cached, direct, atol=1e-12, rtol=0)
        np.testing.assert_allclose(cached_delta, direct_delta, atol=1e-12, rtol=0)


def test_cos_warns_when_the_series_is_truncated():
    model = CGMYModel(params={"C": 0.0078125, "G": 1.0, "M": 11.0, "Y": 0.0})
    phi = model.cf(t=0.03125, spot=100.0, r=0.0, q=0.0)
    with pytest.warns(RuntimeWarning, match="COS series truncated"):
        cos_prices(
            phi,
            100.0,
            np.array([100.0]),
            np.array([True]),
            0.0,
            0.0,
            0.03125,
            strip=model.moment_strip(),
        )


def test_cos_slow_but_resolved_series_does_not_warn():
    """CGMY with Y = 0 is a difference of gamma processes, i.e. Variance Gamma
    with nu = 1/C, sigma^2 = 2C/(GM), theta = C(1/M - 1/G). |phi| decays only like
    u^(-2CT), so the series runs to max_terms, but the tail bound is small and the
    price matches the normal-mixture truth (put integrated over the gamma
    quantiles, call by parity; Madan, Carr & Chang 1998) to 1e-9. Regression: the
    warning fired whenever |phi(u_N)| > tol."""
    model = CGMYModel(params={"C": 0.3, "G": 6.0, "M": 9.0, "Y": 0.0})
    option = Option(strike=100.0, maturity=1.5, option_type=OptionType.CALL)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        price = COSTechnique().price(option, Stock(spot=100.0), model, Rate(rate=0.05))
    assert price.price == pytest.approx(9.2659572019, abs=1e-9)


def test_cos_density_matches_black_scholes_lognormal(setup):
    """Y = ln S_T is N(ln S + (r-q-σ²/2)T, σ²T). Fang and Oosterlee (2008)."""
    _, stock, model, rate = setup
    T, sigma = 1.0, 0.2
    r, q = rate.get_rate(T), stock.dividend
    phi = model.cf(t=T, spot=stock.spot, r=r, q=q)
    log_spot, density = cos_density(
        phi, stock.spot, r, q, T, n_grid=1025, strip=model.moment_strip()
    )
    mu = math.log(stock.spot) + (r - q - 0.5 * sigma**2) * T
    sd = sigma * math.sqrt(T)
    truth = np.exp(-0.5 * ((log_spot - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
    assert np.max(np.abs(density - truth)) < 1e-10
    assert np.trapezoid(density, log_spot) == pytest.approx(1.0, abs=1e-12)
    forward = stock.spot * math.exp((r - q) * T)
    recovered = np.trapezoid(np.exp(log_spot) * density, log_spot)
    assert recovered == pytest.approx(forward, abs=1e-10)


@pytest.mark.parametrize("T", [1 / 365, 0.25, 1.0])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_cos_cdf_matches_black_scholes_d2(setup, T, strike):
    """1 - F(ln K) = N(d2), the cash-or-nothing probability."""
    _, stock, model, rate = setup
    r, q, sigma = rate.get_rate(T), stock.dividend, 0.2
    phi = model.cf(t=T, spot=stock.spot, r=r, q=q)
    cdf = cos_cdf(
        phi, math.log(strike), stock.spot, r, q, T, strip=model.moment_strip()
    )
    d2 = (math.log(stock.spot / strike) + (r - q - 0.5 * sigma**2) * T) / (
        sigma * math.sqrt(T)
    )
    survival = 0.5 * math.erfc(-d2 / math.sqrt(2.0))
    assert 1.0 - cdf == pytest.approx(survival, abs=1e-12)


def test_cos_technique_density_and_cdf_match_the_series(setup):
    option, stock, model, rate = setup
    technique = COSTechnique()
    log_spot, density = technique.density(stock, model, rate, option.maturity)
    r, q = rate.get_rate(option.maturity), stock.dividend
    phi = model.cf(t=option.maturity, spot=stock.spot, r=r, q=q)
    series_x, series_f = cos_density(
        phi, stock.spot, r, q, option.maturity, strip=model.moment_strip()
    )
    np.testing.assert_allclose(log_spot, series_x)
    np.testing.assert_allclose(density, series_f)
    log_k = math.log(option.strike)
    assert technique.cdf(stock, model, rate, option.maturity, log_k) == pytest.approx(
        cos_cdf(
            phi, log_k, stock.spot, r, q, option.maturity, strip=model.moment_strip()
        )
    )


def test_cos_density_rejects_models_without_a_cf(setup):
    _, stock, _, rate = setup
    non_cf = MagicMock()
    non_cf.supports_cf = False
    non_cf.name = "NoCFModel"
    with pytest.raises(TypeError, match="does not support a characteristic function"):
        COSTechnique().density(stock, non_cf, rate, 1.0)
    with pytest.raises(ValueError, match="n_grid"):
        COSTechnique().density(
            stock, BSMModel(params={"sigma": 0.2}), rate, 1.0, n_grid=1
        )


def test_heston_density_is_a_martingale_measure():
    stock = Stock(spot=100.0, dividend=0.01)
    rate = Rate(rate=0.05)
    model = HestonModel(
        params={
            "v0": 0.04,
            "kappa": 2.0,
            "theta": 0.05,
            "rho": -0.7,
            "vol_of_vol": 0.3,
        }
    )
    T = 1.0
    log_spot, density = COSTechnique().density(stock, model, rate, T, n_grid=2049)
    assert np.trapezoid(density, log_spot) == pytest.approx(1.0, abs=1e-10)
    forward = stock.spot * math.exp((rate.get_rate(T) - stock.dividend) * T)
    recovered = np.trapezoid(np.exp(log_spot) * density, log_spot)
    assert recovered == pytest.approx(forward, rel=1e-8)
    grid = np.linspace(log_spot[0], log_spot[-1], 9)
    cdf = COSTechnique().cdf(stock, model, rate, T, grid)
    assert np.all(np.diff(cdf) >= -1e-12)
    assert cdf[0] == pytest.approx(0.0, abs=1e-12)
    assert cdf[-1] == pytest.approx(1.0, abs=1e-12)
