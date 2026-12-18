from argparse import ArgumentParser
from datetime import date, datetime
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "monthly_series.csv"
DAILY_DATA_PATH = Path(__file__).resolve().parent / "daily_series.csv"
PREDICTIONS_PATH = Path(__file__).resolve().parent / "predictions.json"
d = pd.read_csv(DATA_PATH, index_col="month")

MINUS = "\N{MINUS SIGN}"
PREDICTION_INTERVAL_COVERAGE = 0.60
DAILY_LOWER_QUANTILE = (1.0 - PREDICTION_INTERVAL_COVERAGE) / 2.0
DAILY_UPPER_QUANTILE = 1.0 - DAILY_LOWER_QUANTILE
MIN_CALIBRATION_SAMPLES = 20
MAX_CALIBRATION_SAMPLES = 120
HISTORICAL_BASELINE_LOOKBACK = 20
MIN_SUPPORT_TRAINING_SAMPLES = 30


def normalize_month(month):
    try:
        year, mm = str(month).split("-")
        period = pd.Period(year=int(year), month=int(mm), freq="M")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid month {month!r}, expected YYYY-MM") from exc
    return f"{period.year:04d}-{period.month:02d}"


def data_before(month):
    return d[d.index < normalize_month(month)]


def add_months(month, k):
    period = pd.Period(month, freq="M") + k
    return f"{period.year:04d}-{period.month:02d}"


def ln_return(series):
    return np.log(series / series.shift(1))


@lru_cache(maxsize=1)
def _xau_daily_closes():
    daily = pd.read_csv(DAILY_DATA_PATH, usecols=["date", "close"])
    dates = pd.to_datetime(daily["date"], errors="coerce")
    closes = pd.to_numeric(daily["close"], errors="coerce")
    valid = dates.notna() & closes.gt(0)
    if not valid.any():
        raise ValueError(f"{DAILY_DATA_PATH} contains no valid XAU/USD closes")

    return pd.Series(
        closes.loc[valid].to_numpy(dtype=float),
        index=dates.loc[valid].dt.to_period("M").astype(str),
        dtype=float,
        name="close",
    )


@lru_cache(maxsize=1)
def _xau_daily_quantiles():
    closes = _xau_daily_closes()
    quantiles = (
        closes.groupby(level=0)
        .quantile([DAILY_LOWER_QUANTILE, DAILY_UPPER_QUANTILE])
        .unstack(level=-1)
    )
    quantiles.columns = ["gold_low", "gold_high"]
    quantiles.index = quantiles.index.astype(str)
    return quantiles


@lru_cache(maxsize=1)
def _comex_daily_points():
    daily = pd.read_csv(DAILY_DATA_PATH, usecols=["date", "comex_gc_close"])
    dates = pd.to_datetime(daily["date"], errors="coerce")
    closes = pd.to_numeric(daily["comex_gc_close"], errors="coerce")
    valid = dates.notna() & closes.gt(0)
    if not valid.any():
        raise ValueError(f"{DAILY_DATA_PATH} contains no valid COMEX Gold closes")

    dates = dates.loc[valid]
    periods = dates.dt.to_period("M")
    days_in_month = periods.dt.days_in_month
    points = pd.DataFrame({
        "month": periods.astype(str),
        "x": (
            periods.map(lambda period: period.ordinal).to_numpy()
            + (dates.dt.day.to_numpy() - (days_in_month.to_numpy() + 1) / 2)
            / days_in_month.to_numpy()
        ),
        "close": closes.loc[valid].to_numpy(dtype=float),
    })
    return points


@lru_cache(maxsize=1)
def _comex_monthly_lows():
    points = _comex_daily_points()
    return points.groupby("month")["close"].min().sort_index()


def _support_gap_for_month(data, month, monthly_lows=None, daily_points=None):
    month = normalize_month(month)
    previous_month = add_months(month, -1)
    lows = _comex_monthly_lows() if monthly_lows is None else monthly_lows
    points = _comex_daily_points() if daily_points is None else daily_points
    history = lows.loc[lows.index <= previous_month]
    if len(history) < 2:
        return float("nan")

    x = np.array(
        [pd.Period(value, freq="M").ordinal for value in history.index],
        dtype=float,
    )
    y = np.log(history.to_numpy(dtype=float))
    mean_x = float(x.mean())
    centered_x = x - mean_x
    coverage = 0.05

    def intercept_for_slope(slope):
        residuals = np.sort(y - slope * centered_x)
        rank = (len(residuals) - 1) * coverage
        lower = int(np.floor(rank))
        fraction = rank - lower
        return float(
            residuals[lower]
            + (residuals[int(np.ceil(rank))] - residuals[lower]) * fraction
        )

    def loss_for_slope(slope):
        intercept = intercept_for_slope(slope)
        errors = y - intercept - slope * centered_x
        return float(
            np.sum(
                np.where(
                    errors >= 0,
                    coverage * errors,
                    (coverage - 1) * errors,
                )
            )
        )

    lower_slope, upper_slope = -0.1, 0.1
    for _ in range(100):
        left = lower_slope + (upper_slope - lower_slope) / 3
        right = upper_slope - (upper_slope - lower_slope) / 3
        if loss_for_slope(left) <= loss_for_slope(right):
            upper_slope = right
        else:
            lower_slope = left

    slope = (lower_slope + upper_slope) / 2
    intercept = intercept_for_slope(slope)
    historical_points = points.loc[points["month"] <= previous_month]
    daily_log_prices = np.log(historical_points["close"].to_numpy(dtype=float))
    daily_fitted = intercept + slope * (
        historical_points["x"].to_numpy(dtype=float) - mean_x
    )
    clearance = max(
        0.0, float(np.max(daily_fitted - daily_log_prices))
    ) + np.log1p(0.001)
    previous_period = pd.Period(previous_month, freq="M")
    previous_month_end_x = (
        previous_period.ordinal
        + (previous_period.days_in_month - 1) / (2 * previous_period.days_in_month)
    )
    support_log_price = (
        intercept + slope * (previous_month_end_x - mean_x)
        - clearance
    )

    prior_gold = data.loc[data.index < month, "xau_usd"].dropna()
    if prior_gold.empty:
        return float("nan")
    base_price = float(prior_gold.iloc[-1])
    if not np.isfinite(base_price) or base_price <= 0:
        return float("nan")
    return float(np.log(base_price) - support_log_price)


def _support_gap_features(data):
    lows = _comex_monthly_lows()
    daily_points = _comex_daily_points()
    return pd.Series(
        {
            month: _support_gap_for_month(data, month, lows, daily_points)
            for month in data.index
        },
        dtype=float,
        name="support_gap",
    )


def _quarterly_windows(f):
    """Rolling three-month windows with the gold lows and highs for each window."""
    gpr = f["gpr"]
    obs = gpr.notna().to_numpy()
    last_obs = np.where(obs, np.arange(len(obs)), np.nan)
    if obs.any():
        last_obs = pd.Series(last_obs, index=gpr.index).ffill().fillna(-4).to_numpy()
    age = np.arange(len(obs)) - last_obs
    gpr_window = gpr.ffill().where(pd.Series(age < 3, index=gpr.index))
    return pd.DataFrame({
        "gold_low_return": np.log(f["gold_low"].rolling(3).min() / f["gold"].shift(3)),
        "gold_high_return": np.log(f["gold_high"].rolling(3).max() / f["gold"].shift(3)),
        "dxy_return": f["dxy_return"].rolling(3).sum(),
        "real_yield_change": f["ryc"].rolling(3).sum(),
        "gpr": gpr_window,
    }, index=f.index)


def actual_price(month):
    if month in d.index and pd.notna(d.loc[month, "xau_usd"]):
        return float(d.loc[month, "xau_usd"])
    return None


def _r2(y, y_hat):
    ss_total = np.sum((y - y.mean()) ** 2)
    if len(y) < 2 or not np.isfinite(ss_total) or ss_total == 0:
        return float("nan")
    return float(1 - np.sum((y - y_hat) ** 2) / ss_total)


def _fit_linear_model(reg, target, predictors):
    if len(reg):
        X = reg[predictors].to_numpy()
        y = reg[target].to_numpy()
        X_design = np.column_stack([np.ones(len(X)), X])
        coef, *_ = np.linalg.lstsq(X_design, y, rcond=None)
        r2 = _r2(y, X_design @ coef)
    else:
        coef = np.full(len(predictors) + 1, np.nan)
        r2 = float("nan")

    return {
        "alpha": float(coef[0]),
        **{
            f"beta_{predictor}": float(value)
            for predictor, value in zip(predictors, coef[1:])
        },
        "r2": float(r2),
        "n": int(len(reg)),
    }


def _fit_quantile_model(reg, target, predictors, quantile):
    if not len(reg):
        return {
            "alpha": 0.0,
            **{f"beta_{predictor}": 0.0 for predictor in predictors},
            "r2": None,
            "pinball_loss": None,
            "n": 0,
            "quantile": float(quantile),
        }

    X = reg[predictors].to_numpy(dtype=float)
    y = reg[target].to_numpy(dtype=float)
    X_design = np.column_stack([np.ones(len(X)), X])
    valid = np.isfinite(X_design).all(axis=1) & np.isfinite(y)
    X_design = X_design[valid]
    y = y[valid]
    if not len(y):
        return {
            "alpha": 0.0,
            **{f"beta_{predictor}": 0.0 for predictor in predictors},
            "r2": None,
            "pinball_loss": None,
            "n": 0,
            "quantile": float(quantile),
        }

    mean = X_design[:, 1:].mean(axis=0)
    scale = X_design[:, 1:].std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    X_scaled = np.column_stack([
        np.ones(len(X_design)),
        (X_design[:, 1:] - mean) / scale,
    ])

    coef = np.zeros(X_scaled.shape[1], dtype=float)
    first_moment = np.zeros_like(coef)
    second_moment = np.zeros_like(coef)
    learning_rate = 0.02
    for step in range(1, 2001):
        residual = y - X_scaled @ coef
        gradient = -(X_scaled.T @ np.where(
            residual >= 0,
            quantile,
            -(1.0 - quantile),
        )) / len(y)
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient * gradient
        corrected_first = first_moment / (1.0 - 0.9 ** step)
        corrected_second = second_moment / (1.0 - 0.999 ** step)
        coef -= learning_rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)

    physical_coef = coef.copy()
    physical_coef[1:] = coef[1:] / scale
    physical_coef[0] = coef[0] - np.dot(coef[1:] / scale, mean)
    y_hat = X_design @ physical_coef
    residual = y - y_hat
    pinball_loss = np.mean(np.where(
        residual >= 0,
        quantile * residual,
        (quantile - 1.0) * residual,
    ))

    return {
        "alpha": float(physical_coef[0]),
        **{
            f"beta_{predictor}": float(value)
            for predictor, value in zip(predictors, physical_coef[1:])
        },
        "r2": None,
        "pinball_loss": float(pinball_loss),
        "n": int(len(y)),
        "quantile": float(quantile),
    }


def gold_dxy_linear_regression(data, verbose=True, support_gaps=None):
    df = data[
        ["xau_usd", "twexb", "real_yield_pct"]
    ].dropna().copy()
    daily_quantiles = _xau_daily_quantiles()
    df = df.join(
        daily_quantiles.rename(columns={
            "gold_low": "xau_usd_low",
            "gold_high": "xau_usd_high",
        }),
        how="left",
    ).dropna(subset=["xau_usd_low", "xau_usd_high"])
    real_yield_change = df["real_yield_pct"].diff()
    reg = pd.DataFrame({
        "gold_low_return": np.log(df["xau_usd_low"] / df["xau_usd"].shift(1)),
        "gold_high_return": np.log(df["xau_usd_high"] / df["xau_usd"].shift(1)),
        "dxy_return": ln_return(df["twexb"]),
        "real_yield_change": real_yield_change,
    }).dropna()
    if support_gaps is None:
        support_gaps = _support_gap_features(data)
    support_reg = reg.join(
        support_gaps.rename("support_gap"), how="left"
    ).dropna()
    monthly_predictors = ["dxy_return", "real_yield_change"]
    monthly_reg = reg
    if len(support_reg) >= MIN_SUPPORT_TRAINING_SAMPLES:
        monthly_predictors.append("support_gap")
        monthly_reg = support_reg
    monthly = {
        "low": _fit_quantile_model(
            monthly_reg,
            "gold_low_return",
            monthly_predictors,
            DAILY_LOWER_QUANTILE,
        ),
        "high": _fit_quantile_model(
            monthly_reg,
            "gold_high_return",
            monthly_predictors,
            DAILY_UPPER_QUANTILE,
        ),
    }
    if "support_gap" not in monthly_predictors:
        for params in monthly.values():
            params["beta_support_gap"] = 0.0

    if verbose:
        for bound, params in monthly.items():
            print(
                f"Monthly {bound} model: Gold_{bound.title()}_Return_t = "
                f"{_alpha_txt(params['alpha'])} "
                f"{_term_txt(params['beta_dxy_return'])} * DXY_Return_t "
                f"{_term_txt(params['beta_real_yield_change'])} * RealYield_Change_t "
                f"{_term_txt(params['beta_support_gap'])} * Log_Distance_To_Support_t"
            )
            print(
                f"Monthly {bound} quantile = {params['quantile']:.2f}, "
                f"pinball loss = {params['pinball_loss']:.6f}, n = {params['n']}"
            )

    quarterly = _quarterly_windows(_features(data)).dropna()
    quarterly_predictors = ["dxy_return", "real_yield_change", "gpr"]
    quarterly_models = {
        "low": _fit_quantile_model(
            quarterly,
            "gold_low_return",
            quarterly_predictors,
            DAILY_LOWER_QUANTILE,
        ),
        "high": _fit_quantile_model(
            quarterly,
            "gold_high_return",
            quarterly_predictors,
            DAILY_UPPER_QUANTILE,
        ),
    }

    if verbose:
        for bound, params in quarterly_models.items():
            print(
                f"Quarterly {bound} model: Gold_{bound.title()}_Return_q = "
                f"{_alpha_txt(params['alpha'])} "
                f"{_term_txt(params['beta_dxy_return'])} * DXY_Return_q "
                f"{_term_txt(params['beta_real_yield_change'])} * RealYield_Change_q "
                f"{_term_txt(params['beta_gpr'], 6)} * GPR_q"
            )
            print(
                f"Quarterly {bound} quantile = {params['quantile']:.2f}, "
                f"pinball loss = {params['pinball_loss']:.6f}, n = {params['n']}"
            )

    return {
        "monthly": monthly,
        "quarterly": quarterly_models,
    }


def _features(data):
    gold = data["xau_usd"].astype(float)
    twexb = data["twexb"].astype(float)
    ry = data["real_yield_pct"].astype(float)
    gpr = data["gpr"].astype(float)
    labels = pd.Series(data.index, index=data.index, dtype=object)

    prev_gold = gold.ffill().shift(1)
    prev_twexb = twexb.ffill().shift(1)
    prev_ry = ry.ffill().shift(1)
    prev_twexb_month = labels.where(twexb.notna()).ffill().shift(1)
    prev_ry_month = labels.where(ry.notna()).ffill().shift(1)
    dxy_return = np.log(twexb / prev_twexb).where(twexb.gt(0) & prev_twexb.gt(0))

    daily_quantiles = _xau_daily_quantiles()
    percentile_low = daily_quantiles["gold_low"].reindex(gold.index)
    percentile_high = daily_quantiles["gold_high"].reindex(gold.index)

    return pd.DataFrame({
        "gold": gold,
        "gold_low": percentile_low.astype(float),
        "gold_high": percentile_high.astype(float),
        "twexb": twexb,
        "ry": ry,
        "gpr": gpr,
        "prev_gold": prev_gold,
        "prev_twexb": prev_twexb,
        "prev_ry": prev_ry,
        "prev_twexb_month": prev_twexb_month,
        "prev_ry_month": prev_ry_month,
        "dxy_return": dxy_return,
        "ryc": ry - prev_ry,
    }, index=data.index)


def _alpha_txt(value, digits=4):
    text = f"{abs(value):.{digits}f}"
    return MINUS + text if value < 0 else text


def _term_txt(value, digits=4):
    return f"{MINUS if value < 0 else '+'} {abs(value):.{digits}f}"


def _tex_number(value, digits=8):
    rounded = float(f"{value:.{digits}f}")
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:.{digits}f}"


def _latex_alpha(value, digits=4):
    return f"{value:.{digits}f}"


def _latex_op(value, digits=4):
    return f"{'-' if value < 0 else '+'}{abs(value):.{digits}f}"


def _model_equation(params, kind):
    """LaTeX display equation for the fitted model (rendered by the dashboard)."""
    if kind == "monthly":
        lhs = lambda bound: (
            "\\ln\\left(\\frac{X_{" + bound + ",t}}{X_{t-1}}\\right)"
        )
        dxy = "\\ln\\left(\\frac{\\mathrm{TWEXB}_t}{\\mathrm{TWEXB}_{t-1}}\\right)"
        ry = "\\,\\Delta y_t"
        digits = 4
    else:
        lhs = lambda bound: (
            "\\ln\\left(\\frac{X_{" + bound + ",q}}{X_{q-1}}\\right)"
        )
        dxy = "\\ln\\left(\\frac{\\mathrm{TWEXB}_q}{\\mathrm{TWEXB}_{q-1}}\\right)"
        ry = "\\,\\Delta y_q"
        digits = 4

    equations = []
    for bound in ("low", "high"):
        coefficients = params[bound]
        equation = (
            lhs(bound)
            + "=" + _latex_alpha(coefficients["alpha"])
            + _latex_op(coefficients["beta_dxy_return"], digits)
            + dxy
            + _latex_op(coefficients["beta_real_yield_change"], digits)
            + ry
        )
        if kind == "monthly":
            equation += (
                _latex_op(coefficients["beta_support_gap"], digits)
                + "\\,\\ln\\left(\\frac{X_{t-1}}{S_{t-1}}\\right)"
            )
        else:
            equation += (
                _latex_op(coefficients["beta_gpr"], 6)
                + "\\,\\mathrm{GPR}_q"
            )
        equations.append("\\[" + equation + "\\]")
    return " ".join(equations)


def _forecast_equation(xau, params, predictors, kind):
    endpoint = "t+1" if kind == "monthly" else "q+1"
    equations = []
    for bound in ("low", "high"):
        coefficients = params[predictors[bound + "_model"]]
        terms = [
            _latex_alpha(coefficients["alpha"]),
            _latex_op(coefficients["beta_dxy_return"])
            + "\\left(" + _tex_number(predictors["dxy"]) + "\\right)",
            _latex_op(coefficients["beta_real_yield_change"])
            + "\\left(" + _tex_number(predictors["ryc"]) + "\\right)",
        ]
        if kind == "monthly":
            terms.append(
                _latex_op(coefficients["beta_support_gap"])
                + "\\left("
                + _tex_number(predictors["support_gap"])
                + "\\right)"
            )
        else:
            terms.append(
                _latex_op(coefficients["beta_gpr"], 6)
                + "\\left(" + _tex_number(predictors["gpr"]) + "\\right)"
            )
        estimate = predictors[bound + "_price"]
        equations.append(
            "\\[\\widehat{X}_{" + bound + "," + endpoint + "}="
            + _tex_number(xau, 2)
            + "\\exp\\left(" + "".join(terms) + "\\right)\\approx "
            + _tex_number(estimate, 2) + "\\]"
        )
    return " ".join(equations)


def _order_bounds(predictors):
    endpoints = sorted(
        (
            (bound, predictors[bound + "_return"], predictors[bound + "_price"])
            for bound in ("low", "high")
        ),
        key=lambda endpoint: endpoint[2],
    )
    for bound, (model, predicted_return, predicted_price) in zip(
        ("low", "high"), endpoints
    ):
        predictors[bound + "_model"] = model
        predictors[bound + "_return"] = predicted_return
        predictors[bound + "_price"] = predicted_price
    return predictors


def _forecast_base_price(f, month, horizon):
    start = month if horizon == "monthly" else add_months(month, -2)
    prior = f["gold"][f.index < start].dropna()
    return float(prior.iloc[-1]) if len(prior) else None


def _actual_log_range(f, month, horizon):
    window = (
        [month]
        if horizon == "monthly"
        else [add_months(month, offset) for offset in (-2, -1, 0)]
    )
    closes = _xau_daily_closes()
    window_closes = closes.loc[closes.index.isin(window)].to_numpy(dtype=float)
    anchor = _forecast_base_price(f, month, horizon)
    if len(window_closes) < 2 or anchor is None or anchor <= 0:
        return None

    quantiles = np.quantile(
        np.log(window_closes / anchor),
        [DAILY_LOWER_QUANTILE, DAILY_UPPER_QUANTILE],
    )
    return float(quantiles[0]), float(quantiles[1])


def _daily_coverage_fraction(f, month, horizon, interval):
    window = (
        [month]
        if horizon == "monthly"
        else [add_months(month, offset) for offset in (-2, -1, 0)]
    )
    closes = _xau_daily_closes()
    window_closes = closes.loc[closes.index.isin(window)].to_numpy(dtype=float)
    anchor = _forecast_base_price(f, month, horizon)
    if len(window_closes) == 0 or anchor is None or anchor <= 0:
        return None

    log_returns = np.log(window_closes / anchor)
    inside = (log_returns >= np.log(interval["lower"] / anchor)) & (
        log_returns <= np.log(interval["upper"] / anchor)
    )
    return float(np.mean(inside))


def _range_calibration_score(forecast, actual_low_return, actual_high_return):
    return max(
        0.0,
        forecast["predicted_low_return"] - actual_low_return,
        actual_high_return - forecast["predicted_high_return"],
    )


def _actual_range(f, month, horizon):
    if horizon == "monthly":
        if month not in f.index:
            return None
        low = f.at[month, "gold_low"]
        high = f.at[month, "gold_high"]
    else:
        window = [add_months(month, offset) for offset in (-2, -1, 0)]
        if any(window_month not in f.index for window_month in window):
            return None
        low = f.loc[window, "gold_low"].min()
        high = f.loc[window, "gold_high"].max()
    if pd.isna(low) or pd.isna(high):
        return None
    return float(low), float(high)


def _calibration_scores(f, series, horizon, cutoff):
    scores = []
    for month, forecast in series.items():
        if month >= cutoff:
            continue
        actual = _actual_log_range(f, month, horizon)
        if actual is not None:
            scores.append(_range_calibration_score(forecast, *actual))
    return scores


def _conformal_adjustment(scores):
    if len(scores) < MIN_CALIBRATION_SAMPLES:
        return None
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = min(
        int(np.ceil((len(ordered) + 1) * PREDICTION_INTERVAL_COVERAGE)),
        len(ordered),
    )
    return float(ordered[rank - 1])


def _prediction_interval(f, forecast, series, horizon, cutoff, month):
    if (
        forecast["predicted_low_price"] is None
        or forecast["predicted_high_price"] is None
    ):
        return None
    scores = _calibration_scores(f, series, horizon, cutoff)
    adjustment = _conformal_adjustment(scores[-MAX_CALIBRATION_SAMPLES:])
    if adjustment is None:
        return None
    base_price = _forecast_base_price(f, month, horizon)
    if base_price is None:
        return None
    return {
        "coverage": PREDICTION_INTERVAL_COVERAGE,
        "lower": float(base_price * np.exp(forecast["predicted_low_return"] - adjustment)),
        "upper": float(base_price * np.exp(forecast["predicted_high_return"] + adjustment)),
        "log_return_adjustment": adjustment,
        "calibration_samples": min(len(scores), MAX_CALIBRATION_SAMPLES),
    }


def _calibrated_series(f, series, horizon, backtest_start_month=None):
    calibrated = {}
    coverage_hits = []
    boundary_errors = []
    interval_widths = []
    current_month = date.today().strftime("%Y-%m")
    for month, forecast in series.items():
        cutoff = month if horizon == "monthly" else add_months(month, -2)
        interval = _prediction_interval(
            f, forecast, series, horizon, cutoff, month
        )
        calibrated[month] = {**forecast, "prediction_interval": interval}
        actual = _actual_log_range(f, month, horizon)
        matched_period = (
            backtest_start_month is None or month >= backtest_start_month
        )
        if month < current_month and matched_period and actual is not None:
            boundary_errors.append((
                abs(forecast["predicted_low_return"] - actual[0]),
                abs(forecast["predicted_high_return"] - actual[1]),
            ))
        if (
            month < current_month
            and matched_period
            and interval is not None
        ):
            daily_fraction = _daily_coverage_fraction(
                f,
                month,
                horizon,
                interval,
            )
            if daily_fraction is not None:
                coverage_hits.append(daily_fraction)
            interval_widths.append(
                forecast["predicted_high_return"]
                - forecast["predicted_low_return"]
                + 2 * interval["log_return_adjustment"]
            )
    summary = {
        "coverage": PREDICTION_INTERVAL_COVERAGE,
        "minimum_calibration_samples": MIN_CALIBRATION_SAMPLES,
        "maximum_calibration_samples": MAX_CALIBRATION_SAMPLES,
        "backtest_months": len(coverage_hits),
        "backtest_coverage": (
            float(np.mean(coverage_hits)) if coverage_hits else None
        ),
        "boundary_mae_low_log_return": (
            float(np.mean([error[0] for error in boundary_errors]))
            if boundary_errors else None
        ),
        "boundary_mae_high_log_return": (
            float(np.mean([error[1] for error in boundary_errors]))
            if boundary_errors else None
        ),
        "mean_interval_width_log_return": (
            float(np.mean(interval_widths)) if interval_widths else None
        ),
    }
    return calibrated, summary


def _historical_range_baseline(f, horizon):
    """Evaluate trailing-mean range forecasts against the same past-only calibration."""
    outcomes = []
    current_month = date.today().strftime("%Y-%m")
    for month in f.index:
        actual = _actual_log_range(f, month, horizon)
        if actual is not None:
            outcomes.append((month, actual))

    baseline = {}
    coverage_hits = []
    boundary_errors = []
    interval_widths = []
    backtest_months = []
    for month, actual in outcomes:
        cutoff = month if horizon == "monthly" else add_months(month, -2)
        history = [value for past_month, value in outcomes if past_month < cutoff]
        if len(history) < HISTORICAL_BASELINE_LOOKBACK:
            continue

        recent = history[-HISTORICAL_BASELINE_LOOKBACK:]
        low_return = float(np.mean([value[0] for value in recent]))
        high_return = float(np.mean([value[1] for value in recent]))
        low_return, high_return = min(low_return, high_return), max(low_return, high_return)
        forecast = {
            "month": month,
            "predicted_low_return": low_return,
            "predicted_high_return": high_return,
        }
        score = _range_calibration_score(forecast, *actual)
        baseline[month] = (forecast, score)

        if month >= current_month:
            continue
        past_scores = [
            past_score
            for past_month, (_, past_score) in baseline.items()
            if past_month < cutoff
        ][-MAX_CALIBRATION_SAMPLES:]
        adjustment = _conformal_adjustment(past_scores)
        if adjustment is None:
            continue
        boundary_errors.append((
            abs(low_return - actual[0]),
            abs(high_return - actual[1]),
        ))
        daily_fraction = _daily_coverage_fraction(
            f,
            month,
            horizon,
            {
                "lower": float(
                    _forecast_base_price(f, month, horizon)
                    * np.exp(low_return - adjustment)
                ),
                "upper": float(
                    _forecast_base_price(f, month, horizon)
                    * np.exp(high_return + adjustment)
                ),
            },
        )
        if daily_fraction is not None:
            coverage_hits.append(daily_fraction)
        interval_widths.append(high_return - low_return + 2 * adjustment)
        backtest_months.append(month)

    return {
        "lookback_periods": HISTORICAL_BASELINE_LOOKBACK,
        "calibration_window_periods": MAX_CALIBRATION_SAMPLES,
        "backtest_months": len(coverage_hits),
        "backtest_start_month": backtest_months[0] if backtest_months else None,
        "backtest_coverage": (
            float(np.mean(coverage_hits)) if coverage_hits else None
        ),
        "boundary_mae_low_log_return": (
            float(np.mean([error[0] for error in boundary_errors]))
            if boundary_errors else None
        ),
        "boundary_mae_high_log_return": (
            float(np.mean([error[1] for error in boundary_errors]))
            if boundary_errors else None
        ),
        "mean_interval_width_log_return": (
            float(np.mean(interval_widths)) if interval_widths else None
        ),
    }


def _actual_returns(f):
    """Trailing actual XAU/USD log returns: 1-month (monthly) and 3-month (quarterly)."""
    gold = f["gold"]
    monthly = np.log(gold / gold.shift(1)).dropna()
    quarterly = np.log(gold / gold.shift(3)).dropna()
    return {
        "monthly": {m: float(v) for m, v in monthly.items()},
        "quarterly": {m: float(v) for m, v in quarterly.items()},
    }


def _monthly_series(f, support_gaps=None):
    """Walk-forward monthly predictions: refit on data before each month, like the headline forecast."""
    if support_gaps is None:
        support_gaps = _support_gap_features(d)
    series = {}
    for month in f.index:
        before = data_before(month)
        if len(before) < 2 or before["xau_usd"].dropna().empty:
            continue
        params = gold_dxy_linear_regression(
            before, verbose=False, support_gaps=support_gaps
        )["monthly"]
        forecast = _monthly_forecast(
            f, params, month, "Target month", support_gap=support_gaps.get(month)
        )
        low_price = forecast["predicted_low_price"]
        high_price = forecast["predicted_high_price"]
        if (
            low_price is not None
            and high_price is not None
            and np.isfinite(low_price)
            and np.isfinite(high_price)
        ):
            series[month] = {
                "predicted_low_price": float(low_price),
                "predicted_high_price": float(high_price),
                "predicted_low_return": float(forecast["predicted_low_return"]),
                "predicted_high_return": float(forecast["predicted_high_return"]),
            }
    return series


def _monthly_forecast(f, params, target, label, support_gap=None):
    """Forecast `target` month; predictors come from the latest usable inputs."""
    if support_gap is None:
        support_gap = _support_gap_for_month(d, target)
    if support_gap is not None and np.isfinite(support_gap):
        support_gap = float(support_gap)
    else:
        support_gap = None

    gold = f["gold"]
    has_macro = f["twexb"].notna() & f["ry"].notna()

    before = gold[gold.index < target].dropna()
    base_month = before.index[-1] if len(before) else None
    base_price = float(before.iloc[-1]) if base_month is not None else None

    input_candidates = f.index[(f.index < target) & has_macro]
    input_month = input_candidates[-1] if len(input_candidates) else None
    prior_candidates = (
        f.index[(f.index < input_month) & has_macro] if input_month is not None else pd.Index([])
    )
    prior_month = prior_candidates[-1] if len(prior_candidates) else None

    breakdown = [
        f"Forecast target month: {target}; "
        f"predictor inputs from {input_month or 'an unavailable month'}."
    ]
    if base_price is not None and np.isfinite(base_price):
        breakdown.append(
            f"X_{{t-1}} = last XAU/USD value before the forecast month, "
            f"from {base_month} = {base_price:.2f} USD/oz."
        )
        target_gold = gold[target] if target in gold.index else np.nan
        if pd.notna(target_gold):
            breakdown.append(
                f"The current {target} XAU/USD reading ({float(target_gold):.2f} USD/oz) "
                f"is not used as the forecast starting price; it may be month-to-date, "
                f"not the final monthly close."
            )
    else:
        breakdown.append(f"X_{{t-1}} is unavailable: no XAU/USD value before {target}.")

    support_price = None
    if support_gap is not None and base_price is not None and base_price > 0:
        support_price = float(base_price * np.exp(-support_gap))
        breakdown.append(
            f"Past-only COMEX support through {add_months(target, -1)} = "
            f"{support_price:.2f} USD/oz; log distance from the XAU/USD anchor "
            f"to support = {support_gap:.8f}."
        )
    else:
        breakdown.append(
            f"Log distance to past-only COMEX support is unavailable for {target}."
        )

    dxy = ryc = None
    predicted_low_return = predicted_high_return = None
    predicted_low_price = predicted_high_price = None
    equation = None
    if input_month is not None and prior_month is not None:
        current_twexb = float(f.at[input_month, "twexb"])
        previous_twexb = float(f.at[prior_month, "twexb"])
        current_ry = float(f.at[input_month, "ry"])
        previous_ry = float(f.at[prior_month, "ry"])

        if current_twexb > 0 and previous_twexb > 0:
            dxy = float(np.log(current_twexb / previous_twexb))
            breakdown.append(
                f"DXYReturn_t = ln(TWEXB_{input_month} / TWEXB_{prior_month}) = "
                f"ln({current_twexb:.4f} / {previous_twexb:.4f}) = {dxy:.8f}."
            )
        else:
            breakdown.append("DXYReturn_t is unavailable: TWEXB must be positive in both months.")

        ryc = current_ry - previous_ry
        breakdown.append(
            f"\u0394y_t = real yield in {input_month} \u2212 real yield in {prior_month} = "
            f"{current_ry:.4f}% \u2212 {previous_ry:.4f}% = {ryc:.8f} percentage points."
        )

        if (
            base_price is not None
            and np.isfinite(base_price)
            and dxy is not None
            and np.isfinite(ryc)
            and support_gap is not None
        ):
            predictors = {
                "dxy": dxy,
                "ryc": ryc,
                "support_gap": support_gap,
            }
            for bound in ("low", "high"):
                coefficients = params[bound]
                predicted_return = (
                    coefficients["alpha"]
                    + coefficients["beta_dxy_return"] * dxy
                    + coefficients["beta_real_yield_change"] * ryc
                    + coefficients["beta_support_gap"] * support_gap
                )
                predictors[bound + "_return"] = float(predicted_return)
                predictors[bound + "_price"] = float(base_price * np.exp(predicted_return))
            predictors = _order_bounds(predictors)
            predicted_low_return = predictors["low_return"]
            predicted_high_return = predictors["high_return"]
            predicted_low_price = predictors["low_price"]
            predicted_high_price = predictors["high_price"]
            breakdown.append(
                f"Predicted low/high log returns = {predicted_low_return:.8f} / "
                f"{predicted_high_return:.8f}."
            )
            equation = _forecast_equation(base_price, params, predictors, "monthly")
    else:
        breakdown.append(
            f"The latest prior TWEXB and real-yield observations before {target} are incomplete."
        )

    return {
        "month": target,
        "label": label,
        "base_month": base_month,
        "base_price": base_price,
        "input_month": input_month,
        "prior_macro_month": prior_month,
        "dxy_return": dxy,
        "real_yield_change": ryc,
        "support_gap": support_gap,
        "support_price": support_price,
        "predicted_low_return": predicted_low_return,
        "predicted_high_return": predicted_high_return,
        "predicted_low_price": predicted_low_price,
        "predicted_high_price": predicted_high_price,
        "actual_price": actual_price(target),
        "breakdown": breakdown,
        "equation": equation,
    }


def _window_context(f, window):
    """Month-by-month terms and predictor metadata for a three-month window."""
    dxy_terms = []
    ryc_terms = []
    gpr = None
    gpr_month = None
    for month in window:
        row = f.loc[month]
        if pd.notna(row["dxy_return"]):
            dxy_terms.append({
                "month": month,
                "previous_month": row["prev_twexb_month"],
                "previous": float(row["prev_twexb"]),
                "current": float(row["twexb"]),
                "value": float(row["dxy_return"]),
            })
        if pd.notna(row["ryc"]):
            ryc_terms.append({
                "month": month,
                "previous_month": row["prev_ry_month"],
                "previous": float(row["prev_ry"]),
                "current": float(row["ry"]),
                "value": float(row["ryc"]),
            })
        if pd.notna(row["gpr"]):
            gpr = float(row["gpr"])
            gpr_month = month
    return {
        "dxy": sum(t["value"] for t in dxy_terms),
        "ryc": sum(t["value"] for t in ryc_terms),
        "gpr": gpr,
        "gpr_month": gpr_month,
        "dxy_terms": dxy_terms,
        "ryc_terms": ryc_terms,
    }


def _quarterly_forecast(f, params, target_month, cutoff_month, label="Quarterly"):
    """Forecast `target_month` using only data from months before `cutoff_month`.

    Features come from the rolling three-month window ending at the cutoff
    (falling back to the most recent complete window before it); the anchor
    is the last XAU/USD close before the cutoff.
    """
    windows = _quarterly_windows(f).dropna()
    windows = windows[windows.index < cutoff_month]
    predictor = windows.index[-1] if len(windows) else None
    no_window = (
        "No complete three-month window with the required DXY return, "
        "real-yield changes, and GPR value ends before the cutoff."
    )

    def result(**overrides):
        base = {
            "month": None,
            "label": label,
            "predictor_window": None,
            "window_end_month": None,
            "base_month": None,
            "base_price": None,
            "dxy_return": None,
            "real_yield_change": None,
            "gpr": None,
            "gpr_month": None,
            "predicted_low_return": None,
            "predicted_high_return": None,
            "predicted_low_price": None,
            "predicted_high_price": None,
            "actual_price": None,
            "breakdown": [],
            "equation": None,
        }
        base.update(overrides)
        return base

    if predictor is None:
        return result(breakdown=[no_window])

    window = [add_months(predictor, -2), add_months(predictor, -1), predictor]
    ctx = _window_context(f, window)
    dxy = ctx["dxy"]
    ryc = ctx["ryc"]
    gpr = ctx["gpr"]

    gold_before = f["gold"][f.index < cutoff_month].dropna()
    if not len(gold_before):
        return result(
            predictor_window=window,
            window_end_month=predictor,
            breakdown=[
                f"X_{{t-1}} is unavailable: no XAU/USD value before {cutoff_month}."
            ],
        )
    base_month = gold_before.index[-1]
    base_price = float(gold_before.iloc[-1])

    predictors = {"dxy": dxy, "ryc": ryc, "gpr": gpr}
    for bound in ("low", "high"):
        coefficients = params[bound]
        predicted_return = (
            coefficients["alpha"]
            + coefficients["beta_dxy_return"] * dxy
            + coefficients["beta_real_yield_change"] * ryc
            + coefficients["beta_gpr"] * gpr
        )
        predictors[bound + "_return"] = float(predicted_return)
        predictors[bound + "_price"] = float(base_price * np.exp(predicted_return))
    predictors = _order_bounds(predictors)

    window_label = f"{window[0]} to {window[2]}"
    dxy_terms = " + ".join(
        f"{t['month']}: ln({t['current']:.4f} / {t['previous']:.4f}) "
        f"[{t['previous_month']} \u2192 {t['month']}] = {t['value']:.8f}"
        for t in ctx["dxy_terms"]
    )
    ryc_terms = " + ".join(
        f"{t['month']}: {t['current']:.4f}% \u2212 {t['previous']:.4f}% "
        f"[{t['previous_month']} \u2192 {t['month']}] = {t['value']:.8f}"
        for t in ctx["ryc_terms"]
    )
    breakdown = [
        f"Forecast target month: {target_month}; quarterly features from the "
        f"three-month window {window_label}.",
        f"X_{{t-1}} = last XAU/USD value before the forecast month, "
        f"from {base_month} = {base_price:.2f} USD/oz.",
    ]
    target_gold = f.at[target_month, "gold"] if target_month in f.index else np.nan
    if pd.notna(target_gold):
        breakdown.append(
            f"The current {target_month} XAU/USD reading ({float(target_gold):.2f} USD/oz) "
            f"is not used as the forecast starting price; it may be month-to-date, "
            f"not the final monthly close."
        )
    breakdown.extend([
        f"Window DXYReturn = sum of monthly log returns ({dxy_terms}) = {dxy:.8f}.",
        f"Window \u0394y = sum of monthly real-yield changes ({ryc_terms}) = "
        f"{ryc:.8f} percentage points.",
        f"GPR = latest GPR observation in {ctx['gpr_month']} = {gpr:.4f}.",
        f"Predicted low/high log returns = {predictors['low_return']:.8f} / "
        f"{predictors['high_return']:.8f}.",
    ])
    return result(
        month=target_month,
        predictor_window=window,
        window_end_month=predictor,
        base_month=base_month,
        base_price=base_price,
        dxy_return=float(dxy),
        real_yield_change=float(ryc),
        gpr=float(gpr),
        gpr_month=ctx["gpr_month"],
        predicted_low_return=predictors["low_return"],
        predicted_high_return=predictors["high_return"],
        predicted_low_price=predictors["low_price"],
        predicted_high_price=predictors["high_price"],
        actual_price=actual_price(target_month),
        breakdown=breakdown,
        equation=_forecast_equation(base_price, params, predictors, "quarterly"),
    )


def _quarterly_series(f, support_gaps=None):
    """Walk-forward quarterly predictions: apply rule 5 with T = month - 2 for every month."""
    if support_gaps is None:
        support_gaps = _support_gap_features(d)
    complete_windows = _quarterly_windows(f).dropna()
    first_window = complete_windows.index[0] if len(complete_windows) else None
    series = {}
    for month in f.index:
        cutoff = add_months(month, -2)
        if first_window is None or cutoff <= first_window:
            continue
        params = gold_dxy_linear_regression(
            data_before(cutoff), verbose=False, support_gaps=support_gaps
        )["quarterly"]
        forecast = _quarterly_forecast(f, params, month, cutoff)
        low_price = forecast["predicted_low_price"]
        high_price = forecast["predicted_high_price"]
        if (
            low_price is not None
            and high_price is not None
            and np.isfinite(low_price)
            and np.isfinite(high_price)
        ):
            series[month] = {
                "predicted_low_price": float(low_price),
                "predicted_high_price": float(high_price),
                "predicted_low_return": float(forecast["predicted_low_return"]),
                "predicted_high_return": float(forecast["predicted_high_return"]),
            }
    return series


def build_dashboard_predictions(target=None):
    """Fit forecasts for `target` (default: current month) for the dashboard."""
    current_month = date.today().strftime("%Y-%m")
    target = normalize_month(target) if target else current_month
    if target > current_month:
        raise ValueError(
            f"target month {target} is later than the current month {current_month}; "
            "the month before a future target may still be month-to-date."
        )

    support_gaps = _support_gap_features(d)
    model = gold_dxy_linear_regression(d, support_gaps=support_gaps)
    model["monthly"]["equation"] = _model_equation(model["monthly"], "monthly")
    model["quarterly"]["equation"] = _model_equation(model["quarterly"], "quarterly")
    f = _features(d)

    monthly_baseline = _historical_range_baseline(f, "monthly")
    quarterly_baseline = _historical_range_baseline(f, "quarterly")
    monthly_series, monthly_calibration = _calibrated_series(
        f,
        _monthly_series(f, support_gaps),
        "monthly",
        monthly_baseline["backtest_start_month"],
    )
    quarterly_series, quarterly_calibration = _calibrated_series(
        f,
        _quarterly_series(f, support_gaps),
        "quarterly",
        quarterly_baseline["backtest_start_month"],
    )

    monthly_label = "Current month" if target == current_month else "Target month"
    monthly_params = gold_dxy_linear_regression(
        data_before(target), verbose=False, support_gaps=support_gaps
    )["monthly"]
    forecast_next = _monthly_forecast(
        f, monthly_params, target, monthly_label, support_gap=support_gaps.get(target)
    )
    forecast_next["prediction_interval"] = _prediction_interval(
        f, forecast_next, monthly_series, "monthly", target, target
    )

    quarterly_target = add_months(target, 2)
    quarterly_params = gold_dxy_linear_regression(
        data_before(target), verbose=False, support_gaps=support_gaps
    )["quarterly"]
    forecast_three = _quarterly_forecast(f, quarterly_params, quarterly_target, target)
    forecast_three["prediction_interval"] = _prediction_interval(
        f,
        forecast_three,
        quarterly_series,
        "quarterly",
        target,
        quarterly_target,
    )

    if (
        forecast_next["predicted_low_price"] is not None
        and np.isfinite(forecast_next["predicted_low_price"])
        and forecast_next["predicted_high_price"] is not None
        and np.isfinite(forecast_next["predicted_high_price"])
    ):
        monthly_series[forecast_next["month"]] = {
            "predicted_low_price": forecast_next["predicted_low_price"],
            "predicted_high_price": forecast_next["predicted_high_price"],
            "predicted_low_return": forecast_next["predicted_low_return"],
            "predicted_high_return": forecast_next["predicted_high_return"],
            "prediction_interval": forecast_next["prediction_interval"],
        }
    if (
        forecast_three["predicted_low_price"] is not None
        and np.isfinite(forecast_three["predicted_low_price"])
        and forecast_three["predicted_high_price"] is not None
        and np.isfinite(forecast_three["predicted_high_price"])
    ):
        quarterly_series[forecast_three["month"]] = {
            "predicted_low_price": forecast_three["predicted_low_price"],
            "predicted_high_price": forecast_three["predicted_high_price"],
            "predicted_low_return": forecast_three["predicted_low_return"],
            "predicted_high_return": forecast_three["predicted_high_return"],
            "prediction_interval": forecast_three["prediction_interval"],
        }

    actual_months = d["xau_usd"].dropna()
    last_actual_month = actual_months.index[-1] if len(actual_months) else None

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "current_month": current_month,
        "target_month": target,
        "last_actual_month": last_actual_month,
        "models": model,
        "prediction_interval_calibration": {
            "method": "rolling walk-forward pinball quantile regression with conformal daily-bound calibration",
            "coverage": PREDICTION_INTERVAL_COVERAGE,
            "daily_coverage_target": PREDICTION_INTERVAL_COVERAGE,
            "training_targets": "pinball-loss quantile regression of monthly and quarterly 20th/80th percentile daily XAU/USD closes",
            "daily_lower_quantile": DAILY_LOWER_QUANTILE,
            "daily_upper_quantile": DAILY_UPPER_QUANTILE,
            "minimum_calibration_samples": MIN_CALIBRATION_SAMPLES,
            "maximum_calibration_samples": MAX_CALIBRATION_SAMPLES,
            "monthly": monthly_calibration,
            "quarterly": quarterly_calibration,
            "historical_range_baseline": {
                "monthly": monthly_baseline,
                "quarterly": quarterly_baseline,
            },
        },
        "monthly_series": monthly_series,
        "quarterly_series": quarterly_series,
        "actual_returns": _actual_returns(f),
        "forecasts": {
            "next_month": forecast_next,
            "three_months": forecast_three,
        },
    }


def write_predictions(predictions, path=PREDICTIONS_PATH):
    path = Path(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def parse_args():
    parser = ArgumentParser(
        description="Predict gold prices for a target month and write predictions.json."
    )
    parser.add_argument(
        "month",
        nargs="?",
        type=normalize_month,
        default=None,
        help="Target month to predict in YYYY-MM format (default: current month).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        predictions = build_dashboard_predictions(args.month)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    write_predictions(predictions)
    for name in ("next_month", "three_months"):
        forecast = predictions["forecasts"][name]
        low = forecast["predicted_low_price"]
        high = forecast["predicted_high_price"]
        rendered = (
            f"{low:.1f}\u2013{high:.1f} USD/oz"
            if low is not None and high is not None
            else "unavailable"
        )
        print(f"{forecast['label']} ({forecast['month']}) range: {rendered}")
        interval = forecast["prediction_interval"]
        if interval is not None:
            print(
                f"  {PREDICTION_INTERVAL_COVERAGE:.0%} prediction interval: {interval['lower']:.1f}–"
                f"{interval['upper']:.1f} USD/oz "
                f"(calibrated on {interval['calibration_samples']} prior periods)"
            )
    print(f"Wrote {PREDICTIONS_PATH}")
