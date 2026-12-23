#!/usr/bin/env python3
"""Fetch economic/financial series and update the monthly_series.csv dashboard data."""

import argparse
import io
import json
import multiprocessing
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as TaskTimeoutError

import akshare as ak
import pandas as pd
import requests

TASK_TIMEOUT = 180


def http_get(url: str, timeout: int = 30) -> bytes:
    """Download a URL with an explicit timeout so a stalled endpoint cannot hang forever."""
    resp = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.content


def update_dashboard(
    month_df: pd.DataFrame, output: str = "monthly_series.csv", replace: bool = False
):
    """Merge a period series (month + value columns) into a wide dashboard CSV."""
    if os.path.exists(output):
        merged = pd.read_csv(output).set_index("month")
    else:
        merged = pd.DataFrame(index=pd.Index([], name="month"))
    upd = month_df.set_index("month")
    merged = merged.reindex(merged.index.union(upd.index)).sort_index()
    for col in upd.columns:
        if col in merged.columns and not replace:
            merged[col] = upd[col].reindex(merged.index).combine_first(merged[col])
        else:
            merged[col] = upd[col].reindex(merged.index)
    merged = merged.reset_index()
    merged = merged[["month"] + [c for c in merged.columns if c != "month"]]
    merged.to_csv(output, index=False)
    print(f"Updated {len(merged)} rows in {output}")


def update_quarterly_dashboard(
    quarter_df: pd.DataFrame, output: str = "quarterly_series.csv", replace: bool = False
):
    """Merge quarterly series (quarter-end month + value columns) into quarterly_series.csv."""
    df = quarter_df.copy()
    df["month"] = df["month"].astype(str)
    update_dashboard(df, output=output, replace=replace)


def last_trading_day_close(df: pd.DataFrame) -> pd.DataFrame:
    """Return the closing price from the last available trading day of each month."""
    df = df.sort_values("date").dropna(subset=["close"]).copy()
    df["month"] = df["date"].dt.to_period("M")
    return (
        df.groupby("month", sort=True, as_index=False)
        .tail(1)
        .sort_values("month")
        .reset_index(drop=True)
    )


def fetch_gold(symbol: str = "Au99.99", months: bool = False, output: str = "sge_gold.csv"):
    df = ak.spot_hist_sge(symbol)
    df["date"] = pd.to_datetime(df["date"])

    if months:
        # This series is the same as au9999_close; avoid storing duplicate monthly gold values.
        print("Skipping monthly SGE dashboard update; au9999_close is the canonical series.")
        return

    df = df.drop(columns=["date"]).round(1)
    df.to_csv(output, index=False)
    print(f"Saved {len(df)} rows to {output}")


def usd_index_from_rates(df: pd.DataFrame) -> pd.Series:
    """ICE Dollar Index formula applied to noon rates quoted as units per USD."""
    return (
        50.14348112
        * (1 / df["DEXUSEU"]) ** 0.576
        * df["DEXJPUS"] ** 0.136
        * (1 / df["DEXUSUK"]) ** 0.119
        * df["DEXCAUS"] ** 0.091
        * df["DEXSDUS"] ** 0.042
        * df["DEXSZUS"] ** 0.036
    )


def fetch_usd_index(months: bool = False, output: str = "usd_index.csv"):
    # FRED instead of eastmoney: push2his.eastmoney.com throttles this IP, so
    # index_global_hist_em dropped the connection and the series went stale.
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=DEXUSEU,DEXJPUS,DEXUSUK,DEXCAUS,DEXSDUS,DEXSZUS"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df = df.rename(columns={"observation_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").apply(pd.to_numeric, errors="coerce").dropna()
    df["close"] = usd_index_from_rates(df)

    if months:
        df = df.resample("ME").mean(numeric_only=True).dropna().reset_index()
        df["month"] = df["date"].dt.strftime("%Y-%m")
        update_dashboard(df[["month", "close"]].rename(columns={"close": "usd_index"}).round(1))
        return

    df = df[["close"]].round(1)
    df.to_csv(output, index=False)
    print(f"Saved {len(df)} rows to {output}")


def fetch_us_cpi():
    df = ak.macro_usa_cpi_yoy()
    df = df.rename(columns={"时间": "date", "现值": "cpi_yoy_pct"})
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "cpi_yoy_pct"]].round(1))


def fetch_us_pce():
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=PCEPI,PCEPILFE&cosd=1959-01-01&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "pce_index", "core_pce_index"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").apply(pd.to_numeric, errors="coerce").sort_index()
    df["pce_yoy_pct"] = df["pce_index"].pct_change(12, fill_method=None) * 100
    df["core_pce_yoy_pct"] = df["core_pce_index"].pct_change(12, fill_method=None) * 100
    df = df.dropna(subset=["pce_yoy_pct", "core_pce_yoy_pct"]).reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "pce_yoy_pct", "core_pce_yoy_pct"]].round(1))


def fetch_us_real_yield():
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=DFII10&cosd=2003-01-02&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "real_yield_pct"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "real_yield_pct"]].round(1))


def fetch_gpr():
    url = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
    df = pd.read_excel(io.BytesIO(http_get(url, timeout=120)))
    df = df[["month", "GPR"]].copy()
    df = df.rename(columns={"month": "date", "GPR": "gpr"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["gpr"]).reset_index(drop=True)
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "gpr"]].round(1))


def fetch_gvz():
    """Fetch the CBOE Gold ETF Volatility Index (GVZ) and average it monthly."""
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/GVZ_History.csv"
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "gvz"]
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["gvz"] = pd.to_numeric(df["gvz"], errors="coerce")
    df = df.dropna(subset=["gvz"]).set_index("date").resample("ME").mean(numeric_only=True)
    df = df.dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "gvz"]].round(2))


def fetch_vix():
    """Fetch the CBOE Volatility Index (VIX) and average it monthly."""
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df = df[["DATE", "CLOSE"]].rename(columns={"DATE": "date", "CLOSE": "vix"})
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["vix"] = pd.to_numeric(df["vix"], errors="coerce")
    df = df.dropna(subset=["vix"]).set_index("date").resample("ME").mean(numeric_only=True)
    df = df.dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "vix"]].round(2))


def fetch_cftc_managed_money():
    """Fetch CFTC disaggregated COT gold managed-money net positioning."""
    current_year = pd.Timestamp.today().year
    years = range(2010, current_year + 1)
    date_columns = ("Report_Date_as_YYYY-MM-DD", "Report_Date_as_MM_DD_YYYY")
    value_columns = [
        "CFTC_Contract_Market_Code",
        "M_Money_Positions_Long_All",
        "M_Money_Positions_Short_All",
    ]

    def download(year):
        url = f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{year}.zip"
        return year, http_get(url, timeout=120)

    frames = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(download, year): year for year in years}
        for future, year in futures.items():
            try:
                _, content = future.result()
                archive = zipfile.ZipFile(io.BytesIO(content))
                name = next(n for n in archive.namelist() if n.lower().endswith(".txt"))
                header = pd.read_csv(archive.open(name), nrows=0, dtype=str)
                date_column = next(c for c in date_columns if c in header.columns)
                df = pd.read_csv(
                    archive.open(name),
                    usecols=value_columns + [date_column],
                    dtype=str,
                    low_memory=False,
                )
            except Exception as exc:
                print(f"[cftc] skipping {year}: {exc}", flush=True)
                continue
            gold = df[df["CFTC_Contract_Market_Code"].str.strip() == "088691"].copy()
            if gold.empty:
                continue
            gold["date"] = pd.to_datetime(gold[date_column], errors="coerce")
            gold = gold.dropna(subset=["date"])
            gold["cftc_mm_net"] = (
                pd.to_numeric(gold["M_Money_Positions_Long_All"], errors="coerce")
                - pd.to_numeric(gold["M_Money_Positions_Short_All"], errors="coerce")
            )
            gold = gold.dropna(subset=["cftc_mm_net"]).sort_values("date")
            frames.append(gold)

    if not frames:
        raise ValueError("CFTC disaggregated COT files returned no gold observations")
    combined = pd.concat(frames, ignore_index=True).sort_values("date")
    monthly = combined.groupby(combined["date"].dt.to_period("M"), sort=True).tail(1).copy()
    monthly["month"] = monthly["date"].dt.strftime("%Y-%m")
    update_dashboard(monthly[["month", "cftc_mm_net"]].round(0))


def fetch_gold_etf_flows():
    """Fetch World Gold Council monthly global gold ETF flows (tonnes)."""
    url = "https://fsapi.gold.org/api/v11/charts/etfv2/revised/flows-chart2"
    data = json.loads(http_get(url, timeout=60))
    series = data["chartData"]["data"]["Monthly"]["series"]["tonnes"]
    totals = {}
    for region in series:
        if region.get("name") == "Gold Price (rhs)":
            continue
        for timestamp, value in region.get("data", []):
            if value is None:
                continue
            month = pd.to_datetime(timestamp, unit="ms", utc=True).strftime("%Y-%m")
            totals[month] = totals.get(month, 0.0) + float(value)
    if not totals:
        raise ValueError("World Gold Council ETF flow response contained no observations")
    rows = [
        {"month": month, "gold_etf_flow_t": round(value, 1)}
        for month, value in sorted(totals.items())
    ]
    update_dashboard(pd.DataFrame(rows))


def fetch_btc(output: str = "daily_series.csv"):
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CBBTCUSD"
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "btc_usd"]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = (
        df.sort_values("date")
        .dropna(subset=["btc_usd"])
        .drop_duplicates("date")
        .round(1)
        .reset_index(drop=True)
    )
    if os.path.exists(output):
        daily = pd.read_csv(output)
        daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
        merged = daily.merge(df, on="date", how="outer", suffixes=("", "_new"))
        if "btc_usd_new" in merged.columns:
            if "btc_usd" in daily.columns:
                merged["btc_usd"] = merged["btc_usd"].combine_first(
                    merged["btc_usd_new"]
                )
            else:
                merged["btc_usd"] = merged["btc_usd_new"]
            merged = merged.drop(columns="btc_usd_new")
    else:
        merged = df
    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(output, index=False)
    print(f"Updated {len(merged)} daily rows in {output}")


def _xau_daily_history() -> pd.DataFrame:
    df = ak.futures_foreign_hist(symbol="XAU")
    df = df[["date", "open", "high", "low", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    return (
        df.sort_values("date")
        .dropna(subset=["close"])
        .drop_duplicates("date")
        .reset_index(drop=True)
    )


def fetch_xau():
    df = _xau_daily_history()
    df["month"] = df["date"].dt.to_period("M")
    df = (
        df.groupby("month", sort=True, as_index=False)
        .agg(
            xau_usd=("close", "last"),
            xau_usd_high=("high", "max"),
            xau_usd_low=("low", "min"),
        )
    )
    df["month"] = df["month"].astype(str)
    update_dashboard(
        df[["month", "xau_usd", "xau_usd_high", "xau_usd_low"]].round(1)
    )


def fetch_comex_gold():
    """Save AkShare/Sina COMEX closes to the monthly and daily dashboard series."""
    df = ak.futures_foreign_hist(symbol="GC")[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"]).sort_values("date").drop_duplicates("date")
    if df.empty:
        raise ValueError("COMEX gold (GC) history contained no valid closes")
    _merge_daily_comex_gold(df)
    df = last_trading_day_close(df)
    df["month"] = df["month"].astype(str)
    update_dashboard(
        df[["month", "close"]].rename(columns={"close": "comex_gold_close"}).round(1)
    )


def _merge_daily_comex_gold(df: pd.DataFrame, output: str = "daily_series.csv"):
    """Merge COMEX closes without replacing existing historical source values."""
    updates = df[["date", "close"]].copy()
    updates["date"] = pd.to_datetime(updates["date"]).dt.strftime("%Y-%m-%d")
    updates = updates.rename(columns={"close": "comex_gc_close"})
    if os.path.exists(output):
        daily = pd.read_csv(output)
        daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    else:
        daily = pd.DataFrame(columns=["date"])
    merged = daily.merge(updates, on="date", how="outer", suffixes=("", "_new"))
    if "comex_gc_close" in daily.columns:
        merged["comex_gc_close"] = merged["comex_gc_close"].combine_first(
            merged["comex_gc_close_new"]
        )
        merged = merged.drop(columns="comex_gc_close_new")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(output, index=False)
    print(f"Updated {len(merged)} daily rows in {output}")


def fetch_daily_series(output: str = "daily_series.csv"):
    """Save daily XAU OHLC joined with the market-implied Fed rate history."""
    xau = _xau_daily_history()
    fed = _fetch_fed_rate_market_implied_daily()
    fed = fed.rename(columns={"quote_date": "date"})
    merged = xau.merge(fed, on="date", how="outer").sort_values("date")
    if os.path.exists(output):
        existing = pd.read_csv(output)
        existing["date"] = pd.to_datetime(existing["date"])
        for col in ("comex_gc_close", "btc_usd", "usd_cny"):
            if col in existing.columns:
                merged = merged.merge(
                    existing[["date", col]], on="date", how="outer"
                ).sort_values("date")
    merged.to_csv(output, index=False)
    print(f"Saved {len(merged)} daily observations to {output}")


def fetch_copper():
    df = ak.futures_foreign_hist(symbol="HG")
    df = df[["date", "close"]].rename(columns={"close": "copper_close"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "copper_close"]].round(1))


def fetch_xag():
    df = ak.futures_foreign_hist(symbol="XAG")
    df = df[["date", "close"]].rename(columns={"close": "xag_usd"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"xag_usd": "close"})
    df = last_trading_day_close(df)
    df["month"] = df["month"].astype(str)
    update_dashboard(df[["month", "close"]].rename(columns={"close": "xag_usd"}).round(1))


def fetch_oil():
    df = ak.futures_foreign_hist(symbol="CL")
    df = df[["date", "close"]].rename(columns={"close": "oil_usd"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"oil_usd": "close"})
    df = last_trading_day_close(df)
    df["month"] = df["month"].astype(str)
    update_dashboard(df[["month", "close"]].rename(columns={"close": "oil_usd"}).round(1))


def fetch_brent():
    df = ak.futures_foreign_hist(symbol="OIL")
    df = df[["date", "close"]].rename(columns={"close": "brent_usd"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"brent_usd": "close"})
    df = last_trading_day_close(df)
    df["month"] = df["month"].astype(str)
    update_dashboard(df[["month", "close"]].rename(columns={"close": "brent_usd"}).round(1))


def fetch_world_crude_oil_production():
    url = "https://www.eia.gov/opendata/bulk/INTL.zip"
    rows = []
    with zipfile.ZipFile(io.BytesIO(http_get(url, timeout=90))) as archive:
        with archive.open("INTL.txt") as handle:
            for line in handle:
                entry = json.loads(line)
                if entry.get("series_id") != "INTL.57-1-WORL-TBPD.M":
                    continue
                for period, value in entry["data"]:
                    if value in ("--", None, ""):
                        continue
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    rows.append({
                        "month": f"{period[:4]}-{period[4:6]}",
                        "world_crude_oil_production": number,
                    })
                break
            else:
                raise RuntimeError("EIA INTL.zip missing INTL.57-1-WORL-TBPD.M")
    update_dashboard(pd.DataFrame(rows).round(1))


def fetch_au9999():
    df = ak.spot_hist_sge("Au99.99")
    df["date"] = pd.to_datetime(df["date"])
    df = last_trading_day_close(df)
    df["month"] = df["month"].astype(str)
    update_dashboard(df[["month", "close"]].rename(columns={"close": "au9999_close"}).round(1))


def _fed_rate_history() -> pd.DataFrame:
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=FEDFUNDS&cosd=1954-07-01&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "fed_rate_pct"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    return df[["month", "fed_rate_pct"]].round(1)


def fetch_fed_rates():
    update_dashboard(_fed_rate_history())


def _iorb_history() -> pd.DataFrame:
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=IORB&cosd=2021-07-29&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "iorb_pct"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    return df[["month", "iorb_pct"]].round(2)


def fetch_iorb():
    update_dashboard(_iorb_history())


def _fetch_fed_rate_market_implied_daily() -> pd.DataFrame:
    """Fetch point-in-time three-month market-implied rates from the Atlanta Fed MPT."""
    url = (
        "https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/"
        "research-and-data/data/market-probability-tracker/mpt_histdata.xlsx"
    )
    data = http_get(url, timeout=120)
    df = pd.read_excel(
        io.BytesIO(data),
        sheet_name="DATA",
        usecols=["date", "reference_start", "field", "value"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["reference_start"] = pd.to_datetime(df["reference_start"])
    daily_history = _fed_rate_market_implied_daily_history(df, horizon_months=3)
    if daily_history.empty:
        raise ValueError("No point-in-time three-month market-implied Fed rates found")
    return daily_history


def fetch_fed_rate_market_implied():
    daily_history = _fetch_fed_rate_market_implied_daily()
    monthly_history = (
        daily_history.assign(
            month=daily_history["quote_date"].dt.strftime("%Y-%m")
        )
        .groupby("month", sort=True)
        .tail(1)
        .rename(columns={"expected_rate_pct": "fed_rate_market_implied_3m_pct"})
    )
    update_dashboard(
        monthly_history[["month", "fed_rate_market_implied_3m_pct"]].round(2)
    )


def _fed_rate_market_implied_daily_history(
    df: pd.DataFrame, horizon_months: int
) -> pd.DataFrame:
    """Build daily point-in-time expectations for the rate at a fixed forward horizon."""
    if horizon_months <= 0:
        raise ValueError("horizon_months must be positive")
    rates = df.loc[
        (df["field"] == "Rate: mean") & df["value"].notna(),
        ["date", "reference_start", "value"],
    ].copy()
    rates["date"] = pd.to_datetime(rates["date"])
    rates["reference_start"] = pd.to_datetime(rates["reference_start"])

    observations = []
    for quote_date, snapshot in rates.groupby("date", sort=True):
        future_rates = snapshot[snapshot["reference_start"] > quote_date]
        if future_rates.empty:
            continue

        target_date = quote_date + pd.DateOffset(months=horizon_months)
        closest = (
            future_rates.assign(
                distance=(future_rates["reference_start"] - target_date).abs()
            )
            .sort_values(["distance", "reference_start"])
            .iloc[0]
        )
        observations.append({
            "quote_date": quote_date,
            "reference_date": closest["reference_start"],
            "expected_rate_pct": float(closest["value"]) / 100,
        })

    return pd.DataFrame(
        observations,
        columns=["quote_date", "reference_date", "expected_rate_pct"],
    )


def _cleveland_quarter_values(text: str):
    """Return (YYYY.Q, value) pairs from the Cleveland Fed policy rules spreadsheet."""
    link = re.search(r'href="([^"]*policy_rules_spreadsheet\.xlsx[^"]*)"', text)
    if not link:
        return []
    url = link.group(1).replace("&amp;", "&")
    if url.startswith("/"):
        url = "https://www.clevelandfed.org" + url
    book = pd.read_excel(
        io.BytesIO(http_get(url, timeout=120)),
        sheet_name="Policy Rule Funds Rates",
        header=None,
    )
    header_rows = book.index[book.eq("Date (YYYY.Q format)").any(axis=1)]
    median_rows = book.index[book[1].astype(str).str.strip() == "Median"]
    if not len(header_rows) or not len(median_rows):
        return []
    header = book.iloc[header_rows[0]]
    median = book.iloc[median_rows[0]]
    values = []
    for column in book.columns:
        quarter = str(header[column]).strip()
        if not re.fullmatch(r"\d{4}\.[1-4]", quarter):
            continue
        value = pd.to_numeric(median[column], errors="coerce")
        if pd.notna(value):
            values.append((quarter, float(value)))
    return values


def fetch_fed_rate_cleveland():
    """Fetch historical effective rates and the latest Cleveland Fed policy-rule projections.

    The historical rate is the realized monthly federal funds rate from FRED.
    Cleveland's current workbook supplies rule-based projections, not archived
    historical forecast vintages.
    """
    historical_rates = _fed_rate_history()
    url = "https://www.clevelandfed.org/indicators-and-data/simple-monetary-policy-rules"
    text = http_get(url, timeout=60).decode("utf-8", "ignore")
    quarters = _cleveland_quarter_values(text)
    if not quarters:
        tables = pd.read_html(io.StringIO(text))
        if not tables:
            raise ValueError("No Cleveland Fed policy rule data found")
        table = tables[0].copy()
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = [
                str(level[-1]) if str(level[-1]) != "nan" else str(level[0])
                for level in table.columns
            ]
        else:
            table.columns = [str(column) for column in table.columns]
        summary = table[
            (table.iloc[:, 0].astype(str).str.strip() == "Summary")
            & (table.iloc[:, 1].astype(str).str.strip() == "Median")
        ]
        if summary.empty:
            raise ValueError("Median summary row not found")
        row = summary.iloc[0]
        quarters = [
            (str(column).strip(), float(row[column]))
            for column in table.columns[2:]
            if re.fullmatch(r"\d{4}\.[1-4]", str(column).strip())
        ]
    rows = []
    for quarter, value in quarters:
        year, quarter_number = quarter.split(".")
        target = f"{int(year):04d}-{int(quarter_number) * 3:02d}"
        rows.append({"month": target, "fed_rate_cleveland_pct": value})
    if not rows:
        raise ValueError("No Cleveland Fed rate projections found")
    forecasts = pd.DataFrame(rows).round(2)
    update_dashboard(historical_rates.sort_values("month"))
    update_quarterly_dashboard(forecasts.sort_values("month"))


def fetch_nasdaq():
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=NASDAQCOM&cosd=1971-02-05&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "nasdaq_close"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "nasdaq_close"]].round(1))


def fetch_twexb():
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=DTWEXBGS&cosd=2006-01-02&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "twexb"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "twexb"]].round(2))


def fetch_usd_cny():
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=DEXCHUS&cosd=1981-01-02&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "usd_cny"]
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "usd_cny"]].round(2))


def fetch_usd_cny_daily(output: str = "daily_series.csv"):
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=DEXCHUS&cosd=1981-01-02&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "usd_cny"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["usd_cny"] = pd.to_numeric(df["usd_cny"], errors="coerce")
    df = (
        df.dropna(subset=["date", "usd_cny"])
        .sort_values("date")
        .drop_duplicates("date")
    )
    df["usd_cny"] = df["usd_cny"].round(4)
    updates = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))
    if os.path.exists(output):
        daily = pd.read_csv(output)
        daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    else:
        daily = pd.DataFrame(columns=["date"])
    merged = daily.merge(updates, on="date", how="outer", suffixes=("", "_new"))
    if "usd_cny_new" in merged.columns:
        if "usd_cny" in daily.columns:
            merged["usd_cny"] = merged["usd_cny"].combine_first(merged["usd_cny_new"])
        else:
            merged["usd_cny"] = merged["usd_cny_new"]
        merged = merged.drop(columns="usd_cny_new")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(output, index=False)
    print(f"Updated {len(merged)} daily rows in {output}")


def fetch_walcl():
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        "?id=WALCL&cosd=2002-12-18&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df.columns = ["date", "walcl"]
    df["date"] = pd.to_datetime(df["date"])
    df["walcl"] = pd.to_numeric(df["walcl"], errors="coerce") / 1000
    df = df.dropna(subset=["walcl"]).set_index("date").resample("ME").last().dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "walcl"]].round(1))


def _china_quarterly_gdp_yoy() -> pd.DataFrame:
    df = ak.macro_china_nbs_nation(
        kind="季度数据",
        path="国民经济核算>国内生产总值指数",
        period="2000-",
    )
    index_row = "国内生产总值指数(上年同期=100)当季值"
    if index_row not in df.index:
        raise ValueError("China NBS quarterly GDP index row not found")
    quarter_map = {"第一": 1, "第二": 2, "第三": 3, "第四": 4}
    rows = []
    for period, raw_value in df.loc[index_row].items():
        match = re.fullmatch(r"(\d{4})年(第[一二三四])季度", str(period).strip())
        if not match:
            continue
        value = pd.to_numeric(raw_value, errors="coerce")
        if pd.isna(value):
            continue
        year, quarter_name = match.groups()
        rows.append({
            "month": f"{int(year)}-{quarter_map[quarter_name] * 3:02d}",
            "china_gdp_growth_pct": round(float(value) - 100, 2),
        })
    if not rows:
        raise ValueError("China NBS quarterly GDP index returned no observations")
    return pd.DataFrame(rows)


def _fred_quarterly_gdp_yoy(series_id: str, column: str) -> pd.DataFrame:
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}&cosd=1999-01-01&coed=9999-12-31"
    )
    df = pd.read_csv(io.BytesIO(http_get(url)))
    df = df[["observation_date", series_id]].rename(columns={"observation_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = df.dropna(subset=[series_id]).sort_values("date")
    df[column] = (df[series_id].pct_change(4, fill_method=None) * 100).round(2)
    df = df.dropna(subset=[column]).copy()
    df["month"] = [f"{date.year}-{date.quarter * 3:02d}" for date in df["date"]]
    return df[["month", column]]


def fetch_gdp_growth():
    frames = [
        _china_quarterly_gdp_yoy(),
        _fred_quarterly_gdp_yoy("GDPC1", "us_gdp_growth_pct"),
        _fred_quarterly_gdp_yoy("JPNRGDPEXP", "japan_gdp_growth_pct"),
        _fred_quarterly_gdp_yoy("CLVMNACSCAB1GQEU272020", "eu_gdp_growth_pct"),
    ]
    quarterly = frames[0]
    for frame in frames[1:]:
        quarterly = quarterly.merge(frame, on="month", how="outer")
    update_quarterly_dashboard(quarterly.sort_values("month"), replace=True)


def fetch_global_index(symbol: str, column: str):
    df = ak.index_global_hist_em(symbol=symbol)
    df = df.rename(columns={"日期": "date", "最新价": column})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", column]].round(1))


def fetch_cac40():
    fetch_global_index("法国CAC40", "cac40_close")


def fetch_dax():
    fetch_global_index("德国DAX30", "dax_close")


def fetch_sp500():
    fetch_global_index("标普500", "sp500_close")


def fetch_nikkei():
    fetch_global_index("日经225", "nikkei_close")


def fetch_shanghai():
    df = ak.stock_zh_index_daily(symbol="sh000001")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "close"]].rename(columns={"close": "shanghai_close"}).round(1))


def fetch_kospi():
    fetch_global_index("韩国KOSPI", "kospi_close")


def fetch_hsi():
    df = ak.stock_hk_index_daily_sina(symbol="HSI")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "close"]].rename(columns={"close": "hsi_close"}).round(1))


def fetch_tencent():
    df = ak.stock_hk_daily(symbol="00700")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "close"]].rename(columns={"close": "tencent_close"}).round(2))


def fetch_gold_mine_production():
    url = "https://fsapi.gold.org/api/v11/charts/supply-and-demand/42"
    data = json.loads(http_get(url, timeout=60))
    supply = data["chartData"]["Supply_Annually"]
    pdata = None
    pcats = None
    for series in supply["series"]:
        if series["name"] == "Mine production":
            pdata = series["data"]
            pcats = supply["categories"]
            break
    if pdata is None:
        raise ValueError("Mine production data not found in API response")
    rows = []
    for year, val in zip(pcats, pdata):
        for m in range(1, 13):
            rows.append({"month": f"{int(year)}-{m:02d}", "gold_mine_production_t": round(val, 1)})
    update_dashboard(pd.DataFrame(rows))


def fetch_china_cb_gold_purchases():
    """Fetch monthly PBOC net gold purchases in tonnes from official gold reserves."""
    df = ak.macro_china_foreign_exchange_gold()[["统计时间", "黄金储备"]].copy()
    df["month"] = pd.to_datetime(df["统计时间"], format="%Y.%m").dt.strftime("%Y-%m")
    df["reserves_wan_oz"] = pd.to_numeric(df["黄金储备"], errors="coerce")
    df = df.dropna(subset=["reserves_wan_oz"]).sort_values("month")
    df = df.drop_duplicates("month", keep="last").reset_index(drop=True)
    prev_month = pd.to_datetime(df["month"], format="%Y-%m").shift(1).dt.strftime("%Y-%m")
    consecutive = prev_month == df["month"].shift(1)
    df["china_cb_gold_purchases_t"] = (
        df["reserves_wan_oz"].diff().where(consecutive) * 0.311034768
    )
    update_dashboard(df[["month", "china_cb_gold_purchases_t"]].round(2))


def fetch_cb_demand():
    url = "https://fsapi.gold.org/api/v11/charts/supply-and-demand/42"
    data = json.loads(http_get(url, timeout=60))
    qdata = None
    qcats = None
    for chart_type, chart_data in data["chartData"].items():
        if chart_type == "Demand_Quarterly":
            for series in chart_data["series"]:
                if series["name"] == "Central banks":
                    qdata = series["data"]
                    qcats = chart_data["categories"]
                    break
    if qdata is None:
        raise ValueError("Central banks data not found in API response")
    rows = []
    for cat, val in zip(qcats, qdata):
        parts = cat.replace("'", "").split()
        year = int(parts[1]) + 2000
        q = int(parts[0][1])
        end_month = q * 3
        month_str = f"{year}-{end_month:02d}"
        rows.append({"month": month_str, "cb_demand": round(val, 1)})
    update_quarterly_dashboard(pd.DataFrame(rows))


def fetch_central_bank_reserves():
    """Fetch IMF COFER world USD claims and their share of allocated reserves."""
    base_url = (
        "https://api.imf.org/external/sdmx/2.1/data/"
        "IMF.STA,COFER,latest/"
    )
    series_specs = {
        "G001.AFXRA.CI_USD.NV_USD.Q": "central_bank_usd_reserves",
        "G001.AFXRA.CI_USD.SHRO_PT.Q": "central_bank_usd_share_pct",
    }
    series_data = {}
    for series_code, column in series_specs.items():
        payload = ET.fromstring(http_get(f"{base_url}{series_code}", timeout=60))
        observations = {
            obs.attrib["TIME_PERIOD"]: float(obs.attrib["OBS_VALUE"])
            for obs in payload.iter()
            if obs.tag.rsplit("}", 1)[-1] == "Obs"
            and "TIME_PERIOD" in obs.attrib
            and "OBS_VALUE" in obs.attrib
        }
        if not observations:
            raise ValueError(f"IMF COFER series returned no observations: {series_code}")
        series_data[column] = observations

    rows = []
    for period in series_data["central_bank_usd_reserves"]:
        year, quarter = period.split("-Q")
        end_month = int(quarter) * 3
        reserves = series_data["central_bank_usd_reserves"][period]
        share = series_data["central_bank_usd_share_pct"].get(period)
        if reserves is not None or share is not None:
            rows.append({
                "month": f"{int(year)}-{end_month:02d}",
                "central_bank_usd_reserves": (
                    None if reserves is None else round(reserves / 1_000_000_000, 2)
                ),
                "central_bank_usd_share_pct": (
                    None if share is None else round(float(share), 2)
                ),
            })
    if not rows:
        raise ValueError("IMF COFER reserves response contained no observations")
    update_quarterly_dashboard(pd.DataFrame(rows))
    if os.path.exists("monthly_series.csv"):
        merged = pd.read_csv("monthly_series.csv")
        drop_cols = [c for c in ["central_bank_reserves_usd", "central_bank_usd_reserves", "central_bank_usd_share_pct"] if c in merged.columns]
        if drop_cols:
            merged = merged.drop(columns=drop_cols)
            merged.to_csv("monthly_series.csv", index=False)


def update_all(timeout: int = TASK_TIMEOUT):
    """Run every fetcher to refresh all series in monthly_series.csv."""
    tasks = [
        ("usd_index", fetch_usd_index, (), {"months": True}),
        ("us_cpi", fetch_us_cpi, (), {}),
        ("us_pce", fetch_us_pce, (), {}),
        ("real_yield", fetch_us_real_yield, (), {}),
        ("gpr", fetch_gpr, (), {}),
        ("gvz", fetch_gvz, (), {}),
        ("vix", fetch_vix, (), {}),
        ("cftc_managed_money", fetch_cftc_managed_money, (), {}),
        ("gold_etf_flows", fetch_gold_etf_flows, (), {}),
        ("btc", fetch_btc, (), {}),
        ("xau", fetch_xau, (), {}),
        ("comex_gold", fetch_comex_gold, (), {}),
        ("xag", fetch_xag, (), {}),
        ("copper", fetch_copper, (), {}),
        ("oil", fetch_oil, (), {}),
        ("brent", fetch_brent, (), {}),
        ("world_crude_oil_production", fetch_world_crude_oil_production, (), {}),
        ("au9999", fetch_au9999, (), {}),
        ("fed_rate_market_implied", fetch_fed_rate_market_implied, (), {}),
        ("daily_series", fetch_daily_series, (), {}),
        ("fed_rates_and_cleveland", fetch_fed_rate_cleveland, (), {}),
        ("iorb", fetch_iorb, (), {}),
        ("walcl", fetch_walcl, (), {}),
        ("china_lpr", fetch_china_lpr, (), {}),
        ("gdp_growth", fetch_gdp_growth, (), {}),
        ("fund_010990", fetch_fund_010990, (), {}),
        ("fund_020650", fetch_fund_020650, (), {}),
        ("fund_025832", fetch_fund_025832, (), {}),
        ("fund_023638", fetch_fund_023638, (), {}),
        ("fund_011148", fetch_fund_011148, (), {}),
        ("nasdaq", fetch_nasdaq, (), {}),
        ("usd_cny", fetch_usd_cny, (), {}),
        ("usd_cny_daily", fetch_usd_cny_daily, (), {}),
        ("twexb", fetch_twexb, (), {}),
        ("zijin", fetch_zijin, (), {}),
        ("tencent", fetch_tencent, (), {}),
        ("sp500", fetch_sp500, (), {}),
        ("nikkei", fetch_nikkei, (), {}),
        ("dax", fetch_dax, (), {}),
        ("cac40", fetch_cac40, (), {}),
        ("kospi", fetch_kospi, (), {}),
        ("hsi", fetch_hsi, (), {}),
        ("shanghai", fetch_shanghai, (), {}),
        ("china_cb_gold_purchases", fetch_china_cb_gold_purchases, (), {}),
        ("cb_demand", fetch_cb_demand, (), {}),
        ("central_bank_reserves", fetch_central_bank_reserves, (), {}),
        ("gold_production", fetch_gold_mine_production, (), {}),
    ]
    failures = []
    ctx = multiprocessing.get_context("fork")
    for name, func, args, kwargs in tasks:
        print(f"[{name}] fetching ...", flush=True)
        executor = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
        try:
            executor.submit(func, *args, **kwargs).result(timeout=timeout)
            print(f"[{name}] done", flush=True)
        except TaskTimeoutError:
            failures.append(name)
            print(f"[{name}] timed out after {timeout}s", flush=True)
        except Exception as exc:
            failures.append(name)
            print(f"[{name}] failed: {exc}", flush=True)
        finally:
            for proc in list(getattr(executor, "_processes", {}).values()):
                if proc.is_alive():
                    proc.terminate()
            executor.shutdown(wait=False)
    if failures:
        print(f"Finished with failures: {', '.join(failures)}")
    else:
        print("All series updated successfully")


def fetch_zijin():
    df = ak.stock_zh_a_daily(symbol="sh601899")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").resample("ME").mean(numeric_only=True).dropna().reset_index()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    update_dashboard(df[["month", "close"]].rename(columns={"close": "zijin_close"}).round(2))


def fetch_china_fund(symbol: str, column: str):
    df = ak.fund_open_fund_info_em(symbol=symbol, indicator="单位净值走势")
    df = df.rename(columns={"净值日期": "date", "单位净值": "nav"})
    df["date"] = pd.to_datetime(df["date"])
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df = df.dropna(subset=["nav"]).sort_values("date")
    df["month"] = df["date"].dt.strftime("%Y-%m")
    last = df.groupby("month", sort=True, as_index=False).tail(1)
    update_dashboard(last[["month", "nav"]].rename(columns={"nav": column}).round(4))


def fetch_fund_010990():
    fetch_china_fund("010990", "fund_010990_nav")


def fetch_fund_020650():
    fetch_china_fund("020650", "fund_020650_nav")


def fetch_fund_025832():
    fetch_china_fund("025832", "fund_025832_nav")


def fetch_fund_023638():
    fetch_china_fund("023638", "fund_023638_nav")


def fetch_fund_011148():
    fetch_china_fund("011148", "fund_011148_nav")


def fetch_china_lpr():
    df = ak.macro_china_lpr()[["TRADE_DATE", "LPR1Y"]].dropna()
    df["date"] = pd.to_datetime(df["TRADE_DATE"])
    df = df.drop(columns=["TRADE_DATE"])
    df["month"] = df["date"].dt.strftime("%Y-%m")
    last = df.sort_values("date").groupby("month", as_index=False).tail(1)
    last = last.rename(columns={"LPR1Y": "china_lpr_1y_pct"})
    update_dashboard(last[["month", "china_lpr_1y_pct"]].round(2))


def list_gold_symbols():
    syms = ak.spot_symbol_table_sge()
    print(syms.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch series and update monthly_series.csv (or write daily files for gold/USD index)"
    )
    parser.add_argument("--symbols", action="store_true", help="List all available gold symbols")
    parser.add_argument("--monthly", action="store_true", help="Resample gold/USD index to monthly and update dashboard")
    parser.add_argument("-o", "--output", default="", help="Output CSV file (daily gold/USD index only)")
    parser.add_argument("-u", "--usd-index", action="store_true", help="Fetch USD index instead of gold")
    parser.add_argument("--us-cpi", action="store_true", help="Fetch monthly US CPI YoY")
    parser.add_argument("--us-pce", action="store_true", help="Fetch monthly US PCE and core PCE YoY")
    parser.add_argument("--real-yield", action="store_true", help="Fetch monthly US real 10-year yield (TIPS)")
    parser.add_argument("--gpr", action="store_true", help="Fetch monthly Geopolitical Risk Index")
    parser.add_argument("--gvz", action="store_true", help="Fetch monthly CBOE Gold ETF Volatility Index (GVZ)")
    parser.add_argument("--vix", action="store_true", help="Fetch monthly CBOE Volatility Index (VIX)")
    parser.add_argument("--cftc-managed-money", action="store_true", help="Fetch CFTC gold managed-money net positioning")
    parser.add_argument("--gold-etf-flows", action="store_true", help="Fetch monthly global gold ETF flows (tonnes)")
    parser.add_argument("--btc", action="store_true", help="Fetch daily BTC/USD price")
    parser.add_argument("--xau", action="store_true", help="Fetch monthly XAU/USD (gold spot) price")
    parser.add_argument("--comex-gold", action="store_true", help="Fetch monthly COMEX gold futures (GC) price, USD/oz")
    parser.add_argument("--daily-series", action="store_true", help="Save daily XAU OHLC with market-implied Fed rates")
    parser.add_argument("--xag", action="store_true", help="Fetch monthly XAG/USD (silver spot) price")
    parser.add_argument("--copper", action="store_true", help="Fetch monthly COMEX copper (HG) price")
    parser.add_argument("--oil", action="store_true", help="Fetch monthly NYMEX WTI crude oil (CL) price, USD/bbl")
    parser.add_argument("--brent", action="store_true", help="Fetch monthly ICE Brent crude oil (OIL) price, USD/bbl")
    parser.add_argument("--world-crude-oil-production", action="store_true", help="Fetch monthly world crude oil production (EIA, thousand barrels/day)")
    parser.add_argument("--au9999", action="store_true", help="Fetch monthly SGE Au99.99 gold price (CNY/g)")
    parser.add_argument("--china-cb-gold-purchases", action="store_true", help="Fetch monthly Chinese central bank net gold purchases (tonnes)")
    parser.add_argument("--cb-demand", action="store_true", help="Fetch quarterly central-bank gold demand (tonnes)")
    parser.add_argument(
        "--central-bank-reserves",
        action="store_true",
        help="Fetch IMF COFER world foreign-exchange reserves (USD billions)",
    )
    parser.add_argument("--gold-production", action="store_true", help="Fetch annual global mine gold production (tonnes), spread monthly")
    parser.add_argument("--nasdaq", action="store_true", help="Fetch monthly NASDAQ Composite index")
    parser.add_argument("--fed-rates", action="store_true", help="Fetch monthly Fed Funds rate")
    parser.add_argument("--iorb", action="store_true", help="Fetch monthly interest rate on reserve balances (IORB)")
    parser.add_argument("--walcl", action="store_true", help="Fetch monthly Federal Reserve total assets (FRED WALCL, USD bn)")
    parser.add_argument(
        "--fed-market-implied",
        action="store_true",
        help="Fetch CME-derived market-implied Fed rate path (Atlanta Fed MPT)",
    )
    parser.add_argument(
        "--fed-cleveland",
        action="store_true",
        help="Fetch historical Fed Funds rates and current Cleveland Fed policy rule projections",
    )
    parser.add_argument("--china-lpr", action="store_true", help="Fetch monthly China 1-year Loan Prime Rate (LPR)")
    parser.add_argument("--gdp-growth", action="store_true", help="Fetch official quarterly real GDP YoY growth for China, US, Japan and EU")
    parser.add_argument("--fund-010990", action="store_true", help="Fetch monthly NAV of China fund 010990")
    parser.add_argument("--fund-020650", action="store_true", help="Fetch monthly NAV of China fund 020650")
    parser.add_argument("--fund-025832", action="store_true", help="Fetch monthly NAV of China fund 025832")
    parser.add_argument("--fund-023638", action="store_true", help="Fetch monthly NAV of China fund 023638")
    parser.add_argument("--fund-011148", action="store_true", help="Fetch monthly NAV of China fund 011148")
    parser.add_argument("--usd-cny", action="store_true", help="Fetch monthly USD/CNY exchange rate")
    parser.add_argument("--usd-cny-daily", action="store_true", help="Fetch daily USD/CNY exchange rate")
    parser.add_argument("--twexb", action="store_true", help="Fetch monthly Broad Trade-Weighted USD Index (FRED DTWEXBGS)")
    parser.add_argument("--zijin", action="store_true", help="Fetch monthly Zijin Mining (601899.SH) stock price")
    parser.add_argument("--tencent", action="store_true", help="Fetch monthly Tencent HK (0700.HK) stock price")
    parser.add_argument("--cac40", action="store_true", help="Fetch monthly CAC 40 index")
    parser.add_argument("--dax", action="store_true", help="Fetch monthly DAX index")
    parser.add_argument("--sp500", action="store_true", help="Fetch monthly S&P 500 index")
    parser.add_argument("--nikkei", action="store_true", help="Fetch monthly Nikkei 225 index")
    parser.add_argument("--shanghai", action="store_true", help="Fetch monthly Shanghai Composite index")
    parser.add_argument("--kospi", action="store_true", help="Fetch monthly KOSPI index")
    parser.add_argument("--hsi", action="store_true", help="Fetch monthly Hang Seng Index")
    args = parser.parse_args()

    if args.symbols:
        list_gold_symbols()
    elif args.cac40:
        fetch_cac40()
    elif args.dax:
        fetch_dax()
    elif args.sp500:
        fetch_sp500()
    elif args.nikkei:
        fetch_nikkei()
    elif args.shanghai:
        fetch_shanghai()
    elif args.kospi:
        fetch_kospi()
    elif args.hsi:
        fetch_hsi()
    elif args.nasdaq:
        fetch_nasdaq()
    elif args.fed_rates:
        fetch_fed_rates()
    elif args.iorb:
        fetch_iorb()
    elif args.walcl:
        fetch_walcl()
    elif args.fed_market_implied:
        fetch_fed_rate_market_implied()
    elif args.fed_cleveland:
        fetch_fed_rate_cleveland()
    elif args.china_lpr:
        fetch_china_lpr()
    elif args.gdp_growth:
        fetch_gdp_growth()
    elif args.fund_010990:
        fetch_fund_010990()
    elif args.fund_020650:
        fetch_fund_020650()
    elif args.fund_025832:
        fetch_fund_025832()
    elif args.fund_023638:
        fetch_fund_023638()
    elif args.fund_011148:
        fetch_fund_011148()
    elif args.china_cb_gold_purchases:
        fetch_china_cb_gold_purchases()
    elif args.cb_demand:
        fetch_cb_demand()
    elif args.central_bank_reserves:
        fetch_central_bank_reserves()
    elif args.gold_production:
        fetch_gold_mine_production()
    elif args.btc:
        fetch_btc()
    elif args.xau:
        fetch_xau()
    elif args.comex_gold:
        fetch_comex_gold()
    elif args.daily_series:
        fetch_daily_series()
    elif args.xag:
        fetch_xag()
    elif args.copper:
        fetch_copper()
    elif args.oil:
        fetch_oil()
    elif args.brent:
        fetch_brent()
    elif args.world_crude_oil_production:
        fetch_world_crude_oil_production()
    elif args.au9999:
        fetch_au9999()
    elif args.gpr:
        fetch_gpr()
    elif args.gvz:
        fetch_gvz()
    elif args.vix:
        fetch_vix()
    elif args.cftc_managed_money:
        fetch_cftc_managed_money()
    elif args.gold_etf_flows:
        fetch_gold_etf_flows()
    elif args.us_cpi:
        fetch_us_cpi()
    elif args.us_pce:
        fetch_us_pce()
    elif args.real_yield:
        fetch_us_real_yield()
    elif args.usd_index:
        fetch_usd_index(args.monthly, args.output or "usd_index.csv")
    elif args.tencent:
        fetch_tencent()
    elif args.usd_cny:
        fetch_usd_cny()
    elif args.usd_cny_daily:
        fetch_usd_cny_daily()
    elif args.twexb:
        fetch_twexb()
    elif args.zijin:
        fetch_zijin()
    else:
        update_all()