"""Fast, deterministic 12-year synthetic bitemporal PIT Parquet lake generator."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter

from cupel.data.pit_store import (
    PITStore,
    decision_timestamp_utc,
    next_trading_day_open_utc,
)
from cupel.schemas import (
    ACTION_COLUMNS,
    EVENT_COLUMNS,
    FUNDAMENTAL_COLUMNS,
    HEDGE_TICKER,
    MACRO_COLUMNS,
    PRICE_COLUMNS,
    SP500_COLUMNS,
    TABLE_ACTIONS,
    TABLE_EVENTS,
    TABLE_FUNDAMENTALS,
    TABLE_MACRO,
    TABLE_PRICES,
    TABLE_SP500,
    TABLE_TICKERS,
    TICKER_COLUMNS,
    TRACK_B_ETFS,
)

SECTORS: tuple[str, ...] = (
    "Technology",
    "Financials",
    "Healthcare",
    "Industrials",
    "Consumer Discretionary",
    "Energy",
    "Materials",
    "Utilities",
)

SECTOR_INDUSTRIES: dict[str, str] = {
    "Technology": "Software & Semiconductors",
    "Financials": "Diversified Financials",
    "Healthcare": "Biotechnology & Devices",
    "Industrials": "Aerospace & Machinery",
    "Consumer Discretionary": "Retail & Consumer Services",
    "Energy": "Integrated Oil & Gas",
    "Materials": "Metals & Mining",
    "Utilities": "Electric Utilities",
}

TRACK_B_ETF_META: dict[str, tuple[str, str, str]] = {
    "EZA": ("iShares MSCI South Africa ETF", "Materials", "Africa/EM Equity ETF"),
    "AFK": ("VanEck Africa Index ETF", "Financials", "Africa/EM Equity ETF"),
    "GLD": ("SPDR Gold Shares", "Materials", "Precious Metals ETF"),
    "DBC": ("Invesco DB Commodity Index", "Energy", "Broad Commodities ETF"),
    "DBA": ("Invesco DB Agriculture Fund", "Materials", "Agriculture ETF"),
    "EWZ": ("iShares MSCI Brazil ETF", "Financials", "EM Commodity Equity ETF"),
}


def _trading_calendar(start_year: int, end_year: int) -> list[date]:
    start_d = date(start_year, 1, 1)
    end_d = date(end_year, 12, 31)
    all_dates = pl.date_range(start_d, end_d, interval="1d", eager=True)
    weekdays = all_dates.filter(all_dates.dt.weekday() <= 5)
    return weekdays.to_list()


def _quarter_ends(start_year: int, end_year: int) -> list[date]:
    quarters: list[date] = []
    for y in range(start_year - 1, end_year + 1):
        quarters.extend(
            [
                date(y, 3, 31),
                date(y, 6, 30),
                date(y, 9, 30),
                date(y, 12, 31),
            ]
        )
    return quarters


def generate_synthetic_pit_lake(
    data_dir: Path | str,
    *,
    seed: int = 42,
    n_equities: int = 60,
    start_year: int = 2013,
    end_year: int = 2025,
) -> PITStore:
    """Generate a fast (<3s), realistic 12-year PIT Parquet lake for Phase 0-4 development & tests.

    Includes:
      - `n_equities` US equities across 8 GICS sectors, including 10 delisted/bankrupt tickers
        with pre-delist drawdowns and terminal return bars.
      - `SPY` hedge ETF and 6 Track B Africa/EM/commodity ETFs (`EZA`, `AFK`, `GLD`, `DBC`, `DBA`,
        `EWZ`).
      - Genuine factor structure (momentum, value, quality, low-vol, sector beta) so Phase 1 GBDTs
        have learnable out-of-sample alpha.
      - Quarterly `ARQ` fundamentals with 25-45 day reporting lags (`available_time`) and subsequent
        restatements on a subset of tickers.
      - Historical `SP500` membership intervals (adds & drops) and corporate `ACTIONS`.
      - Vintage ALFRED macro series (`CPIAUCSL`, `UNRATE`, `DFF`, `T10Y2Y`, `VIXCLS`) with lags.
    """
    rng = np.random.default_rng(seed)
    store = PITStore(data_dir)

    dates = _trading_calendar(start_year, end_year)
    n_days = len(dates)
    dates_arr = np.array(dates, dtype=object)
    years_arr = np.array([d.year for d in dates], dtype=np.int32)
    months_arr = np.array([d.month for d in dates], dtype=np.int32)
    decision_ts_list = [decision_timestamp_utc(d) for d in dates]

    # Pre-built Polars series sliced cheaply per security (avoids repeated Python datetime boxing)
    dates_series = pl.Series("date", dates, dtype=pl.Date)
    decision_ts_series = pl.Series("event_time", decision_ts_list, dtype=pl.Datetime("us", "UTC"))

    # 1. Market (SPY) + 8 sector factors + commodity/EM factor
    mkt_vol = np.full(n_days, 0.009, dtype=np.float64)
    mkt_vol[(years_arr == 2020) & ((months_arr == 3) | (months_arr == 4))] = 0.028
    mkt_vol[years_arr == 2022] = 0.014
    mkt_drift = np.where(years_arr == 2022, -0.0005, 0.00038)

    spy_ret = mkt_drift + mkt_vol * rng.standard_normal(n_days)
    sector_ret = 0.0055 * rng.standard_normal((len(SECTORS), n_days))
    commodity_factor = 0.0085 * rng.standard_normal(n_days)
    em_factor = 0.0090 * rng.standard_normal(n_days)

    # 2. Vectorized equity latent factors & returns across all equities simultaneously
    n_delisted = min(10, max(1, n_equities // 6))
    delist_day_slots = np.linspace(
        int(n_days * 0.18), int(n_days * 0.88), num=n_delisted, dtype=int
    )
    delist_indices_map: dict[int, int] = {k: int(delist_day_slots[k]) for k in range(n_delisted)}

    n_late_adds = min(10, max(0, n_equities - n_delisted - 15))
    late_add_start_idx = n_equities - n_late_adds
    late_add_day_slots = (
        np.linspace(int(n_days * 0.15), int(n_days * 0.78), num=n_late_adds, dtype=int)
        if n_late_adds > 0
        else np.array([], dtype=int)
    )

    sector_indices = np.arange(n_equities) % len(SECTORS)
    beta_mkt = rng.uniform(0.75, 1.35, size=n_equities)
    beta_sec = rng.uniform(0.45, 1.05, size=n_equities)
    base_idio_vol = rng.uniform(0.011, 0.022, size=n_equities)
    low_vol_bonus = (0.016 - base_idio_vol) * 0.025

    # Fast vectorized AR(1) via scipy.signal.lfilter across axis=1
    q_innov = rng.normal(0.0, 0.045, size=(n_equities, n_days))
    q_innov[:, 0] = rng.normal(0.0, 1.0, size=n_equities)
    quality_z = lfilter([1.0], [1.0, -0.996], q_innov, axis=1)

    v_innov = rng.normal(0.0, 0.050, size=(n_equities, n_days))
    v_innov[:, 0] = rng.normal(0.0, 1.0, size=n_equities)
    value_z = lfilter([1.0], [1.0, -0.995], v_innov, axis=1)

    # Pre-delist distress drift & volatility ramp
    distress_drift = np.zeros((n_equities, n_days), dtype=np.float64)
    idio_vol = np.broadcast_to(base_idio_vol[:, None], (n_equities, n_days)).copy()
    for i, delist_idx in delist_indices_map.items():
        n_active = delist_idx + 1
        ramp_len = min(90, max(30, n_active // 4))
        distress_drift[i, n_active - ramp_len : n_active - 1] = -0.011
        distress_drift[i, n_active - 1] = float(rng.uniform(-0.38, -0.22))
        idio_vol[i, n_active - ramp_len : n_active] = base_idio_vol[i] * 2.1
        quality_z[i, n_active - ramp_len : n_active] -= np.linspace(0.5, 2.8, ramp_len)

    # Base factor return component (market + sector + quality + value + low-vol + distress + noise)
    base_rets = (
        beta_mkt[:, None] * spy_ret[None, :]
        + beta_sec[:, None] * sector_ret[sector_indices, :]
        + 0.00028 * np.tanh(quality_z)
        + 0.00024 * np.tanh(value_z)
        + low_vol_bonus[:, None]
        + distress_drift
        + idio_vol * rng.standard_normal((n_equities, n_days))
    )

    # Add path-dependent momentum (63d-5d) and short-term reversal (5d) in O(n_days) vector ops
    rets_all = np.empty((n_equities, n_days), dtype=np.float64)
    cum_rets = np.zeros((n_equities, n_days + 1), dtype=np.float64)
    for t in range(n_days):
        mom_sig = np.clip(cum_rets[:, t - 5] - cum_rets[:, t - 63], -0.4, 0.4) if t >= 63 else 0.0
        rev_sig = np.clip(cum_rets[:, t] - cum_rets[:, t - 5], -0.15, 0.15) if t >= 5 else 0.0
        r_t = np.clip(base_rets[:, t] + 0.00055 * mom_sig - 0.0012 * rev_sig, -0.60, 0.45)
        rets_all[:, t] = r_t
        cum_rets[:, t + 1] = cum_rets[:, t] + r_t

    init_prices = rng.uniform(25.0, 180.0, size=n_equities)
    base_vols = rng.uniform(400_000.0, 6_000_000.0, size=n_equities)
    base_shares_all = rng.uniform(40e6, 500e6, size=n_equities)

    tickers_rows: list[dict[str, object]] = []
    sp500_rows: list[dict[str, object]] = []
    action_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    price_frames: list[pl.DataFrame] = []
    fund_rows: list[dict[str, object]] = []

    quarter_ends = _quarter_ends(start_year, end_year)
    start_ts_utc = datetime(start_year, 1, 1, tzinfo=UTC)

    for i in range(n_equities):
        perm = 100001 + i
        sector = SECTORS[int(sector_indices[i])]
        industry = SECTOR_INDUSTRIES[sector]
        is_delisted = i in delist_indices_map
        delist_idx = delist_indices_map.get(i, n_days - 1)
        n_active = delist_idx + 1
        ticker = f"DLST{i + 1:02d}" if is_delisted else f"EQ{sector[:2].upper()}{i + 1:02d}"

        # SP500 membership events
        if i >= late_add_start_idx:
            add_slot = int(late_add_day_slots[i - late_add_start_idx])
            add_date = dates[add_slot]
            sp500_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "date": add_date,
                    "action": "added",
                    "event_time": datetime.combine(add_date, time(0, 0), tzinfo=UTC),
                    "available_time": decision_ts_list[add_slot],
                }
            )
        else:
            sp500_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "date": dates[0],
                    "action": "added",
                    "event_time": start_ts_utc,
                    "available_time": decision_ts_list[0],
                }
            )
            if is_delisted and delist_idx + 1 < n_days:
                rem_date = dates[delist_idx + 1]
                sp500_rows.append(
                    {
                        "permaticker": perm,
                        "ticker": ticker,
                        "date": rem_date,
                        "action": "removed",
                        "event_time": datetime.combine(rem_date, time(0, 0), tzinfo=UTC),
                        "available_time": decision_ts_list[delist_idx + 1],
                    }
                )

        close_adj = np.maximum(init_prices[i] * np.exp(cum_rets[i, 1 : n_active + 1]), 0.50)

        # Corporate actions: optional 2-for-1 split and quarterly dividends
        adj_factor = np.ones(n_active, dtype=np.float64)
        if not is_delisted and i % 6 == 0 and n_active > 500:
            split_idx = int(n_active * rng.uniform(0.35, 0.70))
            split_ratio = 2.0
            adj_factor[:split_idx] *= 1.0 / split_ratio
            action_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "date": dates[split_idx],
                    "action": "split",
                    "value": split_ratio,
                    "event_time": decision_ts_list[split_idx],
                    "available_time": decision_ts_list[split_idx],
                }
            )

        if i % 3 != 2:
            for div_idx in range(60, n_active - 5, 63):
                div_rate = 0.004
                adj_factor[:div_idx] *= 1.0 - div_rate
                div_cash = float(round((close_adj[div_idx] / adj_factor[div_idx]) * div_rate, 4))
                action_rows.append(
                    {
                        "permaticker": perm,
                        "ticker": ticker,
                        "date": dates[div_idx],
                        "action": "dividend",
                        "value": max(div_cash, 0.01),
                        "event_time": decision_ts_list[div_idx],
                        "available_time": decision_ts_list[div_idx],
                    }
                )

        if is_delisted:
            action_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "date": dates[delist_idx],
                    "action": "delisted",
                    "value": float(round(close_adj[delist_idx], 4)),
                    "event_time": decision_ts_list[delist_idx],
                    "available_time": decision_ts_list[delist_idx],
                }
            )

        close_unadj = close_adj / adj_factor
        intraday_spread = np.abs(rng.normal(0.006, 0.003, size=n_active))
        open_px = np.maximum(close_adj * (1.0 + rng.normal(0.0, 0.004, size=n_active)), 0.10)
        high_px = np.maximum(open_px, close_adj) * (1.0 + intraday_spread)
        low_px = np.maximum(np.minimum(open_px, close_adj) * (1.0 - intraday_spread), 0.05)
        volume = np.maximum(base_vols[i] * np.exp(rng.normal(0.0, 0.35, size=n_active)), 10_000.0)

        ev_slice = decision_ts_series.slice(0, n_active)
        price_frames.append(
            pl.DataFrame(
                {
                    "permaticker": np.full(n_active, perm, dtype=np.int64),
                    "ticker": pl.repeat(ticker, n_active, eager=True),
                    "date": dates_series.slice(0, n_active),
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_adj,
                    "volume": volume,
                    "closeadj": close_adj,
                    "closeunadj": close_unadj,
                    "adj_factor": adj_factor,
                    "event_time": ev_slice,
                    "available_time": ev_slice.alias("available_time"),
                }
            )
        )

        # Listing snapshot: delist status and lastpricedate are unknown at inception.
        tickers_rows.append(
            {
                "permaticker": perm,
                "ticker": ticker,
                "name": f"Cupel Synthetic {sector} Corp {i + 1}",
                "sector": sector,
                "industry": industry,
                "category": "Domestic Common Stock",
                "isdelisted": False,
                "firstpricedate": dates[0],
                "lastpricedate": None,
                "event_time": start_ts_utc,
                "available_time": start_ts_utc,
            }
        )
        if is_delisted:
            delist_ts = decision_ts_list[delist_idx]
            tickers_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "name": f"Cupel Synthetic {sector} Corp {i + 1}",
                    "sector": sector,
                    "industry": industry,
                    "category": "Domestic Common Stock",
                    "isdelisted": True,
                    "firstpricedate": dates[0],
                    "lastpricedate": dates[delist_idx],
                    "event_time": delist_ts,
                    "available_time": delist_ts,
                }
            )

        # Historical 8-K fixtures: one filing about every quarter, visible T+1 open.
        for ev_idx in range(40, n_active - 2, 63):
            filing_date = dates[ev_idx]
            positive = (i + ev_idx) % 2 == 0
            event_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "date": filing_date,
                    "eventcodes": "2.02" if positive else "8.01",
                    "event_text": (
                        "Item 2.02: Strong quarterly revenue growth beat consensus "
                        "and raised guidance."
                        if positive
                        else "Item 8.01: Company reaffirmed full-year margin outlook "
                        "with steady demand."
                    ),
                    "event_time": decision_ts_list[ev_idx],
                    "available_time": next_trading_day_open_utc(filing_date),
                }
            )

        # Quarterly ARQ fundamentals with 25-45 day reporting lags + restatements on subset
        base_shares = float(base_shares_all[i])
        last_active_date = dates[delist_idx]
        has_restatements = i % 4 == 0

        q_idx = 0
        for q_end in quarter_ends:
            if q_end > last_active_date:
                break
            lag_days = int(rng.integers(25, 46))
            datekey = q_end + timedelta(days=lag_days)
            if datekey > last_active_date:
                continue
            day_pos = min(n_active - 1, max(0, int(np.searchsorted(dates_arr[:n_active], q_end))))
            px_here = float(close_adj[day_pos])
            mcap = px_here * base_shares
            q_val = float(quality_z[i, day_pos])
            v_val = float(value_z[i, day_pos])

            ebitda_margin = float(
                np.clip(0.18 + 0.05 * np.tanh(q_val) + rng.normal(0, 0.015), 0.02, 0.45)
            )
            earn_yield_q = float(
                np.clip(0.015 + 0.008 * np.tanh(v_val) + rng.normal(0, 0.003), -0.02, 0.06)
            )
            netinc = mcap * earn_yield_q
            revenue = max(mcap * float(rng.uniform(0.10, 0.35)), 1e7)
            ebitda = revenue * ebitda_margin
            equity = max(mcap * float(np.clip(0.35 + 0.12 * np.tanh(v_val), 0.08, 1.2)), 1e7)
            debt = max(equity * float(np.clip(0.65 - 0.18 * np.tanh(q_val), 0.05, 3.0)), 0.0)
            fcf = netinc * float(rng.uniform(0.75, 1.15))

            ev_ts = decision_timestamp_utc(q_end)
            avail_ts = next_trading_day_open_utc(datekey)
            if avail_ts < ev_ts:
                avail_ts = ev_ts

            fund_rows.append(
                {
                    "permaticker": perm,
                    "ticker": ticker,
                    "dimension": "ARQ",
                    "calendardate": q_end,
                    "reportperiod": q_end,
                    "datekey": datekey,
                    "revenue": round(revenue, 2),
                    "netinc": round(netinc, 2),
                    "ebitda": round(ebitda, 2),
                    "equity": round(equity, 2),
                    "debt": round(debt, 2),
                    "fcf": round(fcf, 2),
                    "shareswa": round(base_shares, 2),
                    "event_time": ev_ts,
                    "available_time": avail_ts,
                }
            )

            if has_restatements and q_idx % 4 == 1:
                restate_delay = int(rng.integers(35, 85))
                restate_datekey = datekey + timedelta(days=restate_delay)
                if restate_datekey <= last_active_date:
                    restate_factor = float(rng.choice([0.91, 0.94, 1.05]))
                    restate_avail = next_trading_day_open_utc(restate_datekey)
                    fund_rows.append(
                        {
                            "permaticker": perm,
                            "ticker": ticker,
                            "dimension": "ARQ",
                            "calendardate": q_end,
                            "reportperiod": q_end,
                            "datekey": restate_datekey,
                            "revenue": round(revenue * restate_factor, 2),
                            "netinc": round(netinc * restate_factor, 2),
                            "ebitda": round(ebitda * restate_factor, 2),
                            "equity": round(equity * (0.5 + 0.5 * restate_factor), 2),
                            "debt": round(debt, 2),
                            "fcf": round(fcf * restate_factor, 2),
                            "shareswa": round(base_shares, 2),
                            "event_time": ev_ts,
                            "available_time": restate_avail,
                        }
                    )
            q_idx += 1

    # 3. SPY hedge ETF + 6 Track B Africa/EM/commodity ETFs
    etf_specs: list[tuple[int, str, str, str, str, np.ndarray]] = [
        (
            200001,
            HEDGE_TICKER,
            "SPDR S&P 500 ETF Trust",
            "Broad Market",
            "US Large Cap ETF",
            spy_ret,
        ),
    ]
    for offset, etf_sym in enumerate(TRACK_B_ETFS, start=1):
        name, sector, industry = TRACK_B_ETF_META[etf_sym]
        w_mkt = 0.55 if etf_sym in ("EZA", "AFK", "EWZ") else 0.15
        w_cmd = 0.65 if etf_sym in ("GLD", "DBC", "DBA") else 0.35
        w_em = 0.60 if etf_sym in ("EZA", "AFK", "EWZ") else 0.15
        etf_r = (
            0.00015
            + w_mkt * spy_ret
            + w_cmd * commodity_factor
            + w_em * em_factor
            + 0.0065 * rng.standard_normal(n_days)
        )
        etf_specs.append((200001 + offset, etf_sym, name, sector, industry, etf_r))

    for perm, sym, name, sector, industry, etf_r in etf_specs:
        init_px = 150.0 if sym == HEDGE_TICKER else float(rng.uniform(20.0, 140.0))
        close_adj = np.maximum(init_px * np.exp(np.cumsum(etf_r)), 1.0)
        spread = np.abs(rng.normal(0.004, 0.002, size=n_days))
        open_px = np.maximum(close_adj * (1.0 + rng.normal(0.0, 0.003, size=n_days)), 0.5)
        high_px = np.maximum(open_px, close_adj) * (1.0 + spread)
        low_px = np.maximum(np.minimum(open_px, close_adj) * (1.0 - spread), 0.25)
        vol = np.maximum(
            (65_000_000.0 if sym == HEDGE_TICKER else 2_500_000.0)
            * np.exp(rng.normal(0.0, 0.30, size=n_days)),
            50_000.0,
        )
        price_frames.append(
            pl.DataFrame(
                {
                    "permaticker": np.full(n_days, perm, dtype=np.int64),
                    "ticker": pl.repeat(sym, n_days, eager=True),
                    "date": dates_series,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_adj,
                    "volume": vol,
                    "closeadj": close_adj,
                    "closeunadj": close_adj,
                    "adj_factor": np.ones(n_days, dtype=np.float64),
                    "event_time": decision_ts_series,
                    "available_time": decision_ts_series.alias("available_time"),
                }
            )
        )
        tickers_rows.append(
            {
                "permaticker": perm,
                "ticker": sym,
                "name": name,
                "sector": sector,
                "industry": industry,
                "category": "ETF",
                "isdelisted": False,
                "firstpricedate": dates[0],
                "lastpricedate": None,
                "event_time": start_ts_utc,
                "available_time": start_ts_utc,
            }
        )

    # 4. Vintage ALFRED macro series (CPIAUCSL, UNRATE monthly; DFF, T10Y2Y, VIXCLS daily)
    macro_rows: list[dict[str, object]] = []
    cpi = 230.0
    unrate = 7.8
    for y in range(start_year - 1, end_year + 1):
        for m in range(1, 13):
            obs_d = date(y, m, 1)
            if obs_d > dates[-1]:
                continue
            cpi *= 1.0 + float(rng.normal(0.0022, 0.0018))
            unrate = float(np.clip(unrate + rng.normal(-0.03, 0.18), 3.4, 14.5))
            if y == 2020 and m == 4:
                unrate = 14.7
            elif y == 2020 and m >= 5:
                unrate = max(3.6, unrate - 1.2)

            pub_lag = int(rng.integers(12, 18))
            pub_date = (obs_d + timedelta(days=32)).replace(day=1) + timedelta(days=pub_lag - 1)
            ev_ts = datetime.combine(obs_d, time(0, 0), tzinfo=UTC)
            avail_ts = datetime.combine(pub_date, time(13, 30), tzinfo=UTC)

            for sid, val in (("CPIAUCSL", cpi), ("UNRATE", unrate)):
                macro_rows.append(
                    {
                        "series_id": sid,
                        "date": obs_d,
                        "value": round(val, 3),
                        "realtime_start": pub_date,
                        "event_time": ev_ts,
                        "available_time": avail_ts,
                    }
                )
                if m % 2 == 0:
                    rev_date = pub_date + timedelta(days=45)
                    rev_val = val * (1.0 + float(rng.normal(0.0, 0.003)))
                    macro_rows.append(
                        {
                            "series_id": sid,
                            "date": obs_d,
                            "value": round(rev_val, 3),
                            "realtime_start": rev_date,
                            "event_time": ev_ts,
                            "available_time": datetime.combine(rev_date, time(13, 30), tzinfo=UTC),
                        }
                    )

    # Daily macro series (DFF, T10Y2Y, VIXCLS) — available T+1 morning UTC
    target_dff = np.where(
        years_arr < 2016,
        0.15,
        np.where(years_arr < 2020, 2.2, np.where(years_arr < 2022, 0.1, 4.75)),
    )
    dff = np.round(
        np.maximum(
            lfilter([0.015], [1.0, -0.985], target_dff + rng.normal(0.0, 1.0, size=n_days)),
            0.05,
        ),
        3,
    )
    target_spread = np.where((years_arr == 2022) | (years_arr == 2023), -0.35, 1.2)
    t10y2y = np.round(
        lfilter([0.01], [1.0, -0.99], target_spread + rng.normal(0.0, 3.5, size=n_days)),
        3,
    )
    target_vix = np.where(
        (years_arr == 2020) & ((months_arr == 3) | (months_arr == 4)),
        48.0,
        np.where(years_arr == 2022, 26.0, 15.5),
    )
    vix = np.round(
        np.clip(
            lfilter([0.08], [1.0, -0.92], target_vix + rng.normal(0.0, 11.0, size=n_days)),
            9.5,
            82.0,
        ),
        2,
    )

    daily_cal_df = (
        pl.DataFrame({"date": dates_series})
        .with_columns(
            [
                (pl.col("date") + pl.duration(days=1)).alias("realtime_start"),
                pl.col("date").cast(pl.Datetime("us", "UTC")).alias("event_time"),
            ]
        )
        .with_columns(
            (
                pl.col("realtime_start").cast(pl.Datetime("us", "UTC"))
                + pl.duration(hours=13, minutes=30)
            ).alias("available_time")
        )
    )

    daily_macro_frames = [
        daily_cal_df.with_columns(
            [
                pl.lit(sid).alias("series_id"),
                pl.Series("value", arr),
            ]
        ).select(list(MACRO_COLUMNS))
        for sid, arr in (("DFF", dff), ("T10Y2Y", t10y2y), ("VIXCLS", vix))
    ]

    # 5. Assemble & persist all 6 tables with SHA-256 manifests
    prices_all = (
        pl.concat(price_frames, how="vertical")
        .select(list(PRICE_COLUMNS))
        .sort(["date", "permaticker"])
    )
    funds_all = (
        pl.DataFrame(fund_rows)
        .with_columns(
            [
                pl.col("calendardate").cast(pl.Date),
                pl.col("reportperiod").cast(pl.Date),
                pl.col("datekey").cast(pl.Date),
                pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            ]
        )
        .select(list(FUNDAMENTAL_COLUMNS))
        .sort(["permaticker", "available_time", "event_time"])
    )
    sp500_all = (
        pl.DataFrame(sp500_rows)
        .with_columns(
            [
                pl.col("date").cast(pl.Date),
                pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            ]
        )
        .select(list(SP500_COLUMNS))
        .sort(["date", "permaticker"])
    )
    actions_all = (
        pl.DataFrame(action_rows)
        .with_columns(
            [
                pl.col("date").cast(pl.Date),
                pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            ]
        )
        .select(list(ACTION_COLUMNS))
        .sort(["date", "permaticker"])
    )
    tickers_all = (
        pl.DataFrame(tickers_rows)
        .with_columns(
            [
                pl.col("firstpricedate").cast(pl.Date),
                pl.col("lastpricedate").cast(pl.Date),
                pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            ]
        )
        .select(list(TICKER_COLUMNS))
        .sort(["permaticker", "available_time"])
    )
    events_all = (
        pl.DataFrame(event_rows)
        .with_columns(
            [
                pl.col("date").cast(pl.Date),
                pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            ]
        )
        .select(list(EVENT_COLUMNS))
        .sort(["date", "permaticker"])
    )
    monthly_macro_df = (
        pl.DataFrame(macro_rows)
        .with_columns(
            [
                pl.col("date").cast(pl.Date),
                pl.col("realtime_start").cast(pl.Date),
                pl.col("event_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
                pl.col("available_time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"),
            ]
        )
        .select(list(MACRO_COLUMNS))
    )
    macro_all = (
        pl.concat([monthly_macro_df, *daily_macro_frames], how="vertical")
        .select(list(MACRO_COLUMNS))
        .sort(["series_id", "date", "available_time"])
    )

    store.write_table(TABLE_TICKERS, tickers_all)
    store.write_table(TABLE_SP500, sp500_all)
    store.write_table(TABLE_ACTIONS, actions_all)
    store.write_table(TABLE_PRICES, prices_all)
    store.write_table(TABLE_FUNDAMENTALS, funds_all)
    store.write_table(TABLE_MACRO, macro_all)
    store.write_table(TABLE_EVENTS, events_all)
    return store
