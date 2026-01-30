# app.py
# Streamlit one-pager: Gold + USD/MYR dashboard for Malaysia digital-gold investors
# Data source: Yahoo Finance via yfinance (no DB)
# Upgrade: Zoomed (dynamic) y-axis charts for MYR/gram + USD/MYR so fluctuations are obvious.
# Note: Educational only, not financial advice.

import math
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import yfinance as yf
import altair as alt

# ----------------------------
# CONFIG
# ----------------------------
st.set_page_config(
    page_title="Digital Gold (MY) — Gold + USD/MYR",
    page_icon="🪙",
    layout="wide",
)

OZ_TO_GRAM = 31.1034768

DEFAULT_GOLD_TICKER = "GC=F"            # Gold futures on Yahoo Finance (USD/oz)
DEFAULT_FX_TICKER_PRIMARY = "USDMYR=X"  # USD/MYR
DEFAULT_FX_TICKER_FALLBACK = "MYR=X"    # sometimes also works for USD/MYR

PRESETS = {
    "1M (daily)": dict(period="1mo", interval="1d"),
    "3M (daily)": dict(period="3mo", interval="1d"),
    "6M (daily)": dict(period="6mo", interval="1d"),
    "1Y (daily)": dict(period="1y", interval="1d"),
    "5D (15m)":   dict(period="5d", interval="15m"),
    "1D (5m)":    dict(period="1d", interval="5m"),
}

# ----------------------------
# HELPERS
# ----------------------------
def _pct_change(a, b):
    if a is None or b is None or a == 0:
        return None
    return (b / a - 1.0) * 100.0

def _fmt(x, digits=4, suffix=""):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:,.{digits}f}{suffix}"

def _fmt_pct(x, digits=2):
    if x is None:
        return "—"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:,.{digits}f}%"

@st.cache_data(ttl=60)
def fetch_ohlc(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep].copy()
    df.index = pd.to_datetime(df.index)
    return df

def fetch_fx(period: str, interval: str) -> tuple[str, pd.DataFrame]:
    df = fetch_ohlc(DEFAULT_FX_TICKER_PRIMARY, period, interval)
    if not df.empty:
        return DEFAULT_FX_TICKER_PRIMARY, df
    df2 = fetch_ohlc(DEFAULT_FX_TICKER_FALLBACK, period, interval)
    return DEFAULT_FX_TICKER_FALLBACK, df2

def compute_indicators(gold: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    if gold.empty or fx.empty:
        return pd.DataFrame()

    df = pd.DataFrame(
        {"gold_usd_oz": gold["Close"], "usdmyr": fx["Close"]}
    ).dropna()

    df["gold_myr_gram"] = (df["gold_usd_oz"] * df["usdmyr"]) / OZ_TO_GRAM
    df["ret_gold_myr_g"] = df["gold_myr_gram"].pct_change()
    df["ret_usdmyr"] = df["usdmyr"].pct_change()

    df["ma_20"] = df["gold_myr_gram"].rolling(20).mean()
    df["ma_50"] = df["gold_myr_gram"].rolling(50).mean()

    return df

def correlation_last_n(df: pd.DataFrame, n=60):
    d = df.dropna(subset=["ret_gold_myr_g", "ret_usdmyr"]).tail(n)
    if len(d) < 10:
        return None
    return float(d["ret_gold_myr_g"].corr(d["ret_usdmyr"]))

def realized_vol_annualized(df: pd.DataFrame, col: str, n=60):
    d = df.dropna(subset=[col]).tail(n)
    if len(d) < 10:
        return None
    vol = float(d[col].std())
    if math.isnan(vol):
        return None
    return float(vol * math.sqrt(252) * 100.0)

# ----------------------------
# CHARTS (ZOOMED AXIS)
# ----------------------------
def zoom_line_chart(
    series: pd.Series,
    title: str,
    height: int = 240,
    pad_pct: float = 0.015,
    value_format: str = ",.4f",
):
    s = series.dropna()
    if s.empty:
        st.info("No data to chart.")
        return

    y_min = float(s.min())
    y_max = float(s.max())
    span = max(y_max - y_min, 1e-9)
    pad = span * float(pad_pct)

    d = s.to_frame("value").reset_index()
    d.columns = ["ts", "value"]

    ch = (
        alt.Chart(d)
        .mark_line()
        .encode(
            x=alt.X("ts:T", title=None),
            y=alt.Y(
                "value:Q",
                title=None,
                scale=alt.Scale(domain=[y_min - pad, y_max + pad], zero=False),
            ),
            tooltip=[
                alt.Tooltip("ts:T", title="Time"),
                alt.Tooltip("value:Q", title=title, format=value_format),
            ],
        )
        .properties(height=height, title=title)
        .interactive()
    )
    st.altair_chart(ch, use_container_width=True)

def zoom_multi_line_chart(
    df: pd.DataFrame,
    cols: list[str],
    title: str,
    height: int = 320,
    pad_pct: float = 0.015,
    value_format: str = ",.2f",
):
    d = df[cols].dropna().copy()
    if d.empty:
        st.info("No data to chart.")
        return

    y_min = float(d.min().min())
    y_max = float(d.max().max())
    span = max(y_max - y_min, 1e-9)
    pad = span * float(pad_pct)

    d = d.reset_index().rename(columns={"index": "ts"})
    long = d.melt("ts", var_name="series", value_name="value")

    ch = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("ts:T", title=None),
            y=alt.Y(
                "value:Q",
                title=None,
                scale=alt.Scale(domain=[y_min - pad, y_max + pad], zero=False),
            ),
            color=alt.Color("series:N", title=None),
            tooltip=[
                alt.Tooltip("ts:T", title="Time"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("value:Q", title="Value", format=value_format),
            ],
        )
        .properties(height=height, title=title)
        .interactive()
    )
    st.altair_chart(ch, use_container_width=True)

# ----------------------------
# SIDEBAR
# ----------------------------
st.sidebar.title("🪙 Digital Gold (MY)")

preset = st.sidebar.selectbox("Timeframe", list(PRESETS.keys()), index=0)
period = PRESETS[preset]["period"]
interval = PRESETS[preset]["interval"]

gold_ticker = st.sidebar.text_input("Gold ticker (Yahoo Finance)", value=DEFAULT_GOLD_TICKER)
refresh_sec = st.sidebar.number_input("Auto-refresh (seconds)", min_value=0, max_value=3600, value=60, step=10)
show_debug = st.sidebar.checkbox("Show debug tables", value=False)

st.sidebar.divider()
st.sidebar.subheader("Chart zoom")
zoom_pad = st.sidebar.slider("Y padding (%)", 0.2, 5.0, 1.5, 0.1) / 100.0
st.sidebar.caption("Lower padding = tighter axis = more visible fluctuations.")

st.sidebar.caption(
    "Tip: If intraday fails/empties, switch to a daily preset.\n"
    "Yahoo intraday history is limited."
)

# Auto-refresh (simple full-page refresh)
if refresh_sec and refresh_sec > 0:
    st.markdown(f"<meta http-equiv='refresh' content='{int(refresh_sec)}'>", unsafe_allow_html=True)

# ============================================================
# TABS (ADD NEW TAB ONLY — OVERVIEW TAB UNCHANGED)
# ============================================================
tab_overview, tab_intraday = st.tabs(["📈 Overview", "⏱️ Today Monitor"])

# ----------------------------
# TAB 1 — OVERVIEW (DO NOT TOUCH)
# ----------------------------
with tab_overview:
    # ----------------------------
    # DATA LOAD
    # ----------------------------
    with st.spinner("Pulling live data from Yahoo Finance…"):
        gold_df = fetch_ohlc(gold_ticker, period, interval)
        fx_ticker_used, fx_df = fetch_fx(period, interval)
        df = compute_indicators(gold_df, fx_df)

    # ----------------------------
    # HEADER
    # ----------------------------
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    st.title("Gold + USD/MYR — Malaysia Digital Gold Dashboard")
    st.caption(f"Last refresh: {now_utc} • Source: Yahoo Finance via yfinance • Gold={gold_ticker} • FX={fx_ticker_used}")

    if df.empty:
        st.error("No data returned. Try a daily timeframe preset or check your network/VPN.")
        st.stop()

    # ----------------------------
    # TOP METRICS
    # ----------------------------
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else None

    gold_usd_now = float(last["gold_usd_oz"])
    usdmyr_now = float(last["usdmyr"])
    gold_myr_g_now = float(last["gold_myr_gram"])

    gold_usd_prev = float(prev["gold_usd_oz"]) if prev is not None else None
    usdmyr_prev = float(prev["usdmyr"]) if prev is not None else None
    gold_myr_g_prev = float(prev["gold_myr_gram"]) if prev is not None else None

    delta_gold_usd = _pct_change(gold_usd_prev, gold_usd_now)
    delta_usdmyr = _pct_change(usdmyr_prev, usdmyr_now)
    delta_gold_myr_g = _pct_change(gold_myr_g_prev, gold_myr_g_now)

    look7 = df.iloc[-8] if len(df) >= 8 else None
    look30 = df.iloc[-31] if len(df) >= 31 else None
    chg7 = _pct_change(float(look7["gold_myr_gram"]) if look7 is not None else None, gold_myr_g_now)
    chg30 = _pct_change(float(look30["gold_myr_gram"]) if look30 is not None else None, gold_myr_g_now)

    corr60 = correlation_last_n(df, n=60)
    vol60 = realized_vol_annualized(df, "ret_gold_myr_g", n=60)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Gold (USD/oz)", _fmt(gold_usd_now, 2), _fmt_pct(delta_gold_usd))
    m2.metric("USD/MYR", _fmt(usdmyr_now, 4), _fmt_pct(delta_usdmyr))
    m3.metric("Gold (MYR/gram)", _fmt(gold_myr_g_now, 2), _fmt_pct(delta_gold_myr_g))
    m4.metric("Gold MYR/g (≈7 bars)", _fmt_pct(chg7), "")
    m5.metric("Gold MYR/g (≈30 bars)", _fmt_pct(chg30), "")
    m6.metric("Vol (60 bars, ann.)", _fmt(vol60, 2, "%"), "")

    # ----------------------------
    # CHARTS
    # ----------------------------
    left, right = st.columns([2, 1])

    with left:
        st.subheader("Gold in MYR per gram (zoomed to show fluctuations)")
        zoom_line_chart(df["gold_myr_gram"], "Gold (MYR/gram)", height=320, pad_pct=zoom_pad, value_format=",.2f")

        st.caption("Moving averages (context)")
        zoom_multi_line_chart(df, ["ma_20", "ma_50"], "MA20 / MA50", height=180, pad_pct=zoom_pad, value_format=",.2f")

        st.subheader("Drivers (zoomed)")
        c1, c2 = st.columns(2)
        with c1:
            zoom_line_chart(df["gold_usd_oz"], "Gold (USD/oz)", height=240, pad_pct=zoom_pad, value_format=",.2f")
        with c2:
            zoom_line_chart(df["usdmyr"], "USD/MYR", height=240, pad_pct=zoom_pad, value_format=",.4f")

    with right:
        st.subheader("Quick read (not advice)")
        trend = None
        if not pd.isna(last.get("ma_20")):
            trend = "Bullish bias" if gold_myr_g_now > float(last["ma_20"]) else "Bearish / cooling"

        st.write("**Regime**")
        st.write(f"- **Trend vs MA20:** {trend or '—'}")
        st.write(f"- **FX sensitivity (corr, 60 bars):** {_fmt(corr60, 2)}")

        st.write("**Watchouts (Malaysia context)**")
        st.write("- Your MYR gold price is **two bets at once**: Gold in USD *and* USD/MYR.")
        st.write("- When MYR weakens, **MYR gold often rises even if USD gold is flat**.")
        st.write("- Digital gold platforms quote **spread + fees** — spot move ≠ your fill price.")

        st.divider()
        st.write("**Simple checklist**")
        st.write("1) Track **MYR/gram**, not USD headlines.")
        st.write("2) Use tranches (DCA), not one-shot entries.")
        st.write("3) If you trim, trim in steps. Don’t ego-trade gold.")

    # ----------------------------
    # ALERTS (visual)
    # ----------------------------
    st.subheader("Alerts (visual)")
    a1, a2, a3 = st.columns(3)

    with a1:
        target_buy = st.number_input("Buy watch (MYR/gram)", min_value=0.0, value=float(round(gold_myr_g_now * 0.98, 2)), step=0.10)
    with a2:
        target_sell = st.number_input("Sell watch (MYR/gram)", min_value=0.0, value=float(round(gold_myr_g_now * 1.03, 2)), step=0.10)
    with a3:
        fx_watch = st.number_input("FX watch (USD/MYR)", min_value=0.0, value=float(round(usdmyr_now, 4)), step=0.0001, format="%.4f")

    msg = []
    if gold_myr_g_now <= target_buy:
        msg.append("🟢 Buy-watch triggered (MYR/gram is at/under your level).")
    if gold_myr_g_now >= target_sell:
        msg.append("🟠 Sell-watch triggered (MYR/gram is at/over your level).")
    if usdmyr_now >= fx_watch:
        msg.append("💱 FX-watch triggered (USD/MYR at/over your level).")

    if msg:
        st.warning("\n".join(msg))
    else:
        st.info("No alert triggered. (These are visual checks — no notifications.)")

    # ----------------------------
    # DEBUG
    # ----------------------------
    if show_debug:
        st.subheader("Debug")
        st.write("Gold raw:")
        st.dataframe(gold_df.tail(10))
        st.write("FX raw:")
        st.dataframe(fx_df.tail(10))
        st.write("Merged:")
        st.dataframe(df.tail(10))

    st.caption(
        "Data notes: Gold uses Yahoo ticker inputs (default GC=F). FX uses USDMYR=X with fallback MYR=X. "
        "Intraday history is limited on Yahoo/yfinance; daily views are most reliable."
    )

# ----------------------------
# TAB 2 — TODAY MONITOR (NEW TAB ONLY)
# ----------------------------
with tab_intraday:
    st.title("Today Monitor — minute/hour fluctuations (MYR/gram)")

    # Intraday controls (only in this tab)
    intraday_presets = {
        "Today (5m)": dict(period="1d", interval="5m"),
        "Today (2m)": dict(period="1d", interval="2m"),
        "Today (1m)": dict(period="1d", interval="1m"),
        "5D (15m)":   dict(period="5d", interval="15m"),
    }

    col1, col2, col3 = st.columns([1.2, 1, 1])
    with col1:
        ipreset = st.selectbox("Intraday timeframe", list(intraday_presets.keys()), index=0)
    with col2:
        view_mode = st.selectbox("View mode", ["Minute/Bars", "Hourly"], index=0)
    with col3:
        bars_to_show = st.number_input("Show last N bars (0 = all)", min_value=0, max_value=5000, value=0, step=50)

    iperiod = intraday_presets[ipreset]["period"]
    iinterval = intraday_presets[ipreset]["interval"]

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    st.caption(f"Last refresh: {now_utc} • Intraday interval={iinterval} • Gold={gold_ticker}")

    with st.spinner("Pulling intraday data…"):
        gold_i = fetch_ohlc(gold_ticker, iperiod, iinterval)
        fx_used_i, fx_i = fetch_fx(iperiod, iinterval)
        dfi = compute_indicators(gold_i, fx_i)

    if dfi.empty:
        st.error("No intraday data returned (Yahoo can be flaky). Try Today (5m) or 5D (15m).")
        st.stop()

    # Optional: limit last N bars
    if bars_to_show and bars_to_show > 0 and len(dfi) > bars_to_show:
        dfi = dfi.tail(int(bars_to_show))

    # Hourly aggregation option
    if view_mode == "Hourly":
        # last observation per hour
        dfi_plot = dfi.resample("1H").last().dropna()
        st.subheader("Gold (MYR/gram) — hourly")
    else:
        dfi_plot = dfi
        st.subheader("Gold (MYR/gram) — intraday bars")

    # Intraday snapshot metrics
    now_val = float(dfi_plot["gold_myr_gram"].iloc[-1])
    day_low = float(dfi_plot["gold_myr_gram"].min())
    day_high = float(dfi_plot["gold_myr_gram"].max())
    day_range = day_high - day_low
    day_range_pct = _pct_change(day_low, day_high)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Now (MYR/gram)", _fmt(now_val, 2))
    c2.metric("High", _fmt(day_high, 2))
    c3.metric("Low", _fmt(day_low, 2))
    c4.metric("Range", _fmt(day_range, 2), _fmt_pct(day_range_pct))

    # Main intraday chart (zoomed)
    zoom_line_chart(dfi_plot["gold_myr_gram"], "Gold (MYR/gram)", height=380, pad_pct=zoom_pad, value_format=",.2f")

    st.subheader("Intraday drivers (zoomed)")
    d1, d2 = st.columns(2)
    with d1:
        zoom_line_chart(dfi_plot["gold_usd_oz"], "Gold (USD/oz)", height=240, pad_pct=zoom_pad, value_format=",.2f")
    with d2:
        zoom_line_chart(dfi_plot["usdmyr"], "USD/MYR", height=240, pad_pct=zoom_pad, value_format=",.4f")

    st.subheader("Intraday watch levels (visual)")
    w1, w2, w3 = st.columns(3)
    with w1:
        intra_buy = st.number_input("Intraday buy watch (MYR/gram)", min_value=0.0, value=float(round(now_val * 0.995, 2)), step=0.10)
    with w2:
        intra_sell = st.number_input("Intraday sell watch (MYR/gram)", min_value=0.0, value=float(round(now_val * 1.005, 2)), step=0.10)
    with w3:
        intra_range_alert = st.number_input("Range alert (MYR/gram)", min_value=0.0, value=float(round(day_range, 2)), step=0.10)

    hits = []
    if now_val <= intra_buy:
        hits.append("🟢 Intraday buy-watch hit.")
    if now_val >= intra_sell:
        hits.append("🟠 Intraday sell-watch hit.")
    if day_range >= intra_range_alert:
        hits.append("⚡ Range alert: today’s move is bigger than your threshold.")

    if hits:
        st.warning("\n".join(hits))
    else:
        st.info("No intraday alert triggered. (Visual checks — no notifications.)")

    if show_debug:
        st.subheader("Debug (intraday)")
        st.write("Gold intraday raw:")
        st.dataframe(gold_i.tail(20))
        st.write("FX intraday raw:")
        st.dataframe(fx_i.tail(20))
        st.write("Merged intraday:")
        st.dataframe(dfi.tail(20))

    st.caption(
        "Intraday notes: Yahoo intraday data may be delayed or missing. "
        "This tab is for monitoring fluctuations; it may not match your platform's executable prices."
    )
