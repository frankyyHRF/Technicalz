import gc
import io
import re
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

# ==============================================================================
# PAGE & THEME SETUP
# ==============================================================================
st.set_page_config(page_title="HRF Technical & Risk Score Lab", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0d0d11; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #13131a; }
    h1, h2, h3, p, label, span { color: #ffffff !important; }
    div.stButton > button:first-child {
        background-color: #8a2be2;
        color: #ffffff;
        border-radius: 8px;
        font-weight: 700;
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ HRF TECHNICAL INDICATOR & NORMALIZED RISK SCORE LAB")
st.caption("Multi-Indicator Amalgamation, Custom Algebraic/Log Equation Builder & [0–1] Market Bias Engine — Model By HRF")
st.divider()

# ==============================================================================
# SIDEBAR: DATA SOURCE & CACHE CONTROLS
# ==============================================================================
data_url_input = st.sidebar.text_input(
    "🔗 Optional BTC Data Link (.parquet / .csv / Google Drive)",
    value="",
    help="Paste a direct or shared Google Drive link to a Parquet or CSV OHLCV file.",
)

tf_choice = st.sidebar.selectbox(
    "⏱️ Timeframe / Period",
    ["1m", "5m", "15m", "1h", "4h", "1day", "1 week", "1month"],
    index=3,
)

chart_bars = st.sidebar.number_input(
    "👁️ Chart Display Window (Recent Bars)",
    min_value=50,
    max_value=5000,
    value=400,
    step=50,
    help="Indicators compute across the full dataset; only the last N bars are drawn for speed.",
)

if st.sidebar.button("🧹 Clear Cache & Free RAM"):
    st.cache_data.clear()
    gc.collect()
    st.rerun()

status_slot = st.sidebar.empty()


# ==============================================================================
# DATA LOADER (KRAKEN PUBLIC OHLC + PARQUET / CSV FULL HISTORY)
# ==============================================================================
def _extract_gdrive_id(url):
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m2 = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if m2:
        return m2.group(1)
    return None


def _open_remote_response(raw_url):
    u = raw_url.strip()
    file_id = _extract_gdrive_id(u)
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0"}

    if file_id:
        dl_url = f"https://drive.usercontent.google.com/download?export=download&id={file_id}&confirm=t"
        resp = session.get(dl_url, headers=headers, stream=True, timeout=180)
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct:
            html_text = resp.text
            action_match = re.search(r'action="([^"]+)"', html_text)
            inputs = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', html_text))
            if action_match and inputs:
                action_url = action_match.group(1).replace("&amp;", "&")
                resp = session.get(action_url, params=inputs, headers=headers, stream=True, timeout=180)
                resp.raise_for_status()
                ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct:
            raise ValueError("Google Drive returned HTML instead of data. Check link sharing.")
        return resp

    resp = session.get(u, headers=headers, stream=True, timeout=180)
    resp.raise_for_status()
    return resp


def _normalize_ohlcv(df):
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    if not isinstance(out.index, pd.DatetimeIndex):
        time_col = next(
            (c for c in ["time", "timestamp", "date", "open_time", "datetime"] if c in out.columns),
            None,
        )
        if time_col is not None:
            ts = out[time_col]
            if pd.api.types.is_numeric_dtype(ts):
                s_vals = pd.to_numeric(ts, errors="coerce")
                max_v = float(s_vals.max()) if not s_vals.dropna().empty else 0.0
                unit = "us" if max_v > 1e14 else ("ms" if max_v > 1e11 else "s")
                idx = pd.to_datetime(s_vals, unit=unit, errors="coerce")
            else:
                idx = pd.to_datetime(ts, errors="coerce")
            out.index = idx
        else:
            out.index = pd.to_datetime(out.index, errors="coerce")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")

    out.index.name = "time"
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in out.columns:
            out[col] = out["close"] if (col != "volume" and "close" in out.columns) else 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)

    out = out[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    out = out[~out.index.isna()].sort_index()
    return out[~out.index.duplicated(keep="last")]


def _resample_ohlcv(df, rule):
    return (
        df.resample(rule)
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna(subset=["close"])
    )


@st.cache_data(ttl=1800, max_entries=2, show_spinner="Loading & resampling remote BTC file...")
def _load_remote_file(raw_url, tf_label):
    rule_map = {
        "1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h",
        "1day": "1D", "1 week": "1W", "1month": "1ME",
    }
    rule = rule_map.get(tf_label)
    if not rule:
        return None

    resp = _open_remote_response(raw_url)
    raw_bytes = resp.content
    if not raw_bytes:
        raise ValueError("Remote file is empty.")

    is_parquet = (
        ".parquet" in raw_url.lower()
        or raw_bytes[:4] == b"PAR1"
        or raw_bytes[-4:] == b"PAR1"
    )

    if is_parquet:
        buf = io.BytesIO(raw_bytes)
        del raw_bytes
        gc.collect()
        raw_df = pd.read_parquet(buf, engine="pyarrow")
        del buf
        gc.collect()
        cleaned = _normalize_ohlcv(raw_df)
        del raw_df
        gc.collect()
        if cleaned.empty:
            return None
        resampled = _resample_ohlcv(cleaned, rule)
        del cleaned
        gc.collect()
        return resampled

    buf = io.BytesIO(raw_bytes)
    del raw_bytes
    gc.collect()
    reader = pd.read_csv(buf, chunksize=50000)
    chunks = []
    for part in reader:
        cleaned = _normalize_ohlcv(part)
        if not cleaned.empty:
            chunks.append(_resample_ohlcv(cleaned, rule))
            del cleaned
    del reader, buf
    gc.collect()
    if not chunks:
        return None

    merged = pd.concat(chunks).sort_index()
    final_df = merged.groupby(level=0).agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).sort_index()
    del chunks, merged
    gc.collect()
    return final_df


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def _fetch_kraken_ohlc(tf_label):
    tf_map = {
        "1m": 1, "5m": 5, "15m": 15, "1h": 60,
        "4h": 240, "1day": 1440, "1 week": 10080, "1month": 21600,
    }
    k_int = tf_map.get(tf_label, 1440)
    url = f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval={k_int}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise ValueError(", ".join(payload["error"]))

    result = payload.get("result", {})
    candle_key = next((k for k in result if k != "last"), None)
    if not candle_key or not result[candle_key]:
        return None

    df = pd.DataFrame(result[candle_key], columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["time"] = pd.to_datetime(pd.to_numeric(df["ts"], errors="coerce"), unit="s")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df = df.dropna(subset=["time", "close"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if tf_label == "1month":
        df = _resample_ohlcv(df, "1ME")
    return df[["open", "high", "low", "close", "volume"]]


def load_btc_data(tf_label, file_url):
    notes = []
    df_live = None
    try:
        df_live = _fetch_kraken_ohlc(tf_label)
        if df_live is not None and not df_live.empty:
            notes.append(f"Kraken ({len(df_live)} bars)")
    except Exception as exc:
        notes.append(f"Kraken note: {exc}")

    if file_url.strip():
        try:
            df_file = _load_remote_file(file_url.strip(), tf_label)
            if df_file is not None and not df_file.empty:
                notes.append(f"File ({len(df_file)} bars)")
                if df_live is None or df_live.empty:
                    status_slot.caption("📡 Data: " + " | ".join(notes))
                    return df_file
                older = df_file[df_file.index < df_live.index.min()]
                if not older.empty:
                    combined = pd.concat([older, df_live]).sort_index()
                    merged = combined[~combined.index.duplicated(keep="last")]
                    del older, combined
                    gc.collect()
                    status_slot.caption(f"📡 Data: File + Kraken ({len(merged)} total bars)")
                    return merged
        except Exception as exc:
            notes.append(f"File error: {exc}")

    if notes:
        status_slot.caption("📡 Data: " + " | ".join(notes))
    return df_live


# ==============================================================================
# FULL TECHNICAL INDICATOR SUITE (VECTORIZED)
# ==============================================================================
def compute_all_technical_indicators(df, cfg):
    out = pd.DataFrame(index=df.index)
    open_p = df["open"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    close = df["close"].astype(np.float64)
    vol = df["volume"].astype(np.float64)
    tp = (high + low + close) / 3.0

    out["Close"] = close

    # 1. Moving Averages (SMA, EMA, WMA, Hull MA)
    out["SMA"] = close.rolling(cfg["sma_len"]).mean()
    out["EMA"] = close.ewm(span=cfg["ema_len"], adjust=False).mean()

    w_len = cfg["wma_len"]
    weights = np.arange(1, w_len + 1, dtype=np.float64)
    out["WMA"] = close.rolling(w_len).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)

    half_w = max(1, w_len // 2)
    sqrt_w = max(1, int(np.sqrt(w_len)))
    w_half = np.arange(1, half_w + 1, dtype=np.float64)
    w_full = np.arange(1, w_len + 1, dtype=np.float64)
    w_sqrt = np.arange(1, sqrt_w + 1, dtype=np.float64)
    wma_half = close.rolling(half_w).apply(lambda x: np.dot(x, w_half) / w_half.sum(), raw=True)
    wma_full = close.rolling(w_len).apply(lambda x: np.dot(x, w_full) / w_full.sum(), raw=True)
    out["HMA"] = (2.0 * wma_half - wma_full).rolling(sqrt_w).apply(lambda x: np.dot(x, w_sqrt) / w_sqrt.sum(), raw=True)

    # 2. VWAP (Cumulative) & T-VWAP (Rolling / Time-Anchored VWAP)
    cum_vol = vol.cumsum().replace(0.0, np.nan)
    out["VWAP"] = (tp * vol).cumsum() / cum_vol

    tvwap_w = cfg["tvwap_len"]
    roll_pv = (tp * vol).rolling(tvwap_w).sum()
    roll_v = vol.rolling(tvwap_w).sum().replace(0.0, np.nan)
    out["T_VWAP"] = roll_pv / roll_v

    # 3. Bollinger Bands & %B
    bb_len = cfg["bb_len"]
    bb_mid = close.rolling(bb_len).mean()
    bb_sd = close.rolling(bb_len).std()
    out["BB_Mid"] = bb_mid
    out["BB_Upper"] = bb_mid + (cfg["bb_std"] * bb_sd)
    out["BB_Lower"] = bb_mid - (cfg["bb_std"] * bb_sd)
    bb_span = (out["BB_Upper"] - out["BB_Lower"]).replace(0.0, np.nan)
    out["BB_PctB"] = ((close - out["BB_Lower"]) / bb_span) * 100.0

    # 4. ATR & ATR %
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1.0 / cfg["atr_len"], adjust=False).mean()
    out["ATR_Pct"] = (out["ATR"] / close.replace(0.0, np.nan)) * 100.0

    # 5. SuperTrend & SuperTrend Ratio (Close / SuperTrend)
    hl2 = (high + low) / 2.0
    mult = cfg["st_mult"]
    upper_b = (hl2 + mult * out["ATR"]).to_numpy(dtype=np.float64)
    lower_b = (hl2 - mult * out["ATR"]).to_numpy(dtype=np.float64)
    c_np = close.to_numpy(dtype=np.float64)
    n = len(c_np)

    st_line = np.full(n, np.nan, dtype=np.float64)
    st_dir = np.ones(n, dtype=np.float64)
    final_upper = upper_b.copy()
    final_lower = lower_b.copy()

    for i in range(1, n):
        if np.isnan(upper_b[i]) or np.isnan(lower_b[i]):
            continue
        if np.isnan(final_upper[i - 1]):
            final_upper[i - 1] = upper_b[i]
        if np.isnan(final_lower[i - 1]):
            final_lower[i - 1] = lower_b[i]

        final_upper[i] = upper_b[i] if (upper_b[i] < final_upper[i - 1] or c_np[i - 1] > final_upper[i - 1]) else final_upper[i - 1]
        final_lower[i] = lower_b[i] if (lower_b[i] > final_lower[i - 1] or c_np[i - 1] < final_lower[i - 1]) else final_lower[i - 1]

        if st_dir[i - 1] == 1:
            if c_np[i] < final_lower[i]:
                st_dir[i] = -1
                st_line[i] = final_upper[i]
            else:
                st_dir[i] = 1
                st_line[i] = final_lower[i]
        else:
            if c_np[i] > final_upper[i]:
                st_dir[i] = 1
                st_line[i] = final_lower[i]
            else:
                st_dir[i] = -1
                st_line[i] = final_upper[i]

    out["SuperTrend"] = st_line
    out["SuperTrend_Dir"] = st_dir

    # 6. RSI
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / cfg["rsi_len"], adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / cfg["rsi_len"], adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    # 7. MACD, Signal & Histogram
    ema_f = close.ewm(span=cfg["macd_fast"], adjust=False).mean()
    ema_s = close.ewm(span=cfg["macd_slow"], adjust=False).mean()
    out["MACD"] = ema_f - ema_s
    out["MACD_Signal"] = out["MACD"].ewm(span=cfg["macd_sig"], adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # 8. Stochastic %K & %D
    stoch_len = cfg["stoch_len"]
    low_min = low.rolling(stoch_len).min()
    high_max = high.rolling(stoch_len).max()
    out["Stoch_K"] = ((close - low_min) / (high_max - low_min).replace(0.0, np.nan)) * 100.0
    out["Stoch_D"] = out["Stoch_K"].rolling(3).mean()

    # 9. CCI (Commodity Channel Index)
    cci_len = cfg["cci_len"]
    tp_sma = tp.rolling(cci_len).mean()
    mad = tp.rolling(cci_len).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    out["CCI"] = (tp - tp_sma) / (0.015 * mad.replace(0.0, np.nan))

    # 10. ADX (Trend Strength)
    adx_len = cfg["adx_len"]
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    tr_s = tr.ewm(alpha=1.0 / adx_len, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / adx_len, adjust=False).mean() / tr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / adx_len, adjust=False).mean() / tr_s
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    out["ADX"] = dx.ewm(alpha=1.0 / adx_len, adjust=False).mean()

    # 11. ROC (Rate of Change %) & OBV (On-Balance Volume)
    out["ROC"] = close.pct_change(periods=cfg["roc_len"]) * 100.0
    obv_step = np.sign(close.diff()).fillna(0.0) * vol
    out["OBV"] = obv_step.cumsum()

    # 12. Normalized Price Distance Ratios (Useful for Risk & Equation Building)
    out["Price_vs_SMA_Pct"] = ((close - out["SMA"]) / out["SMA"].replace(0.0, np.nan)) * 100.0
    out["Price_vs_TVWAP_Pct"] = ((close - out["T_VWAP"]) / out["T_VWAP"].replace(0.0, np.nan)) * 100.0

    return out


# ==============================================================================
# NORMALIZATION [0, 1], AMALGAMATED RISK SCORE & ALGEBRAIC / LOG ENGINE
# ==============================================================================
def normalize_series_0_to_1(series, method="Rolling Min-Max", lookback=200):
    s = pd.Series(series, dtype=np.float64).replace([np.inf, -np.inf], np.nan)
    if method == "Rolling Min-Max":
        w = max(10, int(lookback))
        r_min = s.rolling(w, min_periods=max(5, w // 4)).min()
        r_max = s.rolling(w, min_periods=max(5, w // 4)).max()
        denom = (r_max - r_min).replace(0.0, np.nan)
        norm = (s - r_min) / denom
    elif method == "Rolling Z-Score Sigmoid":
        w = max(10, int(lookback))
        r_mean = s.rolling(w, min_periods=max(5, w // 4)).mean()
        r_std = s.rolling(w, min_periods=max(5, w // 4)).std().replace(0.0, np.nan)
        z = ((s - r_mean) / r_std).clip(-10.0, 10.0)
        norm = 1.0 / (1.0 + np.exp(-z))
    else:
        # Full-History Min-Max
        s_min = s.min()
        s_max = s.max()
        denom = (s_max - s_min) if (s_max - s_min) != 0 else np.nan
        norm = (s - s_min) / denom

    return norm.clip(0.0, 1.0)


def apply_unary_transform(series, transform_name):
    s = pd.Series(series, dtype=np.float64).replace([np.inf, -np.inf], np.nan)
    if transform_name == "None (Raw)":
        return s
    if transform_name == "ln(x) [Natural Log]":
        return np.log(s.where(s > 0.0, np.nan))
    if transform_name == "log10(x) [Base-10 Log]":
        return np.log10(s.where(s > 0.0, np.nan))
    if transform_name == "Signed ln(1 + |x|)":
        return np.sign(s) * np.log1p(s.abs())
    if transform_name == "Signed log10(1 + |x|)":
        return np.sign(s) * np.log10(1.0 + s.abs())
    if transform_name == "sqrt(|x|)":
        return np.sqrt(s.abs())
    if transform_name == "1 / x [Inverse]":
        return 1.0 / s.replace(0.0, np.nan)
    return s


def combine_two_series(s_a, s_b, op_name):
    a = pd.Series(s_a, dtype=np.float64)
    b = pd.Series(s_b, dtype=np.float64)
    if op_name == "Add (+)":
        return a + b
    if op_name == "Subtract (-)":
        return a - b
    if op_name == "Multiply (*)":
        return a * b
    if op_name == "Divide (/)":
        return a / b.replace(0.0, np.nan)
    if op_name == "Power (A ^ B)":
        return np.power(a.clip(lower=1e-9), b.clip(-5.0, 5.0))
    return a


def evaluate_custom_formula(df_ind, formula_str):
    # Safe restricted namespace supporting indicators + +, -, *, /, **, log, ln, sqrt, abs
    env = {col: df_ind[col].to_numpy(dtype=np.float64) for col in df_ind.columns}
    env.update({
        "np": np,
        "ln": lambda x: np.log(np.where(x > 0, x, np.nan)),
        "log": lambda x: np.log10(np.where(x > 0, x, np.nan)),
        "log10": lambda x: np.log10(np.where(x > 0, x, np.nan)),
        "log1p": lambda x: np.log1p(np.abs(x)),
        "sqrt": lambda x: np.sqrt(np.abs(x)),
        "abs": np.abs,
        "clip": np.clip,
    })
    clean_expr = formula_str.strip().replace("^", "**")
    if not clean_expr:
        raise ValueError("Formula cannot be empty.")
    if "__" in clean_expr or "import" in clean_expr or "exec" in clean_expr or "eval" in clean_expr:
        raise ValueError("Unsupported tokens in formula.")
    result = eval(clean_expr, {"__builtins__": {}}, env)
    arr = np.asarray(result, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(len(df_ind), float(arr), dtype=np.float64)
    return pd.Series(arr, index=df_ind.index).replace([np.inf, -np.inf], np.nan)


def compute_distribution_summary(series, round_step=0.01):
    s = pd.Series(series, dtype=np.float64).replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None
    arr = s.to_numpy(dtype=np.float64)
    step = max(float(round_step), 1e-6)
    rounded = (np.round(arr / step) * step).round(6)
    vc = pd.Series(rounded).value_counts()
    mode_val = float(vc.index[0]) if not vc.empty else float(np.median(arr))
    return {
        "count": int(len(arr)),
        "latest": float(arr[-1]),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "mode": mode_val,
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def classify_market_bias(risk_val):
    if np.isnan(risk_val):
        return "Insufficient Data"
    if risk_val >= 0.80:
        return "Extreme Overheated / High Risk (Bearish Reversal Watch)"
    if risk_val >= 0.60:
        return "Bullish Momentum / Elevated Risk Zone"
    if risk_val >= 0.40:
        return "Neutral / Balanced Regime"
    if risk_val >= 0.20:
        return "Cool / Accumulation Bias Zone"
    return "Deep Oversold / Low Risk (Bullish Reversal Watch)"


# ==============================================================================
# SIDEBAR: INDICATOR PARAMETERS
# ==============================================================================
with st.sidebar.expander("⚙️ Indicator Lengths & Settings", expanded=False):
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        sma_len = st.number_input("SMA", min_value=2, max_value=500, value=20, step=1)
        ema_len = st.number_input("EMA", min_value=2, max_value=500, value=50, step=1)
        wma_len = st.number_input("WMA / HMA", min_value=2, max_value=500, value=20, step=1)
        tvwap_len = st.number_input("T-VWAP Window", min_value=2, max_value=500, value=24, step=1)
        bb_len = st.number_input("BB Period", min_value=2, max_value=200, value=20, step=1)
        bb_std = st.number_input("BB Std", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
    with c_p2:
        rsi_len = st.number_input("RSI", min_value=2, max_value=200, value=14, step=1)
        atr_len = st.number_input("ATR", min_value=2, max_value=200, value=14, step=1)
        st_mult = st.number_input("SuperTrend Mult", min_value=0.5, max_value=10.0, value=3.0, step=0.1)
        macd_fast = st.number_input("MACD Fast", min_value=2, max_value=100, value=12, step=1)
        macd_slow = st.number_input("MACD Slow", min_value=3, max_value=200, value=26, step=1)
        macd_sig = st.number_input("MACD Signal", min_value=2, max_value=100, value=9, step=1)

    c_p3, c_p4 = st.columns(2)
    with c_p3:
        stoch_len = st.number_input("Stochastic", min_value=2, max_value=200, value=14, step=1)
        cci_len = st.number_input("CCI", min_value=2, max_value=200, value=20, step=1)
    with c_p4:
        adx_len = st.number_input("ADX", min_value=2, max_value=200, value=14, step=1)
        roc_len = st.number_input("ROC", min_value=1, max_value=200, value=12, step=1)

ind_cfg = {
    "sma_len": int(sma_len), "ema_len": int(ema_len), "wma_len": int(wma_len),
    "tvwap_len": int(tvwap_len), "bb_len": int(bb_len), "bb_std": float(bb_std),
    "rsi_len": int(rsi_len), "atr_len": int(atr_len), "st_mult": float(st_mult),
    "macd_fast": int(macd_fast), "macd_slow": int(macd_slow), "macd_sig": int(macd_sig),
    "stoch_len": int(stoch_len), "cci_len": int(cci_len), "adx_len": int(adx_len),
    "roc_len": int(roc_len),
}

# ==============================================================================
# LOAD DATA & COMPUTE ALL INDICATORS
# ==============================================================================
df_raw = load_btc_data(tf_choice, data_url_input)
if df_raw is None or df_raw.empty:
    st.error("❌ Unable to load Bitcoin data. Check your internet connection or data file link.")
    st.stop()

df_ind = compute_all_technical_indicators(df_raw, ind_cfg)
all_indicator_cols = list(df_ind.columns)

# ==============================================================================
# SECTION 1: TECHNICAL CHART & OVERLAYS (PRICE, T-VWAP, VWAP, SUPERTREND, BB, RSI/MACD)
# ==============================================================================
st.subheader(f"1. Bitcoin Technical Chart ({tf_choice} | Total Loaded Bars: {len(df_ind)})")

ov_c1, ov_c2, ov_c3, ov_c4, ov_c5 = st.columns(5)
with ov_c1:
    show_sma_ema = st.checkbox("SMA & EMA", value=True)
with ov_c2:
    show_tvwap = st.checkbox("T-VWAP & VWAP", value=True)
with ov_c3:
    show_st = st.checkbox("SuperTrend", value=True)
with ov_c4:
    show_bb = st.checkbox("Bollinger Bands", value=True)
with ov_c5:
    sub_osc = st.selectbox("Sub-Panel Oscillator", ["RSI", "MACD", "ATR_Pct", "CCI", "ADX", "Stoch_K"], index=0)

df_plot = df_ind.tail(int(chart_bars))
plt.style.use("dark_background")
fig_main, (ax_p, ax_o) = plt.subplots(
    2, 1, figsize=(13.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.0]}
)

ax_p.plot(df_plot.index, df_plot["Close"], color="#ffffff", linewidth=1.8, label="BTC Close")
if show_sma_ema:
    ax_p.plot(df_plot.index, df_plot["SMA"], color="#ffd700", linewidth=1.2, label=f"SMA ({int(sma_len)})")
    ax_p.plot(df_plot.index, df_plot["EMA"], color="#00bfff", linewidth=1.2, label=f"EMA ({int(ema_len)})")
if show_tvwap:
    ax_p.plot(df_plot.index, df_plot["T_VWAP"], color="#00ffcc", linewidth=1.4, linestyle="-.", label=f"T-VWAP ({int(tvwap_len)})")
    ax_p.plot(df_plot.index, df_plot["VWAP"], color="#ff9900", linewidth=1.1, linestyle=":", label="VWAP")
if show_st:
    ax_p.plot(df_plot.index, df_plot["SuperTrend"], color="#ff007f", linewidth=1.4, label="SuperTrend")
if show_bb:
    ax_p.plot(df_plot.index, df_plot["BB_Upper"], color="#8a2be2", linestyle="--", linewidth=0.9, label="BB Upper/Lower")
    ax_p.plot(df_plot.index, df_plot["BB_Lower"], color="#8a2be2", linestyle="--", linewidth=0.9)
    ax_p.fill_between(df_plot.index, df_plot["BB_Lower"], df_plot["BB_Upper"], color="#8a2be2", alpha=0.07)

ax_p.set_ylabel("Price ($)")
ax_p.grid(True, color="#222222", alpha=0.5)
ax_p.legend(loc="upper left", facecolor="#111111", edgecolor="#333333", ncol=3)

ax_o.plot(df_plot.index, df_plot[sub_osc], color="#00ffcc", linewidth=1.4, label=sub_osc)
if sub_osc == "MACD":
    ax_o.plot(df_plot.index, df_plot["MACD_Signal"], color="#ffd700", linewidth=1.1, label="Signal")
    ax_o.axhline(0, color="#555555", linewidth=0.9)
elif sub_osc in {"RSI", "Stoch_K"}:
    ax_o.axhline(70 if sub_osc == "RSI" else 80, color="#ff4d6d", linestyle="--", linewidth=0.9)
    ax_o.axhline(30 if sub_osc == "RSI" else 20, color="#00ff88", linestyle="--", linewidth=0.9)
ax_o.set_ylabel(sub_osc)
ax_o.grid(True, color="#222222", alpha=0.5)
ax_o.legend(loc="upper left", facecolor="#111111", edgecolor="#333333")

plt.tight_layout()
st.pyplot(fig_main)
plt.close(fig_main)

st.divider()

# ==============================================================================
# SECTION 2: ALGEBRAIC & LOGARITHMIC EQUATION BUILDER (+, -, *, /, ^, log, ln)
# ==============================================================================
st.subheader("2. Custom Indicator Equation Builder (+, −, ×, ÷, ^, log, ln)")

eq_mode = st.radio(
    "Equation Input Mode",
    ["Visual Two-Indicator Builder (with Log / Ln)", "Freeform Multi-Indicator Formula"],
    horizontal=True,
)

eq_series = None
eq_label = ""

if eq_mode == "Visual Two-Indicator Builder (with Log / Ln)":
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        ind_a = st.selectbox("Indicator A", all_indicator_cols, index=all_indicator_cols.index("Close"))
    with b2:
        trans_a = st.selectbox(
            "Transform A",
            ["None (Raw)", "ln(x) [Natural Log]", "log10(x) [Base-10 Log]", "Signed ln(1 + |x|)", "Signed log10(1 + |x|)", "sqrt(|x|)", "1 / x [Inverse]"],
            index=0,
        )
    with b3:
        binary_op = st.selectbox(
            "Operation",
            ["Divide (/)", "Multiply (*)", "Add (+)", "Subtract (-)", "Power (A ^ B)"],
            index=0,
        )
    with b4:
        ind_b = st.selectbox("Indicator B", all_indicator_cols, index=all_indicator_cols.index("T_VWAP"))
    with b5:
        trans_b = st.selectbox(
            "Transform B",
            ["None (Raw)", "ln(x) [Natural Log]", "log10(x) [Base-10 Log]", "Signed ln(1 + |x|)", "Signed log10(1 + |x|)", "sqrt(|x|)", "1 / x [Inverse]"],
            index=0,
        )

    post_log = st.selectbox(
        "Outer Transform on Result",
        ["None (Raw)", "ln(x) [Natural Log]", "log10(x) [Base-10 Log]", "Signed ln(1 + |x|)", "Signed log10(1 + |x|)"],
        index=0,
    )

    try:
        s_a = apply_unary_transform(df_ind[ind_a], trans_a)
        s_b = apply_unary_transform(df_ind[ind_b], trans_b)
        raw_comb = combine_two_series(s_a, s_b, binary_op)
        eq_series = apply_unary_transform(raw_comb, post_log)
        eq_label = f"{ind_a} ({trans_a}) [{binary_op}] {ind_b} ({trans_b})"
    except Exception as eq_err:
        st.error(f"Equation error: {eq_err}")
else:
    st.caption(
        f"Available variables: `{', '.join(all_indicator_cols)}` | Functions: `ln(x)`, `log(x)`, `log1p(x)`, `sqrt(x)`, `abs(x)` | Operators: `+`, `-`, `*`, `/`, `^`"
    )
    formula_text = st.text_input(
        "Enter Custom Formula",
        value="(ln(Close / T_VWAP) * 100) + (RSI / 50) - (ATR_Pct / 2)",
    )
    try:
        eq_series = evaluate_custom_formula(df_ind, formula_text)
        eq_label = formula_text
    except Exception as f_err:
        st.error(f"Formula error: {f_err}")

if eq_series is not None:
    eq_roll_w = st.number_input("Custom Equation Rolling Mean Window (Bars)", min_value=2, max_value=500, value=20, step=1)
    eq_roll_mean = eq_series.rolling(int(eq_roll_w)).mean()
    eq_stats = compute_distribution_summary(eq_series, round_step=0.01)

    if eq_stats:
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Latest Equation Value", f"{eq_stats['latest']:.4f}")
        e2.metric("Mean", f"{eq_stats['mean']:.4f}")
        e3.metric("Median", f"{eq_stats['median']:.4f}")
        e4.metric("Mode", f"{eq_stats['mode']:.4f}")
        e5.metric(f"Rolling Mean ({int(eq_roll_w)}b)", f"{float(eq_roll_mean.iloc[-1]):.4f}" if pd.notna(eq_roll_mean.iloc[-1]) else "N/A")

        fig_eq, ax_eq = plt.subplots(figsize=(13.5, 3.6))
        eq_tail = eq_series.tail(int(chart_bars))
        rm_tail = eq_roll_mean.tail(int(chart_bars))
        ax_eq.plot(eq_tail.index, eq_tail.to_numpy(dtype=np.float64), color="#00ffcc", linewidth=1.4, label="Equation Output")
        ax_eq.plot(rm_tail.index, rm_tail.to_numpy(dtype=np.float64), color="#ff00ff", linewidth=1.8, label=f"Rolling Mean ({int(eq_roll_w)})")
        ax_eq.axhline(eq_stats["mean"], color="#ffd700", linestyle="--", linewidth=1.0, label="Historical Mean")
        ax_eq.set_title(f"Custom Equation Curve: {eq_label}", fontweight="bold")
        ax_eq.grid(True, color="#222222", alpha=0.5)
        ax_eq.legend(loc="upper left", facecolor="#111111", edgecolor="#333333")
        plt.tight_layout()
        st.pyplot(fig_eq)
        plt.close(fig_eq)

st.divider()

# ==============================================================================
# SECTION 3: AMALGAMATED INDICATORS & [0, 1] NORMALIZED RISK SCORE FOR MARKET BIAS
# ==============================================================================
st.subheader("3. Amalgamated Indicator Composite & Normalized [0–1] Risk Score")

default_risk_inds = [c for c in ["RSI", "BB_PctB", "Stoch_K", "CCI", "ROC", "Price_vs_SMA_Pct", "Price_vs_TVWAP_Pct", "MACD_Hist"] if c in all_indicator_cols]
selected_risk_cols = st.multiselect(
    "Select Indicators to Amalgamate into Composite Risk Score",
    options=all_indicator_cols,
    default=default_risk_inds,
)
include_custom_eq = st.checkbox("Include Custom Equation Output from Section 2 in Risk Score", value=True)

r_c1, r_c2, r_c3 = st.columns(3)
with r_c1:
    norm_method = st.selectbox(
        "Normalization Method [0 to 1]",
        ["Rolling Min-Max", "Rolling Z-Score Sigmoid", "Full-History Min-Max"],
        index=0,
    )
with r_c2:
    norm_lookback = st.number_input("Normalization Lookback Window (Bars)", min_value=10, max_value=5000, value=200, step=10)
with r_c3:
    risk_roll_win = st.number_input("Composite Rolling Average Window (Bars)", min_value=2, max_value=500, value=14, step=1)

norm_df = pd.DataFrame(index=df_ind.index)
for col in selected_risk_cols:
    norm_df[col] = normalize_series_0_to_1(df_ind[col], method=norm_method, lookback=int(norm_lookback))

if include_custom_eq and eq_series is not None:
    norm_df["Custom_Equation"] = normalize_series_0_to_1(eq_series, method=norm_method, lookback=int(norm_lookback))

if norm_df.empty:
    st.warning("Select at least one indicator above to build the normalized [0–1] composite risk score.")
else:
    # Row-wise Mean, Median, Mode across all selected normalized indicators
    comp_mean = norm_df.mean(axis=1)
    comp_median = norm_df.median(axis=1)
    comp_mode = norm_df.round(2).mode(axis=1)[0]
    comp_rolling_mean = comp_mean.rolling(int(risk_roll_win), min_periods=1).mean()

    latest_mean = float(comp_mean.iloc[-1]) if pd.notna(comp_mean.iloc[-1]) else np.nan
    latest_median = float(comp_median.iloc[-1]) if pd.notna(comp_median.iloc[-1]) else np.nan
    latest_mode = float(comp_mode.iloc[-1]) if pd.notna(comp_mode.iloc[-1]) else np.nan
    latest_roll = float(comp_rolling_mean.iloc[-1]) if pd.notna(comp_rolling_mean.iloc[-1]) else np.nan
    bias_label = classify_market_bias(latest_roll)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Normalized Risk (Mean [0–1])", f"{latest_mean:.3f}" if pd.notna(latest_mean) else "N/A")
    k2.metric("Normalized Risk (Median [0–1])", f"{latest_median:.3f}" if pd.notna(latest_median) else "N/A")
    k3.metric("Normalized Risk (Mode [0–1])", f"{latest_mode:.3f}" if pd.notna(latest_mode) else "N/A")
    k4.metric(f"Rolling Risk Avg ({int(risk_roll_win)}b)", f"{latest_roll:.3f}" if pd.notna(latest_roll) else "N/A")

    st.info(f"**Current Market Bias Signal (from Rolling Normalized Risk Score):** {bias_label}")

    # Historical summary of the composite rolling risk score itself
    roll_dist = compute_distribution_summary(comp_rolling_mean, round_step=0.01)
    if roll_dist:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Historical Mean of Risk Score", f"{roll_dist['mean']:.3f}")
        d2.metric("Historical Median of Risk Score", f"{roll_dist['median']:.3f}")
        d3.metric("Historical Mode of Risk Score", f"{roll_dist['mode']:.3f}")
        d4.metric("Risk Score Std Dev", f"{roll_dist['std']:.3f}")

    # Plot Normalized Risk Score [0, 1] with regime thresholds
    fig_rk, ax_rk = plt.subplots(figsize=(13.5, 4.2))
    tail_idx = df_ind.index[-int(chart_bars):]
    ax_rk.plot(tail_idx, comp_mean.tail(int(chart_bars)).to_numpy(dtype=np.float64), color="#00bfff", alpha=0.55, linewidth=1.1, label="Instant Amalgamated Mean")
    ax_rk.plot(tail_idx, comp_median.tail(int(chart_bars)).to_numpy(dtype=np.float64), color="#ffd700", alpha=0.65, linewidth=1.1, linestyle="--", label="Instant Amalgamated Median")
    ax_rk.plot(tail_idx, comp_rolling_mean.tail(int(chart_bars)).to_numpy(dtype=np.float64), color="#ff00ff", linewidth=2.3, label=f"Rolling Risk Score ({int(risk_roll_win)}b Mean)")

    ax_rk.axhline(0.80, color="#ff4d6d", linestyle="--", linewidth=1.0, label="High Risk / Overheated (0.80)")
    ax_rk.axhline(0.50, color="#888888", linestyle=":", linewidth=1.0, label="Neutral Midline (0.50)")
    ax_rk.axhline(0.20, color="#00ff88", linestyle="--", linewidth=1.0, label="Low Risk / Oversold (0.20)")
    ax_rk.set_ylim(-0.02, 1.02)
    ax_rk.set_ylabel("Normalized Risk [0–1]")
    ax_rk.set_title(f"BTC Amalgamated Normalized Risk Score [0 to 1] ({tf_choice})", fontweight="bold")
    ax_rk.grid(True, color="#222222", alpha=0.5)
    ax_rk.legend(loc="upper left", facecolor="#111111", edgecolor="#333333", ncol=3)
    plt.tight_layout()
    st.pyplot(fig_rk)
    plt.close(fig_rk)

    # Breakdown table per individual indicator (Raw + Normalized [0-1] + Mean/Median/Mode)
    breakdown_rows = []
    for col in norm_df.columns:
        raw_s = eq_series if col == "Custom_Equation" else df_ind[col]
        n_s = norm_df[col].dropna()
        r_sum = compute_distribution_summary(raw_s, round_step=0.01)
        if r_sum and not n_s.empty:
            breakdown_rows.append({
                "Indicator": col,
                "Latest Raw": round(r_sum["latest"], 4),
                "Raw Mean": round(r_sum["mean"], 4),
                "Raw Median": round(r_sum["median"], 4),
                "Raw Mode": round(r_sum["mode"], 4),
                "Latest Norm [0–1]": round(float(n_s.iloc[-1]), 3),
                "Norm Mean [0–1]": round(float(n_s.mean()), 3),
                "Norm Median [0–1]": round(float(n_s.median()), 3),
            })

    if breakdown_rows:
        st.markdown("**Individual Indicator & Normalized [0–1] Breakdown**")
        st.dataframe(pd.DataFrame(breakdown_rows), use_container_width=True)

gc.collect()
