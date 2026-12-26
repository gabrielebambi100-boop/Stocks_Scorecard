import os
import time
import datetime as dt
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# --- CONFIGURAZIONE PAGINA ---
st.set_page_config(
    page_title="Systematic Equity Scorecard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PESI STANDARD FISSI ---
STANDARD_WEIGHTS = {
    "Valutazione": 0.15,
    "Qualità Cassa": 0.20,
    "Crescita & Sorprese": 0.15,
    "Rischio (Downside)": 0.15,
    "Struttura POC": 0.20,
    "Portfolio Fit": 0.15,
}

# --- 11 SETTORI GICS CON 10 PEER CIASCUNO ---
SECTOR_PEERS = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "QCOM"],
    "Healthcare": ["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE", "ISRG"],
    "Financial Services": ["JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "BLK", "SPGI", "AXP"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "TMUS", "VZ", "T", "CMCSA", "EA", "TTWO"],
    "Consumer Cyclical": ["AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "BKNG", "SBUX", "TJX", "MAR"],
    "Consumer Defensive": ["WMT", "PG", "COST", "KO", "PEP", "PM", "MDLZ", "CL", "TGT", "KR"],
    "Industrials": ["GE", "CAT", "RTX", "UNP", "HON", "ETN", "LMT", "DE", "UPS", "BA"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "WMB"],
    "Utilities": ["NEE", "SO", "DUK", "CEG", "SRE", "AEP", "D", "EXC", "XEL", "PEG"],
    "Real Estate": ["PLD", "AMT", "EQIX", "WELL", "SPG", "DLR", "O", "PSA", "CCI", "VICI"],
    "Basic Materials": ["LIN", "SHW", "FCX", "ECL", "APD", "NEM", "DOW", "NUE", "DD", "PPG"],
}

POC_BINS = 50
RADAR_CSV_PATH = "radar_market.csv"

# --- CSS PERSONALIZZATO ---
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .score-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
    }
    .score-value {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0.4rem 0;
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
    }
    .pillar-box {
        background-color: #0D1117;
        border: 1px solid #21262D;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.6rem;
    }
    .muted { color: #8B949E; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# GESTIONE VALUTE & CAMBI (ANTI-MISMATCH ADR / GBp)
# ==========================================
def _normalize_subunit(cur):
    """Converte sub-unità (GBp/GBX, ILA, ZAc) nella valuta principale e ritorna (valuta_base, moltiplicatore_verso_base)."""
    if not cur:
        return "", 1.0
    c = str(cur).strip()
    if c in ("GBp", "GBX"):
        return "GBP", 0.01
    if c == "ILA":
        return "ILS", 0.01
    if c == "ZAc":
        return "ZAR", 0.01
    return c.upper(), 1.0


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_fx_pair(base_from, base_to):
    if base_from == base_to:
        return 1.0
    try:
        h = yf.Ticker(f"{base_from}{base_to}=X").history(period="5d")
        if h is not None and not h.empty and "Close" in h.columns:
            val = float(h["Close"].dropna().iloc[-1])
            if val > 0:
                return val
    except Exception:
        pass
    try:
        h_inv = yf.Ticker(f"{base_to}{base_from}=X").history(period="5d")
        if h_inv is not None and not h_inv.empty and "Close" in h_inv.columns:
            val = float(h_inv["Close"].dropna().iloc[-1])
            if val > 0:
                return 1.0 / val
    except Exception:
        pass
    return None


def get_fx_multiplier(from_cur, to_cur):
    """
    Restituisce il moltiplicatore per convertire un importo da `from_cur` (es. financialCurrency)
    a `to_cur` (es. currency di quotazione). Ritorna None se il cambio non è disponibile.
    """
    if not from_cur or not to_cur:
        return 1.0
    if from_cur == to_cur:
        return 1.0

    b_from, mult_from = _normalize_subunit(from_cur)
    b_to, mult_to = _normalize_subunit(to_cur)
    pair_rate = _fetch_fx_pair(b_from, b_to)
    if pair_rate is None:
        return None
    # Da from_cur -> b_from (* mult_from) -> b_to (* pair_rate) -> to_cur (/ mult_to)
    return float(mult_from * pair_rate / mult_to)


def get_currency_context(info):
    """Restituisce (px_cur, fin_cur, fx_fin_to_px, has_mismatch)."""
    px_cur = info.get("currency") or ""
    fin_cur = info.get("financialCurrency") or px_cur
    has_mismatch = bool(fin_cur and px_cur and fin_cur != px_cur)
    fx_rate = get_fx_multiplier(fin_cur, px_cur) if has_mismatch else 1.0
    return px_cur, fin_cur, fx_rate, has_mismatch


# ==========================================
# UTILITY DI SCORING E VOLUME PROFILE (POC + HVN + OVERHEAD)
# ==========================================
def linear_score(value, low, high, invert=False):
    if value is None or pd.isna(value) or np.isinf(value):
        return 50.0
    score = 100.0 * ((high - value) / (high - low) if invert else (value - low) / (high - low))
    return float(np.clip(score, 0.0, 100.0))


def score_poc_distance(dist_pct):
    """Curva a campana asimmetrica centrata sul cluster POC (-10% / +10%)."""
    if dist_pct is None or pd.isna(dist_pct) or np.isinf(dist_pct):
        return 50.0
    x_pts = [-40.0, -30.0, -20.0, -12.0, -10.0, -5.0,  0.0,   5.0, 10.0, 15.0, 25.0, 40.0]
    y_pts = [ 20.0,  18.0,  25.0,  62.0,  75.0, 90.0, 98.0, 100.0, 88.0, 72.0, 52.0, 40.0]
    return float(np.interp(dist_pct, x_pts, y_pts))


def format_poc_window_label(poc_window):
    return "Max" if poc_window == "Max" else f"{poc_window}Y"


def compute_volume_profile(hist_wk, lookback_years=5, n_bins=POC_BINS, use_dollar_volume=True):
    """Calcola Volume Profile weekly (fino a 20Y o Max), POC principale e fino a 2 HVN secondari."""
    if hist_wk is None or hist_wk.empty:
        return None

    if lookback_years == "Max":
        sliced = hist_wk
    else:
        cutoff = hist_wk.index.max() - pd.DateOffset(years=int(lookback_years))
        sliced = hist_wk.loc[hist_wk.index >= cutoff]

    df = sliced[["High", "Low", "Close", "Volume"]].dropna()
    df = df[df["Volume"] > 0]
    if len(df) < 12:
        return None

    p_min = float(df["Low"].min())
    p_max = float(df["High"].max())
    if p_max <= p_min:
        return None

    n_bins = int(n_bins)
    edges = np.linspace(p_min, p_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vol_bins = np.zeros(n_bins, dtype=float)

    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    vols = df["Volume"].values

    for hi, lo, cl, v in zip(highs, lows, closes, vols):
        typ_p = (hi + lo + cl) / 3.0
        weight_v = (v * typ_p) if use_dollar_volume else v
        mask = (edges[1:] >= lo) & (edges[:-1] <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            vol_bins[mask] += weight_v / cnt
        else:
            idx = int(np.clip(np.searchsorted(edges, cl) - 1, 0, n_bins - 1))
            vol_bins[idx] += weight_v

    total_vol = float(vol_bins.sum())
    max_vol = float(vol_bins.max())
    if total_vol <= 0 or max_vol <= 0:
        return None

    poc_idx = int(np.argmax(vol_bins))
    poc_price = float(centers[poc_idx])

    min_sep = max(5, int(n_bins * 0.12))
    min_vol_thresh = 0.35 * max_vol

    local_peaks = []
    for i in range(n_bins):
        left_ok = (i == 0) or (vol_bins[i] >= vol_bins[i - 1])
        right_ok = (i == n_bins - 1) or (vol_bins[i] >= vol_bins[i + 1])
        if left_ok and right_ok and vol_bins[i] >= min_vol_thresh and i != poc_idx:
            local_peaks.append(i)

    local_peaks.sort(key=lambda idx: vol_bins[idx], reverse=True)

    selected_idxs = [poc_idx]
    hvn_idxs = []
    for idx in local_peaks:
        if all(abs(idx - s) >= min_sep for s in selected_idxs):
            hvn_idxs.append(idx)
            selected_idxs.append(idx)
        if len(hvn_idxs) >= 2:
            break

    hvn_prices = [float(centers[i]) for i in hvn_idxs]

    return {
        "centers": centers,
        "volumes": vol_bins,
        "total_vol": total_vol,
        "poc_idx": poc_idx,
        "poc_price": poc_price,
        "hvn_idxs": hvn_idxs,
        "hvn_prices": hvn_prices,
        "weekly_close": df["Close"],
        "start_date": df.index.min(),
        "end_date": df.index.max(),
        "high_window": p_max,
        "low_window": p_min
    }


def extract_next_earnings_date(cal, ed):
    today = dt.date.today()
    candidates = []

    def add_candidate(val):
        try:
            if isinstance(val, pd.Timestamp):
                d = val.date()
            elif isinstance(val, dt.datetime):
                d = val.date()
            elif isinstance(val, dt.date):
                d = val
            else:
                d = pd.to_datetime(val).date()
            if d >= today:
                candidates.append(d)
        except Exception:
            pass

    if isinstance(cal, dict):
        ed_val = cal.get("Earnings Date")
        if isinstance(ed_val, (list, tuple, pd.Series, np.ndarray)):
            for item in ed_val:
                add_candidate(item)
        elif ed_val is not None:
            add_candidate(ed_val)
    elif isinstance(cal, pd.DataFrame) and not cal.empty:
        if "Earnings Date" in cal.index:
            for item in cal.loc["Earnings Date"].values.flatten():
                add_candidate(item)
        elif "Earnings Date" in cal.columns:
            for item in cal["Earnings Date"].values.flatten():
                add_candidate(item)

    if isinstance(ed, pd.DataFrame) and not ed.empty:
        for idx_val in ed.index:
            add_candidate(idx_val)

    if not candidates:
        return None, None

    next_date = min(candidates)
    return next_date, (next_date - today).days


def normalize_tz_index(df):
    if df is not None and not df.empty and isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None:
            df = df.copy()
            df.index = df.index.tz_localize(None)
    return df


def extract_close_prices(raw_df, tickers):
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    if isinstance(raw_df.columns, pd.MultiIndex):
        if "Close" in raw_df.columns.get_level_values(0):
            close = raw_df["Close"]
        else:
            close = raw_df.xs("Close", axis=1, level=-1)
    else:
        close = raw_df[["Close"]].rename(columns={"Close": tickers[0]}) if "Close" in raw_df.columns else raw_df
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    return normalize_tz_index(close.dropna(how="all"))


def get_statement_row(df, candidates):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for name in candidates:
        if name in df.index:
            s = df.loc[name].dropna()
            if not s.empty:
                s.index = [str(c.year) if hasattr(c, "year") else str(c)[:4] for c in s.index]
                s = s[~s.index.duplicated(keep="first")]
                return s.sort_index()
    return pd.Series(dtype=float)


def safe_fast_info_get(fi, key_camel, key_snake, default=None):
    try:
        if hasattr(fi, "get"):
            val = fi.get(key_camel)
            if val is not None:
                return val
        return getattr(fi, key_snake, default)
    except Exception:
        return default


# ==========================================
# DOWNLOAD DATI (ANTI RATE-LIMIT) & RADAR CSV
# ==========================================
@st.cache_data(ttl=600, show_spinner=False)
def load_radar_csv(path):
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_single_cached(ticker_symbol):
    t = yf.Ticker(ticker_symbol)

    hist_d = t.history(period="3y", interval="1d", auto_adjust=True)
    if hist_d is None or hist_d.empty or "Close" not in hist_d.columns:
        raise ValueError(f"Nessuna serie storica trovata per {ticker_symbol}")
    prices = normalize_tz_index(hist_d[["Close"]].rename(columns={"Close": ticker_symbol}).dropna())
    last_close = float(prices[ticker_symbol].iloc[-1])

    try:
        hist_wk = normalize_tz_index(t.history(period="max", interval="1wk", auto_adjust=True))
    except Exception:
        hist_wk = pd.DataFrame()

    info = {}
    info_limited = False
    try:
        info = t.info or {}
    except Exception:
        info = {}

    if not info or ("regularMarketPrice" not in info and "currentPrice" not in info and "previousClose" not in info):
        info_limited = True
        try:
            fi = t.fast_info
            info = {
                "shortName": ticker_symbol,
                "currentPrice": float(safe_fast_info_get(fi, "lastPrice", "last_price", last_close) or last_close),
                "marketCap": safe_fast_info_get(fi, "marketCap", "market_cap", None),
                "currency": safe_fast_info_get(fi, "currency", "currency", "") or "",
                "sector": "N/D"
            }
        except Exception:
            info = {
                "shortName": ticker_symbol,
                "currentPrice": last_close,
                "marketCap": None,
                "currency": "",
                "sector": "N/D"
            }

    try:
        inc = t.financials
    except Exception:
        inc = pd.DataFrame()
    try:
        cf = t.cashflow
    except Exception:
        cf = pd.DataFrame()
    try:
        bs = t.balance_sheet
    except Exception:
        bs = pd.DataFrame()
    try:
        ed = t.earnings_dates
    except Exception:
        ed = pd.DataFrame()
    try:
        cal = t.calendar
    except Exception:
        cal = None

    return {
        "info": info,
        "info_limited": info_limited,
        "prices": prices,
        "hist_wk": hist_wk,
        "financials": inc,
        "cashflow": cf,
        "balance_sheet": bs,
        "earnings_dates": ed,
        "calendar": cal
    }


def fetch_single_ticker_data(ticker_symbol):
    try:
        return _fetch_single_cached(ticker_symbol)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_portfolio_prices_cached(tickers_tuple):
    tickers = list(tickers_tuple)
    raw = yf.download(tickers, period="3y", auto_adjust=True, progress=False)
    df = extract_close_prices(raw, tickers)
    if df.empty:
        raise ValueError("Download portafoglio vuoto")
    return df


def fetch_portfolio_prices(tickers_tuple):
    if not tickers_tuple:
        return pd.DataFrame()
    try:
        return _fetch_portfolio_prices_cached(tickers_tuple)
    except Exception:
        return pd.DataFrame()


# ==========================================
# CALCOLO METRICHE E SCORECARD
# ==========================================
def compute_croci(info, cf, bs):
    """
    Usa una definizione unica di Invested Capital (Total Debt + Equity - Cash)
    per rendere confrontabili tutti i titoli non finanziari.
    """
    sector = info.get("sector", "")
    if sector == "Financial Services":
        roe = info.get("returnOnEquity")
        if roe is not None:
            return roe * 100.0, "ROE (Settore Finanziario)"

    fcf_s = get_statement_row(cf, ["Free Cash Flow", "FreeCashFlow"])
    if not fcf_s.empty:
        fcf = float(fcf_s.iloc[-1])
    else:
        ocf_s = get_statement_row(cf, ["Operating Cash Flow"])
        capex_s = get_statement_row(cf, ["Capital Expenditure"])
        if not ocf_s.empty and not capex_s.empty:
            fcf = float(ocf_s.iloc[-1] + capex_s.iloc[-1])
        else:
            fcf = info.get("freeCashflow")

    debt_s = get_statement_row(bs, ["Total Debt"])
    eq_s = get_statement_row(bs, ["Stockholders Equity", "Common Stock Equity"])
    cash_s = get_statement_row(bs, ["Cash And Cash Equivalents"])

    ic = None
    ic_src = "Debt+Eq-Cash"
    if not eq_s.empty:
        debt = float(debt_s.iloc[-1]) if not debt_s.empty else 0.0
        eq = float(eq_s.iloc[-1])
        cash = float(cash_s.iloc[-1]) if not cash_s.empty else 0.0
        if (debt + eq - cash) > 0:
            ic = debt + eq - cash

    if ic is None:
        ic_s = get_statement_row(bs, ["Invested Capital"])
        if not ic_s.empty and float(ic_s.iloc[-1]) > 0:
            ic = float(ic_s.iloc[-1])
            ic_src = "IC Yahoo"

    if fcf is not None and ic is not None and ic > 0:
        return (fcf / ic) * 100.0, f"CROCI ({ic_src})"

    roe = info.get("returnOnEquity")
    return (roe * 100.0 if roe is not None else None), "ROE (Fallback)"


def get_clean_pe(info, inc, price, fx_fin_to_px, has_mismatch, info_limited=False):
    """
    Restituisce (pe_usato, stringa_dettaglio, flag_anomalia, pe_status).
    pe_status in {'ok', 'negative', 'missing'} per distinguere utili negativi da dati mancanti.
    """
    if not info_limited:
        f_pe = info.get("forwardPE")
        t_pe = info.get("trailingPE")
        if f_pe is not None and f_pe > 0 and t_pe is not None and t_pe > 0:
            ratio = f_pe / t_pe
            if ratio < 0.40 or ratio > 2.50:
                msg = f"Anomalia Yahoo Finance: Forward P/E ({f_pe:.1f}x) diverge troppo dal Trailing P/E ({t_pe:.1f}x). Applicato il Trailing P/E."
                return t_pe, f"Trailing {t_pe:.1f}x (Fwd {f_pe:.1f}x scartato)", msg, "ok"
            return f_pe, f"Fwd {f_pe:.1f}x | Trail {t_pe:.1f}x", None, "ok"
        if f_pe is not None and f_pe > 0:
            return f_pe, f"Fwd {f_pe:.1f}x", None, "ok"
        if t_pe is not None and t_pe > 0:
            return t_pe, f"Trailing {t_pe:.1f}x", None, "ok"

    # Verifica utili negativi dal conto economico (indipendente dalla valuta)
    eps_s = get_statement_row(inc, ["Diluted EPS", "Basic EPS"])
    ni_s = get_statement_row(inc, ["Net Income", "Net Income Common Stockholders"])

    if (not eps_s.empty and float(eps_s.iloc[-1]) <= 0) or (not ni_s.empty and float(ni_s.iloc[-1]) <= 0):
        return None, "Utili negativi", "Utili negativi: penalizzazione applicata sul pilastro Valutazione.", "negative"

    # Fallback da bilancio con conversione valutaria esplicita
    if has_mismatch and fx_fin_to_px is None:
        return None, "N/D (Mismatch valute)", "Valuta bilanci diversa da valuta prezzo e cambio non disponibile.", "missing"

    if not eps_s.empty and float(eps_s.iloc[-1]) > 0 and price is not None and price > 0:
        eps_conv = float(eps_s.iloc[-1]) * fx_fin_to_px
        if eps_conv > 0:
            calc_pe = float(price / eps_conv)
            note = "da Bilancio FX" if has_mismatch else "da Bilancio"
            return calc_pe, f"Trailing {calc_pe:.1f}x ({note})", None, "ok"

    mcap = info.get("marketCap")
    if mcap is not None and mcap > 0 and not ni_s.empty and float(ni_s.iloc[-1]) > 0:
        # Nota: su Londra marketCap è in GBP mentre price è in GBp; normalizziamo entrambi in valuta base
        px_cur = info.get("currency") or ""
        fin_cur = info.get("financialCurrency") or px_cur
        b_px, _ = _normalize_subunit(px_cur)
        b_fin, mult_fin = _normalize_subunit(fin_cur)
        fx_mcap = get_fx_multiplier(b_fin, b_px) if b_fin != b_px else 1.0
        if fx_mcap is not None:
            ni_conv = float(ni_s.iloc[-1]) * mult_fin * fx_mcap
            if ni_conv > 0:
                calc_pe = float(mcap / ni_conv)
                note = "MCap/Utile FX" if b_fin != b_px else "MCap/Utile"
                return calc_pe, f"Trailing {calc_pe:.1f}x ({note})", None, "ok"

    return None, "N/D (Dati non disponibili)", None, "missing"


def compute_scorecard(ticker, portfolio_tickers, single_data, port_prices, poc_years=5, use_dollar_vol=True):
    info = single_data["info"]
    info_limited = single_data.get("info_limited", False)
    inc = single_data["financials"]
    cf = single_data["cashflow"]
    bs = single_data["balance_sheet"]
    ed = single_data["earnings_dates"]
    cal = single_data.get("calendar")

    p_df = single_data["prices"]
    if p_df.empty or ticker not in p_df.columns or p_df[ticker].dropna().shape[0] < 60:
        return None
    s_price = p_df[ticker].dropna()
    rets = s_price.pct_change().dropna()
    current_price = info.get("currentPrice") or info.get("regularMarketPrice") or float(s_price.iloc[-1])

    px_cur, fin_cur, fx_fin_to_px, has_cur_mismatch = get_currency_context(info)

    flags = []
    setup_signal = None
    next_earn_date, days_to_earn = extract_next_earnings_date(cal, ed)
    poc_lbl = format_poc_window_label(poc_years)

    if info_limited:
        flags.append("Endpoint rapido Yahoo (t.info) limitato: alcuni dati ricostruiti dai bilanci annuali.")
    if has_cur_mismatch:
        if fx_fin_to_px is not None:
            flags.append(f"Valute diverse rilevate: prezzo in {px_cur}, bilanci in {fin_cur}. Conversione FX automatica applicata.")
        else:
            flags.append(f"Mismatch valutario non convertibile ({px_cur} vs {fin_cur}): rapporti prezzo/bilancio impostati su N/D.")

    # 1. Valutazione
    pe_used, val_display, pe_flag, pe_status = get_clean_pe(
        info, inc, current_price, fx_fin_to_px, has_cur_mismatch, info_limited
    )
    if pe_flag:
        flags.append(pe_flag)

    if pe_status == "ok":
        val_score = linear_score(pe_used, low=10.0, high=45.0, invert=True)
        val_has_data = True
    elif pe_status == "negative":
        val_score = 15.0
        val_has_data = True
    else:
        val_score = 50.0
        val_has_data = False

    # 2. Qualità Cassa (CROCI / ROE)
    croci_val, croci_label = compute_croci(info, cf, bs)
    if croci_val is None:
        cash_score, cash_display, cash_has_data = 50.0, "N/D", False
        if not info_limited:
            flags.append("Dati di cassa incompleti: pilastro Qualità Cassa privo di copertura.")
    else:
        cash_score = linear_score(croci_val, low=0.0, high=25.0, invert=False)
        cash_display = f"{croci_val:.1f}% ({croci_label})"
        cash_has_data = True

    # 3. Crescita & Sorprese Utili
    rev_growth = info.get("revenueGrowth")
    rev_pct = rev_growth * 100.0 if rev_growth is not None else None
    rev_tag = "Ricavi Q-YoY"
    if rev_pct is None:
        rev_s = get_statement_row(inc, ["Total Revenue", "Operating Revenue"])
        if len(rev_s) >= 2 and rev_s.iloc[-2] > 0:
            rev_pct = float((rev_s.iloc[-1] / rev_s.iloc[-2] - 1.0) * 100.0)
            rev_tag = "Ricavi Ann-YoY"

    avg_surprise = None
    if ed is not None and not ed.empty and "Surprise(%)" in ed.columns:
        valid_surp = ed["Surprise(%)"].dropna().head(4)
        if not valid_surp.empty:
            avg_surprise = float(valid_surp.mean())

    s_rev = linear_score(rev_pct, low=-5.0, high=30.0) if rev_pct is not None else None
    s_surp = linear_score(avg_surprise, low=-10.0, high=15.0) if avg_surprise is not None else None
    if s_rev is not None and s_surp is not None:
        growth_score = 0.6 * s_rev + 0.4 * s_surp
        growth_display = f"{rev_tag} {rev_pct:+.1f}% | Sorpr. 4Q {avg_surprise:+.1f}%"
        growth_has_data = True
    elif s_rev is not None:
        growth_score = s_rev
        growth_display = f"{rev_tag} {rev_pct:+.1f}% (Sorpr. N/D)"
        growth_has_data = True
    else:
        growth_score, growth_display, growth_has_data = 50.0, "N/D", False

    # 4. Rischio Puro (Downside Volatility annualizzata + CVaR 5% giornaliero)
    downside_diff = np.minimum(0.0, rets)
    down_vol_pct = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(252) * 100.0)
    q05 = np.percentile(rets, 5)
    tail_rets = rets[rets <= q05]
    cvar_5_pct = float(tail_rets.mean() * 100.0) if len(tail_rets) > 0 else float(q05 * 100.0)

    cum = (1.0 + rets).cumprod()
    curr_dd_pct = float((cum.iloc[-1] / cum.max() - 1.0) * 100.0)
    max_dd = float((cum / cum.cummax() - 1.0).min() * 100.0)

    risk_score = linear_score(down_vol_pct, low=10.0, high=38.0, invert=True)
    risk_display = f"DownVol {down_vol_pct:.1f}% | CVaR 5% {cvar_5_pct:.2f}%"
    risk_has_data = True
    if down_vol_pct > 30.0:
        flags.append(f"Volatilità negativa elevata ({down_vol_pct:.1f}% annua): calibrare con attenzione la size.")

    # 5. Struttura Volumi & POC
    vp = compute_volume_profile(single_data.get("hist_wk"), lookback_years=poc_years, n_bins=POC_BINS, use_dollar_volume=use_dollar_vol)
    if vp is not None:
        poc_price = vp["poc_price"]
        dist_poc_pct = float((current_price - poc_price) / poc_price * 100.0)
        poc_score = score_poc_distance(dist_poc_pct)
        overhead_vol_pct = float(vp["volumes"][vp["centers"] > current_price].sum() / vp["total_vol"] * 100.0)
        poc_has_data = True

        if -10.0 <= dist_poc_pct <= 10.0:
            pos_lbl = "nel cluster"
        elif dist_poc_pct > 10.0:
            pos_lbl = "sopra POC"
        else:
            pos_lbl = "sotto POC"
        poc_display = f"POC {poc_lbl}: {poc_price:.2f} ({dist_poc_pct:+.1f}% · {pos_lbl})"

        if dist_poc_pct < -15.0:
            flags.append(f"Prezzo lontano sotto il POC {poc_lbl} ({dist_poc_pct:+.1f}%): massa di volumi sopra la testa come resistenza.")
        elif dist_poc_pct > 20.0:
            flags.append(f"Prezzo lontano sopra il POC {poc_lbl} ({dist_poc_pct:+.1f}%): il supporto principale di volumi è distante in basso.")

        if -10.0 <= dist_poc_pct <= 12.0 and curr_dd_pct <= -20.0:
            setup_signal = (
                f"🎯 **Zona Setup POC attiva:** titolo in drawdown del **{curr_dd_pct:.1f}%** dai massimi 3Y "
                f"e dentro il cluster del POC {poc_lbl} (**{dist_poc_pct:+.1f}%**). "
                "Controlla nella tab **Volume Profile & POC** e fai il double-check su TradingView."
            )
    else:
        poc_price = None
        dist_poc_pct = None
        overhead_vol_pct = None
        poc_score = 50.0
        poc_display = "Dati settimanali non disponibili"
        poc_has_data = False

    # 6. Portfolio Fit (Correlazione intera + Comportamento nel 5% di giorni peggiori del portafoglio)
    valid_port = [p for p in portfolio_tickers if p in port_prices.columns and p != ticker]
    corr_matrix = None
    if valid_port and ticker in port_prices.columns:
        port_rets = port_prices[[ticker] + valid_port].pct_change().dropna()
        if len(port_rets) > 30:
            corr_matrix = port_rets.corr()
            avg_corr = float(corr_matrix.loc[ticker, valid_port].mean())
            ew_port = port_rets[valid_port].mean(axis=1)
            q05_p = float(ew_port.quantile(0.05))
            worst_mask = ew_port <= q05_p
            tail_ticker = float(port_rets.loc[worst_mask, ticker].mean() * 100.0)
            tail_port = float(ew_port.loc[worst_mask].mean() * 100.0)

            fit_score = linear_score(avg_corr, low=0.10, high=0.85, invert=True)
            fit_display = f"Corr {avg_corr:.2f} | Coda 5% {tail_ticker:+.2f}%"
            if avg_corr > 0.70:
                flags.append(f"Alta correlazione col portafoglio ({avg_corr:.2f}): scarsa diversificazione.")
            if tail_port < 0 and tail_ticker < tail_port * 1.4:
                flags.append(f"Amplifica i crolli: nel 5% di sedute peggiori del portafoglio ({tail_port:+.2f}%) il titolo fa in media {tail_ticker:+.2f}%.")
        else:
            fit_score, fit_display = None, "Storico insufficiente"
    else:
        fit_score, fit_display = None, "Escluso (nessun portafoglio)"

    pillars = {
        "Valutazione": {"score": val_score, "detail": val_display, "has_data": val_has_data},
        "Qualità Cassa": {"score": cash_score, "detail": cash_display, "has_data": cash_has_data},
        "Crescita & Sorprese": {"score": growth_score, "detail": growth_display, "has_data": growth_has_data},
        "Rischio (Downside)": {"score": risk_score, "detail": risk_display, "has_data": risk_has_data},
        "Struttura POC": {"score": poc_score, "detail": poc_display, "has_data": poc_has_data},
        "Portfolio Fit": {"score": fit_score, "detail": fit_display, "has_data": fit_score is not None},
    }

    core_names = ["Valutazione", "Qualità Cassa", "Crescita & Sorprese", "Rischio (Downside)", "Struttura POC"]
    covered_core = sum(1 for k in core_names if pillars[k]["has_data"])

    return {
        "pillars": pillars,
        "covered_core": covered_core,
        "total_core": len(core_names),
        "flags": flags,
        "setup_signal": setup_signal,
        "next_earn_date": next_earn_date,
        "days_to_earn": days_to_earn,
        "volume_profile": vp,
        "drawdown": (cum / cum.cummax() - 1.0) * 100.0,
        "corr_matrix": corr_matrix,
        "currency_ctx": {
            "px_cur": px_cur,
            "fin_cur": fin_cur,
            "fx_fin_to_px": fx_fin_to_px,
            "has_mismatch": has_cur_mismatch,
        },
        "raw": {
            "pe": pe_used,
            "pe_status": pe_status,
            "croci": croci_val,
            "rev_growth": rev_pct,
            "down_vol": down_vol_pct,
            "cvar_5": cvar_5_pct,
            "max_dd": max_dd,
            "curr_dd": curr_dd_pct,
            "poc_price": poc_price,
            "dist_poc": dist_poc_pct,
            "poc_score": poc_score,
            "overhead_vol": overhead_vol_pct
        },
        "name": info.get("shortName", ticker),
        "sector": info.get("sector", "N/A"),
        "currency": px_cur,
        "price": current_price
    }


# ==========================================
# FUNZIONI REVERSE DCF, PORTAFOGLIO & REPORT
# ==========================================
def solve_implied_fcf_growth(market_cap, base_fcf, ke, term_g, years=10):
    """
    Trova il CAGR FCF 10Y implicito scontando al costo dell'equity (ke).
    Restituisce (g, status) con status in {'ok', 'below_min', 'above_max', 'invalid'}.
    """
    if market_cap is None or base_fcf is None or market_cap <= 0 or base_fcf <= 0 or ke <= term_g:
        return None, "invalid"

    def dcf_value(g):
        pv = sum(base_fcf * ((1.0 + g) ** t) / ((1.0 + ke) ** t) for t in range(1, years + 1))
        tv = (base_fcf * ((1.0 + g) ** years) * (1.0 + term_g)) / (ke - term_g)
        return pv + tv / ((1.0 + ke) ** years)

    lo, hi = -0.35, 1.00
    if dcf_value(lo) > market_cap:
        return None, "below_min"
    if dcf_value(hi) < market_cap:
        return None, "above_max"

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if dcf_value(mid) < market_cap:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), "ok"


def convert_fcf_to_mcap_currency(base_fcf, info):
    """Converte il FCF (in financialCurrency) nella valuta della Market Cap (valuta base di quotazione)."""
    if base_fcf is None:
        return None, False
    px_cur = info.get("currency") or ""
    fin_cur = info.get("financialCurrency") or px_cur
    b_px, _ = _normalize_subunit(px_cur)
    b_fin, mult_fin = _normalize_subunit(fin_cur)
    if b_fin == b_px:
        return float(base_fcf) * mult_fin, False
    fx = get_fx_multiplier(b_fin, b_px)
    if fx is None:
        return None, True
    return float(base_fcf) * mult_fin * fx, False


def extract_financial_kpis(single_data):
    inc = single_data["financials"]
    cf = single_data["cashflow"]
    bs = single_data["balance_sheet"]
    info = single_data["info"]

    rev_s = get_statement_row(inc, ["Total Revenue", "Operating Revenue"])
    ni_s = get_statement_row(inc, ["Net Income", "Net Income Common Stockholders"])
    ebitda_s = get_statement_row(inc, ["EBITDA", "Normalized EBITDA"])
    fcf_s = get_statement_row(cf, ["Free Cash Flow", "FreeCashFlow"])
    if fcf_s.empty:
        ocf_s = get_statement_row(cf, ["Operating Cash Flow"])
        capex_s = get_statement_row(cf, ["Capital Expenditure"])
        if not ocf_s.empty and not capex_s.empty:
            cy = ocf_s.index.intersection(capex_s.index)
            fcf_s = ocf_s.loc[cy] + capex_s.loc[cy]

    debt_s = get_statement_row(bs, ["Total Debt"])
    cash_s = get_statement_row(bs, ["Cash And Cash Equivalents"])

    rev_cagr = None
    if len(rev_s) >= 2 and rev_s.iloc[0] > 0:
        rev_cagr = ((rev_s.iloc[-1] / rev_s.iloc[0]) ** (1.0 / (len(rev_s) - 1)) - 1.0) * 100.0

    fcf_to_ni = None
    if not fcf_s.empty and not ni_s.empty:
        cy = fcf_s.index.intersection(ni_s.index)
        if len(cy) > 0 and ni_s.loc[cy[-1]] > 0:
            fcf_to_ni = float(fcf_s.loc[cy[-1]] / ni_s.loc[cy[-1]])

    nd_ebitda = None
    if not debt_s.empty and not ebitda_s.empty and ebitda_s.iloc[-1] > 0:
        cash_last = float(cash_s.iloc[-1]) if not cash_s.empty else 0.0
        nd_ebitda = float((float(debt_s.iloc[-1]) - cash_last) / float(ebitda_s.iloc[-1]))

    mcap = info.get("marketCap")
    raw_fcf = float(fcf_s.iloc[-1]) if not fcf_s.empty else info.get("freeCashflow")
    conv_fcf, fx_err = convert_fcf_to_mcap_currency(raw_fcf, info)

    is_fin = info.get("sector") == "Financial Services"
    fcf_yield = None
    implied_g_10 = None
    if not is_fin and not fx_err and mcap and conv_fcf and mcap > 0 and conv_fcf > 0:
        fcf_yield = (conv_fcf / mcap) * 100.0
        g_val, g_st = solve_implied_fcf_growth(mcap, conv_fcf, 0.10, 0.025, years=10)
        if g_st == "ok" and g_val is not None:
            implied_g_10 = g_val * 100.0

    hist_fcf_cagr = None
    if len(fcf_s) >= 2 and fcf_s.iloc[0] > 0 and fcf_s.iloc[-1] > 0:
        hist_fcf_cagr = ((fcf_s.iloc[-1] / fcf_s.iloc[0]) ** (1.0 / (len(fcf_s) - 1)) - 1.0) * 100.0

    return {
        "rev_cagr": rev_cagr,
        "fcf_to_ni": fcf_to_ni,
        "nd_ebitda": nd_ebitda,
        "fcf_yield": fcf_yield,
        "implied_g_10": implied_g_10,
        "hist_fcf_cagr": hist_fcf_cagr,
    }


def build_markdown_report(ticker, res, active_weights, final_score, verdict, sizing, poc_years, poc_mode, fin_kpi):
    today_str = dt.date.today().strftime("%Y-%m-%d")
    poc_lbl = format_poc_window_label(poc_years)
    earn_str = (
        f"{res['next_earn_date'].strftime('%d/%m/%Y')} (tra {res['days_to_earn']} giorni)"
        if res["next_earn_date"] is not None else "Non disponibile"
    )
    score_line = f"**{final_score:.1f}/100** — {verdict}" if final_score is not None else verdict

    lines = [
        f"# Scheda Operativa — {res['name']} ({ticker})",
        f"- **Data analisi:** {today_str}",
        f"- **Settore:** {res['sector']}",
        f"- **Prezzo:** {res['price']:.2f} {res['currency']}",
        f"- **Copertura dati:** {res['covered_core']}/{res['total_core']} pilastri aziendali",
        f"- **Score Finale:** {score_line}",
        f"- **Position Sizing suggerito:** {sizing}",
        f"- **Prossimi Utili:** {earn_str}",
        "",
        "## Dettaglio dei 6 Pilastri",
        "| Pilastro | Score | Peso Effettivo | Dettaglio |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for k, v in res["pillars"].items():
        sc_txt = f"{v['score']:.0f}/100" if (v["score"] is not None and v["has_data"]) else "N/D"
        lines.append(f"| {k} | {sc_txt} | {active_weights[k]*100:.1f}% | {v['detail']} |")

    lines.extend(["", f"## Volume Profile & Livelli POC ({poc_lbl} · {poc_mode})"])
    vp = res["volume_profile"]
    if vp is not None:
        dist_p = (res["price"] - vp["poc_price"]) / vp["poc_price"] * 100.0
        ov_txt = f"{res['raw']['overhead_vol']:.1f}%" if res["raw"]["overhead_vol"] is not None else "N/D"
        lines.append(f"- **POC Principale:** {vp['poc_price']:.2f} {res['currency']} ({dist_p:+.1f}%)")
        lines.append(f"- **Overhead Volume sopra il prezzo:** {ov_txt}")
        if vp["hvn_prices"]:
            for idx_h, hp in enumerate(vp["hvn_prices"], start=1):
                dh = (res["price"] - hp) / hp * 100.0
                lines.append(f"- **HVN Secondario #{idx_h}:** {hp:.2f} {res['currency']} ({dh:+.1f}%)")
        else:
            lines.append("- **HVN Secondari:** Nessun picco secondario rilevante separato dal POC.")
    else:
        lines.append("- Dati Volume Profile non disponibili.")

    rev_cagr_txt = f"{fin_kpi['rev_cagr']:+.1f}%" if fin_kpi["rev_cagr"] is not None else "N/D"
    fcf_ni_txt = f"{fin_kpi['fcf_to_ni']:.2f}x" if fin_kpi["fcf_to_ni"] is not None else "N/D"
    nd_ebitda_txt = f"{fin_kpi['nd_ebitda']:.2f}x" if fin_kpi["nd_ebitda"] is not None else "N/D"
    fcf_yield_txt = f"{fin_kpi['fcf_yield']:.2f}%" if fin_kpi["fcf_yield"] is not None else "N/D"
    implied_g_txt = f"{fin_kpi['implied_g_10']:.1f}% / anno" if fin_kpi["implied_g_10"] is not None else "N/D"
    hist_fcf_txt = f"{fin_kpi['hist_fcf_cagr']:.1f}% / anno" if fin_kpi["hist_fcf_cagr"] is not None else "N/D"

    lines.extend([
        "",
        "## Bilanci & Reverse DCF (Costo Equity 10% · g_term 2.5%)",
        f"- **CAGR Ricavi Storico:** {rev_cagr_txt}",
        f"- **FCF / Utile Netto:** {fcf_ni_txt}",
        f"- **Debito Netto / EBITDA:** {nd_ebitda_txt}",
        f"- **FCF Yield Attuale:** {fcf_yield_txt}",
        f"- **Crescita FCF Implicita (10Y):** {implied_g_txt}",
        f"- **CAGR FCF Storico:** {hist_fcf_txt}",
        "",
        "## Flag Diagnostici & Setup",
    ])
    if res["setup_signal"]:
        lines.append(f"- {res['setup_signal']}")
    if res["flags"]:
        for fl in res["flags"]:
            lines.append(f"- ⚠️ {fl}")
    if not res["setup_signal"] and not res["flags"]:
        lines.append("- Nessuna criticità rilevata.")

    lines.extend([
        "",
        "## Note Personali & Verifica TradingView",
        "- Conferma Fixed Range Volume Profile: ",
        "- Pattern di rottura / congestione: ",
        "- Tesi di ingresso e invalidazione: ",
    ])
    return "\n".join(lines)


def portfolio_stats(rets_df, weights_arr, mar_annual=0.02):
    port_r = rets_df.values @ weights_arr
    eq = pd.Series((1.0 + port_r).cumprod(), index=rets_df.index)

    # CAGR geometrico reale (evita il bias positivo da volatility drag)
    ann_ret = float(eq.iloc[-1] ** (252.0 / len(eq)) - 1.0)
    ann_vol = float(port_r.std() * np.sqrt(252))

    mar_d = (1.0 + mar_annual) ** (1.0 / 252.0) - 1.0
    down_d = np.minimum(0.0, port_r - mar_d)
    down_vol = float(np.sqrt(np.mean(down_d ** 2)) * np.sqrt(252))
    sortino = (ann_ret - mar_annual) / down_vol if down_vol > 0 else 0.0

    dd = (eq / eq.cummax() - 1.0) * 100.0
    max_dd = float(dd.min())

    cov_ann = rets_df.cov().values * 252.0
    port_var = float(weights_arr.T @ cov_ann @ weights_arr)
    port_sigma = np.sqrt(port_var) if port_var > 0 else 1e-9
    mrc = (cov_ann @ weights_arr) / port_sigma
    rc_pct = (weights_arr * mrc) / port_sigma * 100.0

    return {
        "ann_ret": ann_ret * 100.0,
        "ann_vol": ann_vol * 100.0,
        "sortino": sortino,
        "max_dd": max_dd,
        "equity": eq * 100.0,
        "drawdown": dd,
        "rc_pct": pd.Series(rc_pct, index=rets_df.columns)
    }


# ==========================================
# SIDEBAR (PESI BLOCCATI + FINESTRA POC FINO A 20Y/MAX)
# ==========================================
with st.sidebar:
    st.title("⚙️ Parametri Modello")
    ticker_input = st.text_input("Ticker da analizzare", value="NVDA", help="Es. NVDA, GOOGL, MSFT, ASML.AS, RACE.MI").strip().upper()
    portfolio_input = st.text_input(
        "Il tuo portafoglio attuale (separati da virgola)",
        value="SPY, GLD, TLT, SHY",
        placeholder="Lascia vuoto per escludere Portfolio Fit",
        help="Usato per Portfolio Fit e per il simulatore Prima/Dopo."
    )

    st.divider()
    st.subheader("Impostazioni Volume Profile")
    poc_years = st.select_slider(
        "Finestra POC (Anni)",
        options=[1, 2, 3, 5, 7, 10, 15, 20, "Max"],
        value=5,
        help="Scegli lo storico settimanale su cui calcolare il POC (fino a 20 anni o tutto lo storico disponibile)."
    )
    poc_mode = st.radio(
        "Pesatura volumi",
        options=["Dollar Volume", "Volume puro (TradingView)"],
        index=0,
        help="Dollar Volume pesa il capitale reale scambiato; Volume puro replica l'impostazione standard di TradingView."
    )
    use_dollar_vol = (poc_mode == "Dollar Volume")

    st.button("Analizza Titolo", type="primary", use_container_width=True)
    if st.button("🔄 Svuota Cache & Riprova", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("peer_result", None)
        st.rerun()

    st.divider()
    st.subheader("Pesi Standard (Bloccati)")
    st.caption("Pesi fissi del framework per evitare scelte discrezionali.")
    weights_df = pd.DataFrame({
        "Pilastro": list(STANDARD_WEIGHTS.keys()),
        "Peso": [f"{int(v*100)}%" for v in STANDARD_WEIGHTS.values()]
    })
    st.dataframe(weights_df, hide_index=True, use_container_width=True)


# ==========================================
# CARICAMENTO DATI TITOLO TARGET
# ==========================================
st.title("📊 Systematic Equity Scorecard")

port_list = [p.strip().upper() for p in portfolio_input.split(",") if p.strip()]
all_for_port = tuple(dict.fromkeys([ticker_input] + port_list))
poc_lbl_ui = format_poc_window_label(poc_years)

with st.spinner(f"Scaricamento dati, bilanci e storico completo per {ticker_input}..."):
    single_data = fetch_single_ticker_data(ticker_input)
    port_prices = fetch_portfolio_prices(all_for_port) if port_list else pd.DataFrame()

res = compute_scorecard(
    ticker_input, port_list, single_data, port_prices,
    poc_years=poc_years, use_dollar_vol=use_dollar_vol
) if single_data else None

final_score = None
active_weights = STANDARD_WEIGHTS.copy()
verdict, color, sizing = "", "#8B949E", ""
has_enough_data = False

if res is not None:
    has_portfolio = res["corr_matrix"] is not None
    active_raw = STANDARD_WEIGHTS.copy()
    if not has_portfolio:
        active_raw["Portfolio Fit"] = 0.0
    total_w = sum(active_raw.values()) or 1.0
    active_weights = {k: v / total_w for k, v in active_raw.items()}

    # Copertura dati: sospende il verdetto se mancano 2 o più pilastri aziendali
    has_enough_data = res["covered_core"] >= 4
    if has_enough_data:
        final_score = sum(
            res["pillars"][k]["score"] * active_weights[k]
            for k in active_weights
            if res["pillars"][k]["score"] is not None
        )
        if final_score >= 70:
            verdict, color, sizing = "CANDIDATO FORTE", "#2EA043", "3.5% – 5.0% (Equal-weight 20-30 titoli)"
        elif final_score >= 52:
            verdict, color, sizing = "WATCHLIST / NEUTRO", "#D29922", "0% – 2.5% (Attendere trigger o prezzo migliore)"
        else:
            verdict, color, sizing = "SCARTATO", "#F85149", "0% (Non supera la soglia sistematica)"
    else:
        final_score = None
        verdict, color, sizing = "DATI INSUFFICIENTI", "#8B949E", "Non calcolabile (mancano 2+ pilastri)"

    fin_kpi_report = extract_financial_kpis(single_data)
    md_report = build_markdown_report(
        ticker_input, res, active_weights, final_score, verdict, sizing,
        poc_years, poc_mode, fin_kpi_report
    )
    with st.sidebar:
        st.divider()
        st.subheader("Diario Operativo")
        st.download_button(
            label=f"💾 Salva Scheda {ticker_input} (.md)",
            data=md_report,
            file_name=f"scheda_{ticker_input}_{dt.date.today().strftime('%Y%m%d')}.md",
            mime="text/markdown",
            use_container_width=True
        )

tab_score, tab_poc, tab_fin, tab_port, tab_peer, tab_radar = st.tabs([
    "📊 Scorecard Titolo",
    "📉 Volume Profile & POC",
    "📑 Bilanci & Reverse DCF",
    "⚖️ Impatto Portafoglio",
    "🔍 Screener Settoriale",
    "🏆 Radar Mercato"
])


# ==========================================
# TAB 1: SCORECARD TITOLO
# ==========================================
with tab_score:
    if single_data is None:
        st.error(
            f"Impossibile scaricare i dati per **{ticker_input}**. "
            "Verifica il suffisso di borsa (es. `.MI`, `.AS`) oppure premi **Svuota Cache & Riprova** nella sidebar."
        )
    elif res is None:
        st.error("Serie storica insufficiente (servono almeno 60 sedute di borsa).")
    else:
        if not has_enough_data:
            st.warning(
                f"Copertura dati parziale (**{res['covered_core']}/{res['total_core']}** pilastri aziendali disponibili). "
                "Il verdetto viene sospeso per evitare punteggi falsati. Premi **Svuota Cache & Riprova** se Yahoo Finance è momentaneamente limitato."
            )

        if res["days_to_earn"] is not None and 0 <= res["days_to_earn"] <= 14:
            st.error(
                f"📅 **Event Risk — Trimestrale tra {res['days_to_earn']} giorni "
                f"({res['next_earn_date'].strftime('%d/%m/%Y')}):** "
                "rischio gap improvviso elevato sui livelli di supporto/resistenza."
            )

        if res["setup_signal"]:
            st.success(res["setup_signal"])

        earn_line = (
            f"Prossimi utili: <b>{res['next_earn_date'].strftime('%d/%m/%Y')}</b> (tra {res['days_to_earn']} gg)"
            if res["next_earn_date"] is not None else "Prossimi utili: <b>N/D</b>"
        )
        score_html = (
            f"{final_score:.1f}<span style='font-size:1.3rem; color:#8B949E;'>/100</span>"
            if final_score is not None else "N/D"
        )

        c1, c2 = st.columns([1.2, 2.2], gap="large")
        with c1:
            st.markdown(f"""
            <div class="score-card">
                <div class="muted">{res['name']} ({ticker_input}) · {res['sector']}</div>
                <div class="score-value" style="color: {color};">{score_html}</div>
                <div class="verdict-badge" style="background-color:{color}22; color:{color}; border: 1px solid {color};">{verdict}</div>
                <div class="muted" style="margin-top:0.9rem;">Prezzo attuale: <b>{res['price']:.2f} {res['currency']}</b></div>
                <div class="muted" style="margin-top:0.3rem;">Copertura dati: <b>{res['covered_core']}/{res['total_core']} pilastri</b></div>
                <div class="muted" style="margin-top:0.3rem;">Position Sizing suggerito: <b>{sizing}</b></div>
                <div class="muted" style="margin-top:0.3rem;">{earn_line}</div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            if res["flags"]:
                st.subheader("⚠️ Flag Diagnostici")
                for f in res["flags"]:
                    st.warning(f)
            else:
                st.success("Nessuna criticità strutturale rilevata sui pilastri attivi.")

        with c2:
            categories = [k for k, v in res["pillars"].items() if v["score"] is not None]
            values = [res["pillars"][k]["score"] for k in categories]
            benchmark = [70] * len(categories)

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=benchmark + [benchmark[0]],
                theta=categories + [categories[0]],
                fill="none",
                name="Soglia Target (70)",
                line=dict(color="#8B949E", dash="dash", width=1.5)
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=ticker_input,
                line=dict(color=color, width=2.5),
                fillcolor=f"rgba({int(color[1:3],16)}, {int(color[3:5],16)}, {int(color[5:7],16)}, 0.25)"
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="#0D1117",
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="#30363D", tickfont=dict(color="#8B949E")),
                    angularaxis=dict(gridcolor="#30363D", tickfont=dict(color="#E6EDF3", size=12))
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E6EDF3"),
                legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
                margin=dict(l=40, r=40, t=40, b=20),
                height=370
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        st.subheader("Dettaglio dei 6 Pilastri")
        cols = st.columns(3)
        for idx, (k, v) in enumerate(res["pillars"].items()):
            with cols[idx % 3]:
                s = v["score"]
                w_pct = active_weights[k] * 100.0
                if s is None or not v["has_data"]:
                    score_txt, bar_color, bar_width = "N/D", "#484F58", 0
                else:
                    score_txt = f"{s:.0f}/100"
                    bar_color = "#2EA043" if s >= 70 else ("#D29922" if s >= 45 else "#F85149")
                    bar_width = s

                st.markdown(f"""
                <div class="pillar-box">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <b>{k}</b>
                        <span style="color:{bar_color}; font-weight:700;">{score_txt}</span>
                    </div>
                    <div class="muted" style="margin:0.25rem 0 0.5rem 0;">{v['detail']} · Peso effettivo: {w_pct:.1f}%</div>
                    <div style="background:#21262D; height:6px; border-radius:4px; overflow:hidden;">
                        <div style="width:{bar_width}%; background:{bar_color}; height:100%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.subheader("Profilo di Drawdown (3 Anni)")
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=res["drawdown"].index,
                y=res["drawdown"].values,
                fill="tozeroy",
                line=dict(color="#F85149", width=1.5),
                fillcolor="rgba(248, 81, 73, 0.2)",
                name="Drawdown %"
            ))
            fig_dd.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#0D1117",
                yaxis_title="Drawdown (%)",
                margin=dict(l=10, r=10, t=10, b=10),
                height=320
            )
            st.plotly_chart(fig_dd, use_container_width=True)

        with g2:
            st.subheader("Matrice di Correlazione col Portafoglio")
            if res["corr_matrix"] is not None:
                fig_corr = px.imshow(
                    res["corr_matrix"],
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1
                )
                fig_corr.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=320
                )
                st.plotly_chart(fig_corr, use_container_width=True)
            else:
                st.info("Inserisci almeno un ticker diverso nel portafoglio a sinistra per attivare Portfolio Fit.")


# ==========================================
# TAB 2: VOLUME PROFILE, POC & HVN SECONDARI
# ==========================================
with tab_poc:
    if single_data is None or res is None:
        st.warning("Seleziona un ticker valido nella sidebar.")
    else:
        st.subheader(f"Volume Profile Weekly ({poc_lbl_ui}) · POC & Nodi Secondari — {ticker_input}")

        with st.expander("ℹ️ Cos'è il POC, cosa sono gli HVN e nota sui prezzi rettificati"):
            st.markdown("""
            **POC (Point of Control):** indica il centro della fascia di prezzo con il volume di scambi più alto nella finestra scelta (regolabile fino a 20 anni o Max dalla sidebar). Agisce come un **cluster volumetrico** attorno al livello.

            **HVN (High Volume Nodes — linee punteggiate gialle):** fino a 2 picchi secondari di volume ben separati dal POC principale. Mostrano il supporto successivo se il POC cede o il primo vero ostacolo sopra il prezzo.

            **Overhead Volume (%):** la quota di volumi scambiati *sopra* il prezzo attuale.

            **Nota per il confronto con TradingView:** Yahoo Finance fornisce serie storiche rettificate per split e dividendi (`auto_adjust=True`). Su titoli con dividendi elevati, i livelli storici del POC possono differire da TradingView a meno di attivare il tasto **ADJ** in basso a destra sul grafico di TradingView.

            **Curva di Scoring POC:**
            * **Dentro il cluster (`-10%` a `+10%`) → Score 75–100:** zona ideale (picco tra `0%` e `+5%`).
            * **Lontano sopra (`+15%` a `+40%`) → Score 40–72:** supporto principale distante in basso.
            * **Lontano sotto (`-20%` a `-35%`) → Score 18–25:** cluster volumetrico sopra la testa come resistenza.
            """)

        vp = res["volume_profile"]

        if vp is None:
            st.warning("Storico settimanale insufficiente per calcolare il Volume Profile.")
        else:
            cur_p = res["price"]
            dist_poc = (cur_p - vp["poc_price"]) / vp["poc_price"] * 100.0
            poc_sc = score_poc_distance(dist_poc)
            dd_win = (cur_p / vp["high_window"] - 1.0) * 100.0
            ov_vol = res["raw"]["overhead_vol"]

            if -10.0 <= dist_poc <= 10.0:
                poc_delta_txt, poc_delta_col = "Nel cluster POC", "normal"
            elif dist_poc > 10.0:
                poc_delta_txt, poc_delta_col = "Sopra il cluster", "off"
            else:
                poc_delta_txt, poc_delta_col = "Sotto il cluster", "inverse"

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("POC Principale", f"{vp['poc_price']:.2f} {res['currency']}")
            k2.metric("Distanza dal POC", f"{dist_poc:+.1f}%", delta=poc_delta_txt, delta_color=poc_delta_col)
            k3.metric("Score POC", f"{poc_sc:.0f}/100")
            k4.metric("Overhead Vol", f"{ov_vol:.1f}%" if ov_vol is not None else "N/D", help="Quota dei volumi scambiati sopra il prezzo attuale.")
            k5.metric(f"Drawdown da Max {poc_lbl_ui}", f"{dd_win:.1f}%")

            if vp["hvn_prices"]:
                hvn_parts = []
                for idx_h, hp in enumerate(vp["hvn_prices"], start=1):
                    dh = (cur_p - hp) / hp * 100.0
                    pos = "sotto" if dh >= 0 else "sopra"
                    hvn_parts.append(f"**HVN #{idx_h}:** {hp:.2f} {res['currency']} ({dh:+.1f}%, nodo {pos} il prezzo)")
                st.caption("Nodi secondari rilevati → " + "  ·  ".join(hvn_parts))

            if -10.0 <= dist_poc <= 10.0:
                st.success(f"**Lettura rapida:** {ticker_input} si trova dentro il cluster del POC ({dist_poc:+.1f}%). La concentrazione di volumi è stretta attorno al prezzo.")
            elif dist_poc > 10.0:
                st.info(f"**Lettura rapida:** {ticker_input} quota sopra il cluster del POC ({dist_poc:+.1f}%). Più si allontana, meno il POC riesce a proteggere in caso di storno.")
            elif -15.0 <= dist_poc < -10.0:
                st.warning(f"**Lettura rapida:** {ticker_input} è appena sotto il bordo inferiore del cluster POC ({dist_poc:+.1f}%). Zona di transizione da monitorare.")
            else:
                st.error(f"**Lettura rapida:** {ticker_input} quota lontano sotto il POC ({dist_poc:+.1f}%). Il cluster principale di volumi sta sopra la testa come resistenza.")

            st.caption(
                f"Modalità: **{poc_mode}** · {POC_BINS} fasce di prezzo · Prezzi rettificati (ADJ) · "
                f"Intervallo: **{vp['start_date'].strftime('%Y-%m-%d')}** → **{vp['end_date'].strftime('%Y-%m-%d')}**"
            )

            fig_vp = go.Figure()
            hvn_set = set(vp["hvn_idxs"])
            bar_colors = []
            for i in range(len(vp["centers"])):
                if i == vp["poc_idx"]:
                    bar_colors.append("#F0883E")
                elif i in hvn_set:
                    bar_colors.append("#D29922")
                else:
                    bar_colors.append("rgba(88, 166, 255, 0.35)")

            fig_vp.add_trace(go.Bar(
                x=vp["volumes"],
                y=vp["centers"],
                orientation="h",
                xaxis="x2",
                marker_color=bar_colors,
                name="Volume Profile",
                hoverinfo="skip",
                showlegend=False
            ))
            fig_vp.add_trace(go.Scatter(
                x=vp["weekly_close"].index,
                y=vp["weekly_close"].values,
                mode="lines",
                name="Chiusura Weekly",
                line=dict(color="#E6EDF3", width=2.2)
            ))
            fig_vp.add_hline(
                y=vp["poc_price"],
                line_dash="dash",
                line_color="#F0883E",
                line_width=2.2,
                annotation_text=f"POC {vp['poc_price']:.2f}",
                annotation_position="bottom left",
                annotation_font_color="#F0883E"
            )
            for idx_h, hp in enumerate(vp["hvn_prices"], start=1):
                fig_vp.add_hline(
                    y=hp,
                    line_dash="dot",
                    line_color="#D29922",
                    line_width=1.4,
                    annotation_text=f"HVN #{idx_h}: {hp:.2f}",
                    annotation_position="top left",
                    annotation_font_color="#D29922"
                )

            max_v = float(vp["volumes"].max())
            fig_vp.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#0D1117",
                yaxis_title=f"Prezzo ({res['currency']})",
                xaxis=dict(domain=[0, 1]),
                xaxis2=dict(
                    overlaying="x",
                    side="top",
                    showgrid=False,
                    showticklabels=False,
                    range=[max_v * 3.5, 0]
                ),
                margin=dict(l=10, r=10, t=20, b=10),
                height=440,
                showlegend=False
            )
            st.plotly_chart(fig_vp, use_container_width=True)

            st.subheader("Posizione del titolo sulla Curva di Scoring POC")
            xs = np.linspace(-40, 40, 250)
            ys = [score_poc_distance(x) for x in xs]
            clamped_x = float(np.clip(dist_poc, -40.0, 40.0))

            fig_curve = go.Figure()
            fig_curve.add_vrect(x0=-10, x1=10, fillcolor="rgba(46, 160, 67, 0.14)", line_width=0, annotation_text="Cluster POC (-10% / +10%)", annotation_position="top")
            fig_curve.add_vrect(x0=-35, x1=-15, fillcolor="rgba(248, 81, 73, 0.14)", line_width=0, annotation_text="POC Sopra la Testa", annotation_position="top")
            fig_curve.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Curva Score POC", line=dict(color="#58A6FF", width=2.5)))
            fig_curve.add_trace(go.Scatter(
                x=[clamped_x], y=[poc_sc],
                mode="markers+text",
                text=[f"{ticker_input} ({dist_poc:+.1f}%)"],
                textposition="top center",
                name=ticker_input,
                marker=dict(size=14, color="#F0883E", line=dict(width=2, color="#FFFFFF"))
            ))
            fig_curve.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#0D1117",
                xaxis_title="Distanza Prezzo dal POC (%)",
                yaxis_title="Punteggio POC (0–100)",
                yaxis=dict(range=[0, 108]),
                margin=dict(l=10, r=10, t=20, b=10),
                height=290,
                showlegend=False
            )
            st.plotly_chart(fig_curve, use_container_width=True)


# ==========================================
# TAB 3: RADIOGRAFIA BILANCI & REVERSE DCF
# ==========================================
with tab_fin:
    if single_data is None:
        st.warning("Seleziona un ticker valido nella sidebar.")
    else:
        inc = single_data["financials"]
        cf = single_data["cashflow"]
        bs = single_data["balance_sheet"]
        info = single_data["info"]

        fin_cur = info.get("financialCurrency") or info.get("currency") or ""
        rev_s = get_statement_row(inc, ["Total Revenue", "Operating Revenue"])
        opinc_s = get_statement_row(inc, ["Operating Income", "EBIT"])
        ni_s = get_statement_row(inc, ["Net Income", "Net Income Common Stockholders"])
        ebitda_s = get_statement_row(inc, ["EBITDA", "Normalized EBITDA"])

        fcf_s = get_statement_row(cf, ["Free Cash Flow", "FreeCashFlow"])
        if fcf_s.empty:
            ocf_s = get_statement_row(cf, ["Operating Cash Flow"])
            capex_s = get_statement_row(cf, ["Capital Expenditure"])
            if not ocf_s.empty and not capex_s.empty:
                common_y = ocf_s.index.intersection(capex_s.index)
                fcf_s = ocf_s.loc[common_y] + capex_s.loc[common_y]

        debt_s = get_statement_row(bs, ["Total Debt"])
        cash_s = get_statement_row(bs, ["Cash And Cash Equivalents"])

        st.subheader(f"Radiografia Bilanci Annuali — {ticker_input} ({fin_cur})")

        with st.expander("ℹ️ Come leggere i dati di bilancio (senza gergo contabile)"):
            st.markdown("""
            * **Ricavi vs Free Cash Flow (FCF):** i ricavi sono il fatturato totale. Il **Free Cash Flow** è il denaro reale rimasto in cassa a fine anno dopo aver pagato tutte le spese e gli investimenti.
            * **Margine Operativo (%):** quanto resta su ogni 100 € venduti dopo i costi operativi, prima di tasse e interessi.
            * **FCF / Utile Netto (Qualità degli utili):** verifica se l'utile dichiarato entra davvero in banca. Intorno o sopra **1.0x (100%)** i profitti sono solidi; stabilmente sotto **0.8x** segnala utili in parte contabili.
            * **Debito Netto / EBITDA:** anni di profitto operativo necessari per azzerare il debito al netto della cassa. Sotto **2.0x** la struttura è sana; un numero **negativo** indica più cassa che debiti.
            """)

        if rev_s.empty and fcf_s.empty:
            st.warning("Yahoo Finance non espone i prospetti storici completi per questo titolo.")
        else:
            f1, f2 = st.columns(2, gap="large")
            with f1:
                fig_rev = go.Figure()
                if not rev_s.empty:
                    fig_rev.add_trace(go.Bar(x=rev_s.index, y=rev_s.values / 1e9, name=f"Ricavi (Mld {fin_cur})", marker_color="#58A6FF"))
                if not fcf_s.empty:
                    fig_rev.add_trace(go.Bar(x=fcf_s.index, y=fcf_s.values / 1e9, name=f"Free Cash Flow (Mld {fin_cur})", marker_color="#2EA043"))
                fig_rev.update_layout(
                    title=f"Ricavi vs Free Cash Flow (Miliardi {fin_cur})",
                    barmode="group",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#0D1117",
                    height=330
                )
                st.plotly_chart(fig_rev, use_container_width=True)

            with f2:
                fig_qual = go.Figure()
                if not rev_s.empty and not opinc_s.empty:
                    cy = rev_s.index.intersection(opinc_s.index)
                    op_margin = (opinc_s.loc[cy] / rev_s.loc[cy]) * 100.0
                    fig_qual.add_trace(go.Scatter(x=cy, y=op_margin, mode="lines+markers", name="Margine Operativo (%)", line=dict(color="#D29922", width=2.5)))
                if not fcf_s.empty and not ni_s.empty:
                    cy2 = fcf_s.index.intersection(ni_s.index)
                    valid_ni = ni_s.loc[cy2].replace(0, np.nan)
                    conv = (fcf_s.loc[cy2] / valid_ni) * 100.0
                    fig_qual.add_trace(go.Scatter(x=cy2, y=conv, mode="lines+markers", name="Conversione Cassa FCF/Utile (%)", line=dict(color="#A371F7", width=2.5)))
                fig_qual.update_layout(
                    title="Marginalità & Qualità degli Utili (%)",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#0D1117",
                    height=330
                )
                st.plotly_chart(fig_qual, use_container_width=True)

            k1, k2, k3 = st.columns(3)
            with k1:
                if len(rev_s) >= 2 and rev_s.iloc[0] > 0:
                    rev_cagr = ((rev_s.iloc[-1] / rev_s.iloc[0]) ** (1.0 / (len(rev_s) - 1)) - 1.0) * 100.0
                    st.metric(f"CAGR Ricavi ({len(rev_s)-1}Y)", f"{rev_cagr:+.1f}%", help="Tasso di crescita medio annuo composto dei ricavi negli ultimi esercizi.")
                else:
                    st.metric("CAGR Ricavi", "N/D")
            with k2:
                if not fcf_s.empty and not ni_s.empty:
                    cy = fcf_s.index.intersection(ni_s.index)
                    if len(cy) > 0 and ni_s.loc[cy[-1]] > 0:
                        ratio_cash = fcf_s.loc[cy[-1]] / ni_s.loc[cy[-1]]
                        st.metric("FCF / Utile Netto (Ultimo Anno)", f"{ratio_cash:.2f}x", help="Intorno o sopra 1.0x i profitti entrano in cassa; sotto 0.8x sono in parte contabili.")
                    else:
                        st.metric("FCF / Utile Netto", "N/D")
                else:
                    st.metric("FCF / Utile Netto", "N/D")
            with k3:
                if not debt_s.empty and not ebitda_s.empty and ebitda_s.iloc[-1] > 0:
                    cash_last = float(cash_s.iloc[-1]) if not cash_s.empty else 0.0
                    net_debt = float(debt_s.iloc[-1]) - cash_last
                    nd_ebitda = net_debt / float(ebitda_s.iloc[-1])
                    st.metric("Debito Netto / EBITDA", f"{nd_ebitda:.2f}x", help="Anni di profitto operativo per azzerare il debito. Negativo = cassa netta.")
                else:
                    st.metric("Debito Netto / EBITDA", "N/D")

        st.divider()
        st.subheader("Reverse DCF: Quanta crescita è già scontata nel prezzo?")

        with st.expander("ℹ️ Cos'è il Reverse DCF e quali ipotesi usa?"):
            st.markdown("""
            **L'idea:** il calcolo parte dalla capitalizzazione di mercato attuale (Equity Value) e trova il tasso di crescita annuo del Free Cash Flow necessario nei prossimi 10 anni per giustificare quel prezzo.

            **Le ipotesi del modello:**
            * **Costo dell'Equity / Rendimento richiesto ($k_e$):** il rendimento annuo minimo che pretendi come azionista (10% di default). Essendo confrontato con il Market Cap, si usa il costo dell'equity e non il WACC.
            * **Crescita terminale perpetua:** dal decimo anno in poi l'azienda matura e cresce al ritmo dell'inflazione di lungo periodo (2.5% di default).
            * **Limiti:** proietta l'ultimo FCF annuale (convertito automaticamente nella valuta del Market Cap per gli ADR). Non si applica a banche e assicurazioni.
            """)

        if info.get("sector") == "Financial Services":
            st.info("Reverse DCF disabilitato per il settore **Financial Services** (banche e assicurazioni): per i finanziari il Free Cash Flow non riflette il capitale distribuibile agli azionisti.")
        else:
            r1, r2 = st.columns(2)
            with r1:
                ke_in = st.slider("Costo dell'Equity / Rendimento richiesto (%)", 6.0, 15.0, 10.0, 0.5) / 100.0
            with r2:
                term_g_in = st.slider("Crescita terminale perpetua (%)", 1.0, 4.0, 2.5, 0.5) / 100.0

            mcap = info.get("marketCap")
            raw_fcf = float(fcf_s.iloc[-1]) if not fcf_s.empty else info.get("freeCashflow")
            base_fcf, fx_err = convert_fcf_to_mcap_currency(raw_fcf, info)

            if fx_err:
                st.warning("Reverse DCF non calcolabile: valuta dei bilanci diversa dalla valuta di quotazione e tasso di cambio non disponibile.")
            elif mcap is None or base_fcf is None or base_fcf <= 0:
                st.warning("Reverse DCF non applicabile: Free Cash Flow nullo, negativo o Market Cap non disponibile.")
            else:
                implied_g, g_status = solve_implied_fcf_growth(mcap, base_fcf, ke_in, term_g_in, years=10)
                hist_fcf_cagr = None
                if len(fcf_s) >= 2 and fcf_s.iloc[0] > 0 and fcf_s.iloc[-1] > 0:
                    hist_fcf_cagr = ((fcf_s.iloc[-1] / fcf_s.iloc[0]) ** (1.0 / (len(fcf_s) - 1)) - 1.0) * 100.0

                if g_status == "ok":
                    imp_disp = f"{implied_g*100:.1f}% / anno"
                elif g_status == "above_max":
                    imp_disp = "> +100% / anno"
                elif g_status == "below_min":
                    imp_disp = "< -35% / anno"
                else:
                    imp_disp = "N/D"

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Crescita FCF Implicita (10Y)", imp_disp)
                with m2:
                    st.metric("CAGR FCF Storico", f"{hist_fcf_cagr:.1f}% / anno" if hist_fcf_cagr is not None else "N/D")
                with m3:
                    fcf_yield = (base_fcf / mcap) * 100.0
                    st.metric("FCF Yield Attuale", f"{fcf_yield:.2f}%")

                if g_status == "above_max":
                    st.warning("**Lettura rapida:** il prezzo attuale richiede una crescita superiore al 100% annuo per 10 anni (o l'ultimo FCF è temporaneamente depresso da investimenti eccezionali).")
                elif g_status == "below_min":
                    st.warning("**Lettura rapida:** il prezzo attuale sconta una contrazione del FCF peggiore del -35% annuo per 10 anni (o l'ultimo FCF è anomalo al rialzo).")
                elif g_status == "ok":
                    imp_pct = implied_g * 100.0
                    if hist_fcf_cagr is not None:
                        if imp_pct <= hist_fcf_cagr - 3.0 and imp_pct <= 18.0:
                            st.success(f"**Lettura rapida:** per ottenere il {ke_in*100:.1f}% annuo serve una crescita della cassa del **{imp_pct:.1f}%**, inferiore al passo storico ({hist_fcf_cagr:.1f}%). Aspettative ragionevoli.")
                        elif imp_pct <= hist_fcf_cagr + 4.0 and imp_pct <= 22.0:
                            st.info(f"**Lettura rapida:** il prezzo sconta una crescita del **{imp_pct:.1f}%** annuo, in linea con la storia recente ({hist_fcf_cagr:.1f}%). Valutazione equilibrata.")
                        else:
                            st.warning(f"**Lettura rapida:** il mercato prezza una crescita del **{imp_pct:.1f}%** annuo per 10 anni (storico: {hist_fcf_cagr:.1f}%). Aspettative esigenti.")
                    else:
                        if imp_pct <= 10.0:
                            st.success(f"**Lettura rapida:** il prezzo sconta una crescita moderata (**{imp_pct:.1f}%** annuo) per generare il {ke_in*100:.1f}%.")
                        elif imp_pct <= 20.0:
                            st.info(f"**Lettura rapida:** il prezzo sconta una crescita sostenuta (**{imp_pct:.1f}%** annuo) nei prossimi 10 anni.")
                        else:
                            st.warning(f"**Lettura rapida:** il prezzo sconta una crescita molto aggressiva (**{imp_pct:.1f}%** annuo per 10 anni).")

                sens_rows = []
                for k_test in [0.08, 0.09, 0.10, 0.11, 0.12]:
                    g_req, st_req = solve_implied_fcf_growth(mcap, base_fcf, k_test, term_g_in, years=10)
                    if st_req == "ok" and g_req is not None:
                        g_txt = f"{g_req*100:.1f}%"
                    elif st_req == "above_max":
                        g_txt = "> +100%"
                    elif st_req == "below_min":
                        g_txt = "< -35%"
                    else:
                        g_txt = "N/D"
                    sens_rows.append({
                        "Costo Equity Richiesto": f"{k_test*100:.1f}%",
                        "Crescita Terminale": f"{term_g_in*100:.1f}%",
                        "CAGR FCF 10Y Richiesto": g_txt
                    })
                st.dataframe(pd.DataFrame(sens_rows), hide_index=True, use_container_width=True)


# ==========================================
# TAB 4: SIMULATORE IMPATTO PORTAFOGLIO
# ==========================================
with tab_port:
    st.subheader(f"Simulatore Prima / Dopo: Aggiungere {ticker_input} al Portafoglio")
    valid_existing = [p for p in port_list if p in port_prices.columns and p != ticker_input]

    if not valid_existing or ticker_input not in port_prices.columns:
        st.info("Inserisci almeno un titolo valido (diverso dal candidato) nel campo **Il tuo portafoglio attuale** nella sidebar a sinistra.")
    else:
        new_weight_pct = st.slider(
            f"Peso allocato al nuovo titolo ({ticker_input}) nel portafoglio (%)",
            min_value=2, max_value=30, value=10, step=1
        )
        w_new = new_weight_pct / 100.0

        rets_all = port_prices[valid_existing + [ticker_input]].pct_change().dropna()
        if len(rets_all) < 60:
            st.error("Storico comune insufficiente tra il candidato e i titoli del portafoglio.")
        else:
            w_before = np.array([1.0 / len(valid_existing)] * len(valid_existing))
            stats_before = portfolio_stats(rets_all[valid_existing], w_before)

            w_after = np.array([(1.0 - w_new) / len(valid_existing)] * len(valid_existing) + [w_new])
            stats_after = portfolio_stats(rets_all[valid_existing + [ticker_input]], w_after)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Volatilità Annua",
                f"{stats_after['ann_vol']:.2f}%",
                delta=f"{stats_after['ann_vol'] - stats_before['ann_vol']:+.2f}%",
                delta_color="inverse"
            )
            k2.metric(
                "Sortino Portafoglio (CAGR)",
                f"{stats_after['sortino']:.2f}",
                delta=f"{stats_after['sortino'] - stats_before['sortino']:+.2f}"
            )
            k3.metric(
                "Max Drawdown (3Y)",
                f"{stats_after['max_dd']:.1f}%",
                delta=f"{stats_after['max_dd'] - stats_before['max_dd']:+.1f}%"
            )
            rc_cand = float(stats_after["rc_pct"][ticker_input])
            k4.metric(
                f"Rischio Assorbito da {ticker_input}",
                f"{rc_cand:.1f}%",
                delta=f"{rc_cand - new_weight_pct:+.1f}% vs peso capitale",
                delta_color="inverse",
                help="Se supera il peso in capitale, il titolo concentra il rischio del portafoglio; se è inferiore, diversifica."
            )

            p1, p2 = st.columns([1.4, 1], gap="large")
            with p1:
                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Scatter(x=stats_before["equity"].index, y=stats_before["equity"].values, name="Portafoglio Attuale (Prima)", line=dict(color="#8B949E", dash="dash", width=2)))
                fig_cmp.add_trace(go.Scatter(x=stats_after["equity"].index, y=stats_after["equity"].values, name=f"Con {ticker_input} al {new_weight_pct}% (Dopo)", line=dict(color="#2EA043", width=2.5)))
                fig_cmp.update_layout(
                    title="Crescita di 100$ — Prima vs Dopo (3 Anni)",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#0D1117",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                    height=350
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

            with p2:
                cap_weights = pd.Series(w_after * 100.0, index=valid_existing + [ticker_input])
                rc_df = pd.DataFrame({
                    "Titolo": cap_weights.index,
                    "Peso Capitale (%)": cap_weights.values,
                    "Contributo al Rischio (%)": stats_after["rc_pct"].values
                })
                fig_rc = go.Figure()
                fig_rc.add_trace(go.Bar(x=rc_df["Titolo"], y=rc_df["Peso Capitale (%)"], name="Capitale (%)", marker_color="#58A6FF"))
                fig_rc.add_trace(go.Bar(x=rc_df["Titolo"], y=rc_df["Contributo al Rischio (%)"], name="Rischio (%)", marker_color="#F85149"))
                fig_rc.update_layout(
                    title="Capitale vs Contributo al Rischio",
                    barmode="group",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#0D1117",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                    height=350
                )
                st.plotly_chart(fig_rc, use_container_width=True)


# ==========================================
# TAB 5: SCREENER SETTORIALE (11 SETTORI GICS)
# ==========================================
with tab_peer:
    st.subheader(f"Screener Settoriale & POC Scanner (Finestra POC: {poc_lbl_ui})")
    st.caption("Confronta il titolo con i 10 leader del settore su bilanci, rischio puro e distanza dal POC.")

    sector_options = list(SECTOR_PEERS.keys()) + ["Personalizzato"]
    detected_sector = res["sector"] if (res is not None and res["sector"] in SECTOR_PEERS) else "Technology"
    default_idx = sector_options.index(detected_sector)

    sel_c1, sel_c2 = st.columns([1.6, 1.4])
    with sel_c1:
        selected_sector = st.selectbox(
            "Settore di riferimento (auto-rilevato dal titolo)",
            options=sector_options,
            index=default_idx
        )
    with sel_c2:
        st.write("")
        st.write("")
        include_target = st.checkbox(
            f"Includi automaticamente {ticker_input} nel confronto",
            value=True
        )

    if selected_sector == "Personalizzato":
        default_peers_str = "NVDA, MSFT, AAPL, GOOGL, META, AMZN, AVGO, ASML.AS, TSM, AMD"
    else:
        default_peers_str = ", ".join(SECTOR_PEERS[selected_sector])

    peer_str = st.text_input(
        f"10 Peer del settore {selected_sector} (modificabili)",
        value=default_peers_str,
        key=f"peer_input_{selected_sector}"
    )

    run_peer = st.button(f"🔍 Confronta {ticker_input} vs {selected_sector}", type="primary")

    if run_peer:
        peer_list = [t.strip().upper() for t in peer_str.split(",") if t.strip()]
        if include_target and ticker_input and ticker_input not in peer_list:
            peer_list = [ticker_input] + peer_list
        peer_list = list(dict.fromkeys(peer_list))

        if len(peer_list) < 3:
            st.warning("Servono almeno 3 ticker per calcolare un ranking relativo sensato.")
        else:
            rows = []
            prog = st.progress(0.0, text=f"Analisi settore {selected_sector} e POC {poc_lbl_ui} in corso...")
            for i, tk in enumerate(peer_list):
                d = fetch_single_ticker_data(tk)
                time.sleep(0.35)
                if d is not None:
                    sc = compute_scorecard(
                        tk, [], d, pd.DataFrame(),
                        poc_years=poc_years, use_dollar_vol=use_dollar_vol
                    )
                    if sc is not None:
                        rows.append({
                            "Ticker": tk,
                            "Nome": sc["name"],
                            "P/E": sc["raw"]["pe"],
                            "PE_Status": sc["raw"]["pe_status"],
                            "CROCI (%)": sc["raw"]["croci"],
                            "Crescita Ricavi (%)": sc["raw"]["rev_growth"],
                            "DownVol (%)": sc["raw"]["down_vol"],
                            "Dist. POC (%)": sc["raw"]["dist_poc"],
                            "Score POC": sc["raw"]["poc_score"],
                            "Drawdown (%)": sc["raw"]["curr_dd"],
                        })
                prog.progress((i + 1) / len(peer_list), text=f"Completato {tk} ({i+1}/{len(peer_list)})")
            prog.empty()

            if len(rows) < 2:
                st.error("Impossibile scaricare dati sufficienti. Premi 'Svuota Cache & Riprova' tra qualche secondo.")
            else:
                df_peer = pd.DataFrame(rows)

                # Penalizza a 15/100 solo le aziende con utili davvero negativi; neutro (50) se dato mancante
                r_pe_raw = df_peer["P/E"].rank(ascending=False, pct=True) * 100.0
                r_pe = np.where(
                    df_peer["P/E"].notna(),
                    r_pe_raw,
                    np.where(df_peer["PE_Status"] == "negative", 15.0, 50.0)
                )
                r_croci = df_peer["CROCI (%)"].rank(ascending=True, pct=True).fillna(0.50) * 100.0
                r_grow = df_peer["Crescita Ricavi (%)"].rank(ascending=True, pct=True).fillna(0.50) * 100.0
                r_risk = df_peer["DownVol (%)"].rank(ascending=False, pct=True).fillna(0.50) * 100.0
                r_poc = df_peer["Score POC"].fillna(50.0)

                w5 = {k: STANDARD_WEIGHTS[k] / 0.85 for k in ["Valutazione", "Qualità Cassa", "Crescita & Sorprese", "Rischio (Downside)", "Struttura POC"]}
                df_peer["Score Settoriale"] = (
                    w5["Valutazione"] * r_pe +
                    w5["Qualità Cassa"] * r_croci +
                    w5["Crescita & Sorprese"] * r_grow +
                    w5["Rischio (Downside)"] * r_risk +
                    w5["Struttura POC"] * r_poc
                ).round(1)

                df_peer["Verdetto"] = np.where(
                    df_peer["Score Settoriale"] >= 68, "🟢 Top Settore",
                    np.where(df_peer["Score Settoriale"] >= 45, "🟡 In Media", "🔴 Sotto Media")
                )
                df_peer = df_peer.sort_values("Score Settoriale", ascending=False).reset_index(drop=True)
                df_peer.insert(0, "Rank", range(1, len(df_peer) + 1))

                st.session_state["peer_result"] = {
                    "df": df_peer,
                    "sector": selected_sector,
                    "target": ticker_input,
                    "poc_lbl": poc_lbl_ui
                }

    if "peer_result" in st.session_state:
        pr = st.session_state["peer_result"]
        df_show = pr["df"]
        sec_name = pr["sector"]
        tgt = pr["target"]
        plbl = pr.get("poc_lbl", poc_lbl_ui)

        if tgt in df_show["Ticker"].values:
            tgt_row = df_show[df_show["Ticker"] == tgt].iloc[0]
            peers_only = df_show[df_show["Ticker"] != tgt]
            med = peers_only.median(numeric_only=True) if not peers_only.empty else df_show.median(numeric_only=True)

            st.markdown(f"### {tgt} vs Mediana {sec_name} (Rank #{int(tgt_row['Rank'])} su {len(df_show)})")
            m1, m2, m3, m4, m5 = st.columns(5)

            if pd.notna(tgt_row["P/E"]) and pd.notna(med["P/E"]):
                m1.metric("P/E vs Mediana", f"{tgt_row['P/E']:.1f}x", delta=f"{tgt_row['P/E'] - med['P/E']:+.1f}x vs {med['P/E']:.1f}x", delta_color="inverse")
            else:
                m1.metric("P/E vs Mediana", "N/D")

            if pd.notna(tgt_row["CROCI (%)"]) and pd.notna(med["CROCI (%)"]):
                m2.metric("CROCI vs Mediana", f"{tgt_row['CROCI (%)']:.1f}%", delta=f"{tgt_row['CROCI (%)'] - med['CROCI (%)']:+.1f}% vs {med['CROCI (%)']:.1f}%")
            else:
                m2.metric("CROCI vs Mediana", "N/D")

            if pd.notna(tgt_row["Crescita Ricavi (%)"]) and pd.notna(med["Crescita Ricavi (%)"]):
                m3.metric("Ricavi vs Mediana", f"{tgt_row['Crescita Ricavi (%)']:+.1f}%", delta=f"{tgt_row['Crescita Ricavi (%)'] - med['Crescita Ricavi (%)']:+.1f}%")
            else:
                m3.metric("Ricavi vs Mediana", "N/D")

            if pd.notna(tgt_row["DownVol (%)"]) and pd.notna(med["DownVol (%)"]):
                m4.metric("DownVol vs Mediana", f"{tgt_row['DownVol (%)']:.1f}%", delta=f"{tgt_row['DownVol (%)'] - med['DownVol (%)']:+.1f}%", delta_color="inverse")
            else:
                m4.metric("DownVol vs Mediana", "N/D")

            if pd.notna(tgt_row["Dist. POC (%)"]):
                m5.metric(f"Dist. POC {plbl}", f"{tgt_row['Dist. POC (%)']:+.1f}%", delta=f"Score POC: {tgt_row['Score POC']:.0f}/100")
            else:
                m5.metric(f"Dist. POC {plbl}", "N/D")

            st.write("")

        st.dataframe(
            df_show[["Rank", "Ticker", "Nome", "Score Settoriale", "Verdetto", "Dist. POC (%)", "Score POC", "P/E", "CROCI (%)", "Crescita Ricavi (%)", "DownVol (%)", "Drawdown (%)"]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "Rank": st.column_config.NumberColumn("#", format="%d"),
                "Score Settoriale": st.column_config.ProgressColumn("Score Settoriale", min_value=0, max_value=100, format="%.1f"),
                "Dist. POC (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "Score POC": st.column_config.NumberColumn(format="%.0f/100"),
                "P/E": st.column_config.NumberColumn(format="%.1fx"),
                "CROCI (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Crescita Ricavi (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "DownVol (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Drawdown (%)": st.column_config.NumberColumn(format="%.1f%%"),
            }
        )

        st.subheader(f"Mappa Comparativa — {sec_name}")
        axis_opts = ["Dist. POC (%)", "CROCI (%)", "P/E", "Crescita Ricavi (%)", "DownVol (%)", "Drawdown (%)", "Score Settoriale"]
        valid_axes = [col for col in axis_opts if df_show[col].notna().sum() >= 2]
        default_x = axis_opts.index(valid_axes[0]) if valid_axes else 0
        default_y = axis_opts.index(valid_axes[1]) if len(valid_axes) > 1 else 1

        s1, s2 = st.columns(2)
        with s1:
            x_col = st.selectbox("Asse X", axis_opts, index=default_x)
        with s2:
            y_col = st.selectbox("Asse Y", axis_opts, index=default_y)

        plot_df = df_show.dropna(subset=[x_col, y_col])
        if plot_df.empty:
            st.warning(f"Dati mancanti per la coppia **{x_col}** / **{y_col}**. Seleziona un'altra metrica dai menu qui sopra.")
        else:
            fig_sc = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color="Score Settoriale",
                text="Ticker",
                color_continuous_scale="RdYlGn",
                range_color=[20, 85],
                hover_data=["Nome", "Score Settoriale", "Dist. POC (%)", "Verdetto"]
            )
            fig_sc.update_traces(textposition="top center", marker=dict(size=13, line=dict(width=1, color="#0D1117")))

            tgt_plot = plot_df[plot_df["Ticker"] == tgt]
            if not tgt_plot.empty:
                fig_sc.add_trace(go.Scatter(
                    x=tgt_plot[x_col],
                    y=tgt_plot[y_col],
                    mode="markers",
                    name=f"Target ({tgt})",
                    marker=dict(size=20, symbol="star", color="#FFFFFF", line=dict(width=2, color="#2EA043")),
                    hoverinfo="skip"
                ))

            fig_sc.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#0D1117",
                height=430
            )
            st.plotly_chart(fig_sc, use_container_width=True)


# ==========================================
# TAB 6: RADAR MERCATO (USA + ITALIA + EUROPA)
# ==========================================
with tab_radar:
    st.subheader("🏆 Radar Mercato — USA, Italia & Europa")
    df_radar = load_radar_csv(RADAR_CSV_PATH)

    if df_radar is None or df_radar.empty:
        st.info(
            "Il file **`radar_market.csv`** non è ancora presente nel repository. "
            "Per generarlo: vai su GitHub → scheda **Actions** → **Aggiorna Radar Mercato** → **Run workflow**."
        )
    else:
        last_upd = str(df_radar["Aggiornato"].iloc[0]) if "Aggiornato" in df_radar.columns else "N/D"
        area_summary = ""
        if "Area" in df_radar.columns:
            counts = df_radar["Area"].value_counts().to_dict()
            area_summary = " (" + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ")"

        st.caption(
            f"Database pre-calcolato a 2 stadi · **{len(df_radar)} titoli**{area_summary} · "
            f"Ultimo aggiornamento: **{last_upd}**"
        )

        # Filtro rapido Area Geografica + Modalità
        top_c1, top_c2 = st.columns([1.3, 1.7])
        with top_c1:
            if "Area" in df_radar.columns:
                avail_areas = [a for a in ["Italia", "Europa", "USA"] if a in df_radar["Area"].unique()]
                for extra in sorted(df_radar["Area"].dropna().unique()):
                    if extra not in avail_areas:
                        avail_areas.append(extra)
                chosen_areas = st.multiselect("Mercati (vuoto = tutti)", options=avail_areas, default=[])
            else:
                chosen_areas = []
        with top_c2:
            preset = st.radio(
                "Modalità di filtraggio",
                options=["🌟 Classifica Generale (Scorecard)", "🎯 Caccia Setup POC (Drawdown >= 20% + Cluster)"],
                horizontal=True
            )
        is_poc_hunt = preset.startswith("🎯")

        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            min_score = st.slider("Score Generale minimo", 0, 90, 60 if not is_poc_hunt else 50, 5)
        with fc2:
            min_dd_val = st.slider(
                "Drawdown 3Y minimo (%)",
                min_value=-70, max_value=0,
                value=-20 if is_poc_hunt else 0,
                step=5,
                help="0% = nessun filtro sul drawdown. -20% = solo titoli scesi di almeno il 20%."
            )
        with fc3:
            max_overhead = st.slider(
                "Overhead Volume massimo (%)",
                min_value=10, max_value=100,
                value=100,
                step=5,
                help="100% = filtro disattivato. Valori bassi (<35%) isolano titoli con aria libera sopra."
            )
        with fc4:
            poc_range = st.slider(
                "Fascia Distanza POC (%)",
                min_value=-50, max_value=60,
                value=(-10, 12) if is_poc_hunt else (-50, 60),
                step=2
            )

        fc5, fc6, fc7, fc8 = st.columns([1.8, 1, 1, 1])
        with fc5:
            avail_sectors = sorted(df_radar["Settore"].dropna().unique().tolist())
            chosen_sectors = st.multiselect("Filtra per Settore (vuoto = tutti)", options=avail_sectors, default=[])
        with fc6:
            only_pos_croci = st.checkbox("Solo CROCI > 0%", value=False)
        with fc7:
            hide_earn_risk = st.checkbox("Escludi trimestrali < 14gg", value=False)
        with fc8:
            only_high_cov = st.checkbox("Solo copertura >= 4/5", value=True)

        dff = df_radar.copy()
        if chosen_areas and "Area" in dff.columns:
            dff = dff[dff["Area"].isin(chosen_areas)]
        if only_high_cov and "Copertura" in dff.columns:
            dff = dff[dff["Copertura"] >= 4]
        dff = dff[dff["Score Generale"] >= min_score]
        if min_dd_val < 0:
            dff = dff[dff["Drawdown 3Y (%)"] <= min_dd_val]
        if max_overhead < 100:
            dff = dff[dff["Overhead Vol (%)"] <= max_overhead]
        dff = dff[(dff["Dist. POC (%)"] >= poc_range[0]) & (dff["Dist. POC (%)"] <= poc_range[1])]

        if chosen_sectors:
            dff = dff[dff["Settore"].isin(chosen_sectors)]
        if only_pos_croci:
            dff = dff[dff["CROCI (%)"].fillna(-1) > 0]
        if hide_earn_risk and "Giorni Trimestrale" in dff.columns:
            dff = dff[~((dff["Giorni Trimestrale"].notna()) & (dff["Giorni Trimestrale"] >= 0) & (dff["Giorni Trimestrale"] <= 14))]

        dff = dff.sort_values("Score Generale", ascending=False).reset_index(drop=True)
        dff.insert(0, "Rank", range(1, len(dff) + 1))

        st.markdown(f"**{len(dff)} titoli trovati.** Copia un ticker (es. `RACE.MI`, `ASML.AS`, `NVDA`) nella sidebar a sinistra per aprire la radiografia completa.")

        cols_show = [
            "Rank", "Ticker", "Nome", "Area", "Settore", "Score Generale", "Setup POC",
            "Dist. POC (%)", "Overhead Vol (%)", "Drawdown 3Y (%)",
            "P/E", "CROCI (%)", "Crescita Ricavi (%)", "DownVol (%)", "Market Cap (Mld)", "Valuta"
        ]
        cols_present = [c for c in cols_show if c in dff.columns]

        st.dataframe(
            dff[cols_present],
            hide_index=True,
            use_container_width=True,
            height=460,
            column_config={
                "Rank": st.column_config.NumberColumn("#", format="%d"),
                "Score Generale": st.column_config.ProgressColumn("Score Generale", min_value=0, max_value=100, format="%.1f"),
                "Setup POC": st.column_config.CheckboxColumn("Setup POC"),
                "Dist. POC (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "Overhead Vol (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Drawdown 3Y (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "P/E": st.column_config.NumberColumn(format="%.1fx"),
                "CROCI (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Crescita Ricavi (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "DownVol (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Market Cap (Mld)": st.column_config.NumberColumn(format="%.1fB"),
            }
        )

        if len(dff) >= 2:
            st.subheader("Mappa Radar: Posizione POC vs Score Generale")
            fig_rad = px.scatter(
                dff.head(80),
                x="Dist. POC (%)",
                y="Score Generale",
                color="Overhead Vol (%)",
                text="Ticker",
                color_continuous_scale="RdYlGn_r",
                range_color=[10, 80],
                hover_data=[c for c in ["Nome", "Area", "Settore", "Drawdown 3Y (%)", "CROCI (%)", "P/E"] if c in dff.columns]
            )
            fig_rad.add_vrect(x0=-10, x1=10, fillcolor="rgba(46, 160, 67, 0.10)", line_width=0)
            fig_rad.update_traces(textposition="top center", marker=dict(size=11, line=dict(width=1, color="#0D1117")))
            fig_rad.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#0D1117",
                height=420
            )
            st.plotly_chart(fig_rad, use_container_width=True)
