import io
import time
import datetime as dt
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# --- CONFIGURAZIONE ---
STANDARD_WEIGHTS_5 = {
    "Valutazione": 0.15 / 0.85,
    "Qualità Cassa": 0.20 / 0.85,
    "Crescita & Stime": 0.15 / 0.85,
    "Rischio (Downside)": 0.15 / 0.85,
    "Struttura POC": 0.20 / 0.85,
}

SECTOR_LEADERS = [
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "QCOM",
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE", "ISRG",
    "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "BLK", "SPGI", "AXP",
    "GOOGL", "META", "NFLX", "DIS", "TMUS", "VZ", "T", "CMCSA", "EA", "TTWO",
    "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "BKNG", "SBUX", "TJX", "MAR",
    "WMT", "PG", "COST", "KO", "PEP", "PM", "MDLZ", "CL", "TGT", "KR",
    "GE", "CAT", "RTX", "UNP", "HON", "ETN", "LMT", "DE", "UPS", "BA",
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "WMB",
    "NEE", "SO", "DUK", "CEG", "SRE", "AEP", "D", "EXC", "XEL", "PEG",
    "PLD", "AMT", "EQIX", "WELL", "SPG", "DLR", "O", "PSA", "CCI", "VICI",
    "LIN", "SHW", "FCX", "ECL", "APD", "NEM", "DOW", "NUE", "DD", "PPG",
]

POC_BINS = 50
MIN_WEEKS_HISTORY = 150      # ~3 anni di storico minimo
MIN_PRICE_USD = 2.0          # Esclude penny stock
MIN_WEEKLY_DVOL = 5_000_000  # Almeno 5M$ scambiati a settimana (~1M$/giorno)


# ==========================================
# FUNZIONI DI SUPPORTO
# ==========================================
def linear_score(value, low, high, invert=False):
    if value is None or pd.isna(value) or np.isinf(value):
        return 50.0
    score = 100.0 * ((high - value) / (high - low) if invert else (value - low) / (high - low))
    return float(np.clip(score, 0.0, 100.0))


def score_poc_distance(dist_pct):
    if dist_pct is None or pd.isna(dist_pct) or np.isinf(dist_pct):
        return 50.0
    x_pts = [-40.0, -30.0, -20.0, -12.0, -10.0, -5.0,  0.0,   5.0, 10.0, 15.0, 25.0, 40.0]
    y_pts = [ 20.0,  18.0,  25.0,  62.0,  75.0, 90.0, 98.0, 100.0, 88.0, 72.0, 52.0, 40.0]
    return float(np.interp(dist_pct, x_pts, y_pts))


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


def compute_poc_metrics(df_wk, current_price):
    """Calcola POC 5Y (Dollar Volume), distanza %, score POC e Overhead Volume %."""
    df = df_wk[["High", "Low", "Close", "Volume"]].dropna()
    df = df[df["Volume"] > 0]
    if len(df) < 20:
        return None

    p_min = float(df["Low"].min())
    p_max = float(df["High"].max())
    if p_max <= p_min:
        return None

    edges = np.linspace(p_min, p_max, POC_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vol_bins = np.zeros(POC_BINS, dtype=float)

    for hi, lo, cl, v in zip(df["High"].values, df["Low"].values, df["Close"].values, df["Volume"].values):
        typ_p = (hi + lo + cl) / 3.0
        w_v = v * typ_p
        mask = (edges[1:] >= lo) & (edges[:-1] <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            vol_bins[mask] += w_v / cnt
        else:
            idx = int(np.clip(np.searchsorted(edges, cl) - 1, 0, POC_BINS - 1))
            vol_bins[idx] += w_v

    total_vol = float(vol_bins.sum())
    if total_vol <= 0:
        return None

    poc_idx = int(np.argmax(vol_bins))
    poc_price = float(centers[poc_idx])
    dist_poc = float((current_price - poc_price) / poc_price * 100.0)
    poc_score = score_poc_distance(dist_poc)
    overhead_pct = float(vol_bins[centers > current_price].sum() / total_vol * 100.0)
    dd_5y = float((current_price / p_max - 1.0) * 100.0)

    return {
        "poc_price": poc_price,
        "dist_poc": dist_poc,
        "poc_score": poc_score,
        "overhead_pct": overhead_pct,
        "dd_5y": dd_5y,
    }


def fetch_us_universe():
    """Scarica l'elenco ufficiale dei titoli azionari USA da NASDAQ Trader (esclusi ETF e warrant)."""
    tickers = set(SECTOR_LEADERS)
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. NASDAQ listed
    try:
        r = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", headers=headers, timeout=20)
        df_n = pd.read_csv(io.StringIO(r.text), sep="|")
        df_n = df_n[(df_n["Test Issue"] == "N") & (df_n["ETF"] == "N")]
        for sym in df_n["Symbol"].dropna().astype(str):
            s = sym.strip().upper()
            if s.isalpha() and 1 <= len(s) <= 4:
                tickers.add(s)
    except Exception as e:
        print(f"Avviso nasdaqlisted: {e}")

    # 2. NYSE / AMEX listed
    try:
        r = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", headers=headers, timeout=20)
        df_o = pd.read_csv(io.StringIO(r.text), sep="|")
        df_o = df_o[(df_o["Test Issue"] == "N") & (df_o["ETF"] == "N")]
        col_sym = "ACT Symbol" if "ACT Symbol" in df_o.columns else df_o.columns[0]
        for sym in df_o[col_sym].dropna().astype(str):
            s = sym.strip().upper()
            if s.isalpha() and 1 <= len(s) <= 4:
                tickers.add(s)
    except Exception as e:
        print(f"Avviso otherlisted: {e}")

    print(f"Universo iniziale raccolto: {len(tickers)} ticker.")
    return sorted(tickers)


def extract_next_earnings_days(cal, ed):
    today = dt.date.today()
    cands = []

    def add_c(val):
        try:
            d = val.date() if hasattr(val, "date") else pd.to_datetime(val).date()
            if d >= today:
                cands.append(d)
        except Exception:
            pass

    if isinstance(cal, dict):
        ev = cal.get("Earnings Date")
        if isinstance(ev, (list, tuple, pd.Series, np.ndarray)):
            for x in ev:
                add_c(x)
        elif ev is not None:
            add_c(ev)
    elif isinstance(cal, pd.DataFrame) and not cal.empty:
        if "Earnings Date" in cal.index:
            for x in cal.loc["Earnings Date"].values.flatten():
                add_c(x)

    if isinstance(ed, pd.DataFrame) and not ed.empty:
        for idx_v in ed.index:
            add_c(idx_v)

    if not cands:
        return None
    return (min(cands) - today).days


# ==========================================
# STADIO 1: SCANSIONE MASSIVA PREZZI & VOLUMI
# ==========================================
def run_stage_1(universe):
    print("Avvio Stadio 1: scansione massiva prezzi settimanali 5Y...")
    stage1_rows = []
    batch_size = 100

    for i in range(0, len(universe), batch_size):
        batch = universe[i : i + batch_size]
        try:
            raw = yf.download(
                batch,
                period="5y",
                interval="1wk",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"Errore batch {i}: {e}")
            continue

        if raw is None or raw.empty:
            continue

        for tk in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if tk not in raw.columns.get_level_values(0):
                        continue
                    df_tk = raw[tk].dropna(subset=["Close", "Volume"])
                else:
                    if len(batch) != 1:
                        continue
                    df_tk = raw.dropna(subset=["Close", "Volume"])

                if len(df_tk) < MIN_WEEKS_HISTORY:
                    continue

                last_p = float(df_tk["Close"].iloc[-1])
                if last_p < MIN_PRICE_USD:
                    continue

                avg_wk_dvol = float((df_tk["Close"] * df_tk["Volume"]).tail(26).mean())
                if tk not in SECTOR_LEADERS and avg_wk_dvol < MIN_WEEKLY_DVOL:
                    continue

                poc_m = compute_poc_metrics(df_tk, last_p)
                if poc_m is None:
                    continue

                wk_rets = df_tk["Close"].tail(156).pct_change().dropna()
                down_diff = np.minimum(0.0, wk_rets)
                down_vol_wk = float(np.sqrt(np.mean(down_diff ** 2)) * np.sqrt(52) * 100.0)
                risk_proxy = linear_score(down_vol_wk, low=10.0, high=38.0, invert=True)

                stage1_rows.append({
                    "Ticker": tk,
                    "Price": last_p,
                    "AvgWkDVol": avg_wk_dvol,
                    "POC_Price": poc_m["poc_price"],
                    "Dist_POC": poc_m["dist_poc"],
                    "Score_POC": poc_m["poc_score"],
                    "Overhead_Vol": poc_m["overhead_pct"],
                    "DD_5Y": poc_m["dd_5y"],
                    "DownVol_Proxy": down_vol_wk,
                    "Stage1_Score": 0.60 * poc_m["poc_score"] + 0.40 * risk_proxy,
                })
            except Exception:
                continue

        time.sleep(0.5)

    df_s1 = pd.DataFrame(stage1_rows)
    print(f"Stadio 1 completato: {len(df_s1)} titoli liquidi analizzati.")
    return df_s1


def select_stage2_candidates(df_s1):
    """Selezione ibrida: 110 leader settoriali + 100 più liquide + 120 migliori small/mid cap per POC/Rischio."""
    if df_s1.empty:
        return df_s1

    leaders_set = set(SECTOR_LEADERS)
    pool_a = df_s1[df_s1["Ticker"].isin(leaders_set)]
    rest = df_s1[~df_s1["Ticker"].isin(leaders_set)]

    pool_b = rest.nlargest(100, "AvgWkDVol")
    rest2 = rest[~rest["Ticker"].isin(set(pool_b["Ticker"]))]

    pool_c = rest2.nlargest(120, "Stage1_Score")

    selected = pd.concat([pool_a, pool_b, pool_c], ignore_index=True).drop_duplicates(subset=["Ticker"])
    print(f"Candidati promossi allo Stadio 2: {len(selected)} (Leader: {len(pool_a)}, Liquide: {len(pool_b)}, POC/Rischio: {len(pool_c)})")
    return selected


# ==========================================
# STADIO 2: ANALISI BILANCI & SCORECARD COMPLETA
# ==========================================
def analyze_single_stage2(row_s1):
    tk = row_s1["Ticker"]
    t = yf.Ticker(tk)

    # Prezzi giornalieri 3Y per DownVol esatta e Drawdown 3Y
    hist_d = t.history(period="3y", interval="1d", auto_adjust=True)
    if hist_d is None or hist_d.empty or len(hist_d) < 60:
        return None

    s_price = hist_d["Close"].dropna()
    rets = s_price.pct_change().dropna()
    current_price = float(s_price.iloc[-1])

    down_diff = np.minimum(0.0, rets)
    down_vol_pct = float(np.sqrt(np.mean(down_diff ** 2)) * np.sqrt(252) * 100.0)
    cum = (1.0 + rets).cumprod()
    curr_dd_3y = float((cum.iloc[-1] / cum.max() - 1.0) * 100.0)
    risk_score = linear_score(down_vol_pct, low=10.0, high=38.0, invert=True)

    # Fondamentali e bilanci
    try:
        info = t.info or {}
    except Exception:
        info = {}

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

    name = info.get("shortName") or tk
    sector = info.get("sector") or "N/D"
    mcap = info.get("marketCap")

    # 1. Valutazione (P/E con fallback da bilancio)
    f_pe = info.get("forwardPE")
    t_pe = info.get("trailingPE")
    pe_used = None
    if f_pe and f_pe > 0 and t_pe and t_pe > 0:
        ratio = f_pe / t_pe
        pe_used = t_pe if (ratio < 0.40 or ratio > 2.50) else f_pe
    elif f_pe and f_pe > 0:
        pe_used = f_pe
    elif t_pe and t_pe > 0:
        pe_used = t_pe
    else:
        eps_s = get_statement_row(inc, ["Diluted EPS", "Basic EPS"])
        if not eps_s.empty and eps_s.iloc[-1] > 0:
            pe_used = float(current_price / eps_s.iloc[-1])

    val_score = linear_score(pe_used, low=10.0, high=45.0, invert=True) if pe_used is not None else 25.0

    # 2. Qualità Cassa (CROCI / ROE finanziari)
    croci_val = None
    if sector == "Financial Services" and info.get("returnOnEquity") is not None:
        croci_val = float(info["returnOnEquity"] * 100.0)
    else:
        fcf_s = get_statement_row(cf, ["Free Cash Flow", "FreeCashFlow"])
        if not fcf_s.empty:
            fcf = float(fcf_s.iloc[-1])
        else:
            ocf_s = get_statement_row(cf, ["Operating Cash Flow"])
            capex_s = get_statement_row(cf, ["Capital Expenditure"])
            fcf = float(ocf_s.iloc[-1] + capex_s.iloc[-1]) if (not ocf_s.empty and not capex_s.empty) else info.get("freeCashflow")

        ic_s = get_statement_row(bs, ["Invested Capital"])
        if not ic_s.empty:
            ic = float(ic_s.iloc[-1])
        else:
            debt_s = get_statement_row(bs, ["Total Debt"])
            eq_s = get_statement_row(bs, ["Stockholders Equity", "Common Stock Equity"])
            cash_s = get_statement_row(bs, ["Cash And Cash Equivalents"])
            debt = float(debt_s.iloc[-1]) if not debt_s.empty else 0.0
            eq = float(eq_s.iloc[-1]) if not eq_s.empty else 0.0
            cash = float(cash_s.iloc[-1]) if not cash_s.empty else 0.0
            ic = (debt + eq - cash) if (debt + eq - cash) > 0 else None

        if fcf is not None and ic is not None and ic > 0:
            croci_val = (fcf / ic) * 100.0
        elif info.get("returnOnEquity") is not None:
            croci_val = float(info["returnOnEquity"] * 100.0)

    cash_score = linear_score(croci_val, low=0.0, high=25.0, invert=False) if croci_val is not None else 50.0

    # 3. Crescita & Stime
    rev_g = info.get("revenueGrowth")
    rev_pct = float(rev_g * 100.0) if rev_g is not None else None
    if rev_pct is None:
        rev_s = get_statement_row(inc, ["Total Revenue", "Operating Revenue"])
        if len(rev_s) >= 2 and rev_s.iloc[-2] > 0:
            rev_pct = float((rev_s.iloc[-1] / rev_s.iloc[-2] - 1.0) * 100.0)

    avg_surp = None
    if ed is not None and not ed.empty and "Surprise(%)" in ed.columns:
        vs = ed["Surprise(%)"].dropna().head(4)
        if not vs.empty:
            avg_surp = float(vs.mean())

    s_rev = linear_score(rev_pct, low=-5.0, high=30.0) if rev_pct is not None else None
    s_surp = linear_score(avg_surp, low=-10.0, high=15.0) if avg_surp is not None else None
    if s_rev is not None and s_surp is not None:
        growth_score = 0.6 * s_rev + 0.4 * s_surp
    elif s_rev is not None:
        growth_score = s_rev
    else:
        growth_score = 50.0

    # 5. POC (già calcolato in Stadio 1)
    poc_score = float(row_s1["Score_POC"])
    dist_poc = float(row_s1["Dist_POC"])

    # Score Generale (5 pilastri normalizzati su 100)
    total_score = (
        STANDARD_WEIGHTS_5["Valutazione"] * val_score +
        STANDARD_WEIGHTS_5["Qualità Cassa"] * cash_score +
        STANDARD_WEIGHTS_5["Crescita & Stime"] * growth_score +
        STANDARD_WEIGHTS_5["Rischio (Downside)"] * risk_score +
        STANDARD_WEIGHTS_5["Struttura POC"] * poc_score
    )

    days_to_earn = extract_next_earnings_days(cal, ed)
    setup_poc = bool((-10.0 <= dist_poc <= 12.0) and (curr_dd_3y <= -20.0))

    return {
        "Ticker": tk,
        "Nome": name,
        "Settore": sector,
        "Prezzo": round(current_price, 2),
        "Market Cap (Mld)": round(mcap / 1e9, 2) if mcap else None,
        "Score Generale": round(total_score, 1),
        "Score POC": round(poc_score, 1),
        "Dist. POC (%)": round(dist_poc, 1),
        "Overhead Vol (%)": round(float(row_s1["Overhead_Vol"]), 1),
        "Drawdown 3Y (%)": round(curr_dd_3y, 1),
        "Drawdown 5Y (%)": round(float(row_s1["DD_5Y"]), 1),
        "P/E": round(pe_used, 1) if pe_used is not None else None,
        "CROCI (%)": round(croci_val, 1) if croci_val is not None else None,
        "Crescita Ricavi (%)": round(rev_pct, 1) if rev_pct is not None else None,
        "DownVol (%)": round(down_vol_pct, 1),
        "Setup POC": setup_poc,
        "Giorni Trimestrale": days_to_earn,
        "Aggiornato": dt.date.today().strftime("%Y-%m-%d"),
    }


def main():
    universe = fetch_us_universe()
    df_s1 = run_stage_1(universe)
    if df_s1.empty:
        raise RuntimeError("Stadio 1 non ha prodotto risultati.")

    df_cands = select_stage2_candidates(df_s1)
    results = []

    for idx, row in df_cands.iterrows():
        tk = row["Ticker"]
        try:
            res = analyze_single_stage2(row)
            if res is not None:
                results.append(res)
        except Exception as e:
            print(f"Skip {tk}: {e}")

        if (len(results) % 25) == 0 and len(results) > 0:
            print(f"Stadio 2: completati {len(results)} titoli...")
        time.sleep(0.4)

    df_out = pd.DataFrame(results)
    df_out = df_out.sort_values("Score Generale", ascending=False).reset_index(drop=True)
    df_out.to_csv("radar_market.csv", index=False)
    print(f"Salvataggio completato: radar_market.csv ({len(df_out)} titoli).")


if __name__ == "__main__":
    main()
