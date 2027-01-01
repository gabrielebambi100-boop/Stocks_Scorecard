import io
import re
import time
import random
import warnings
import datetime as dt
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==========================================
# PARAMETRI CONFIGURABILI
# ==========================================
MAX_US_EXTRA = 800            # Titoli USA extra (oltre ai 110 leader) campionati da NASDAQ/NYSE
RANDOM_SEED = 42              # Seed fisso per replicabilità del campione
START_DATE = "2008-01-01"     # Warm-up 5Y (2008-2012) -> Test effettivo 2013-2025
END_DATE = "2026-12-31"
SPLIT_DATE = "2020-01-01"     # Periodo 1 (2013-2019) vs Periodo 2 (2020-2025)

DD_THRESHOLD = -0.20          # Drawdown 3Y minimo (-20%)
POC_WINDOW_WKS = 260          # Finestra rolling POC: 5 anni (260 settimane)
POC_BINS = 50                 # Fasce di prezzo Volume Profile
CLUSTER_BAND = 0.10           # Banda Cluster POC (-10% / +10%)
COOLDOWN_WKS = 26             # Pausa di 26 settimane per ticker dopo ogni segnale
COST_RT = 0.0020              # Costi transazione andata/ritorno (20 bps)
MIN_WEEKLY_DVOL_USD = 1_000_000  # Liquidità minima: 1M$/settimana (include Small Cap liquide)
MIN_PRICE_USD = 1.5           # Esclude penny stock

HORIZONS = {"3M": 13, "6M": 26, "12M": 52}
ZONES_ORDER = ["Sopra POC (>+10%)", "Cluster POC (-10%/+10%)", "Sotto POC (<-10%)"]

US_LEADERS = [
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

ITALY_BASE = [
    "A2A.MI", "AMP.MI", "AZM.MI", "BAMI.MI", "BMPS.MI", "BPE.MI", "BPSO.MI", "BZU.MI",
    "CPR.MI", "DIA.MI", "ENEL.MI", "ENI.MI", "ERG.MI", "FBK.MI", "G.MI", "HER.MI",
    "INW.MI", "IP.MI", "ISP.MI", "IVG.MI", "LDO.MI", "MB.MI", "MONC.MI", "NEXI.MI",
    "PIRC.MI", "PRY.MI", "PST.MI", "RACE.MI", "REC.MI", "SPM.MI", "SRG.MI", "STLAM.MI",
    "STMMI.MI", "TEN.MI", "TIT.MI", "TRN.MI", "UCG.MI", "UNI.MI", "BC.MI",
    "ACE.MI", "ANIM.MI", "BGN.MI", "BRE.MI", "CEM.MI", "CE.MI", "CRL.MI",
    "DAN.MI", "DLG.MI", "ELN.MI", "ENAV.MI", "FF.MI", "IF.MI", "IG.MI", "IRE.MI",
    "MAIRE.MI", "MARR.MI", "MOL.MI", "PIA.MI", "REY.MI", "RWAY.MI",
    "SFER.MI", "SES.MI", "SL.MI", "SOL.MI", "TGYM.MI", "TIP.MI", "ZV.MI",
]

EUROPE_BASE = [
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MUV2.DE", "MBG.DE", "BMW.DE",
    "IFX.DE", "ADS.DE", "BAS.DE", "DHL.DE", "DB1.DE", "DBK.DE", "RHM.DE", "ENR.DE",
    "EOAN.DE", "HEN3.DE", "BEI.DE", "MRK.DE", "MTX.DE", "SHL.DE", "SY1.DE", "VOW3.DE",
    "FRE.DE", "HEI.DE", "CBK.DE", "HNR1.DE", "VNA.DE",
    "MC.PA", "OR.PA", "RMS.PA", "TTE.PA", "SAN.PA", "SU.PA", "AI.PA", "SAF.PA",
    "EL.PA", "BNP.PA", "CS.PA", "DG.PA", "SGO.PA", "DSY.PA", "BN.PA", "CAP.PA",
    "ACA.PA", "LR.PA", "ML.PA", "ORA.PA", "PUB.PA", "RI.PA", "KER.PA", "VIE.PA",
    "HO.PA", "GLE.PA", "ENGI.PA", "AC.PA", "EDEN.PA", "RNO.PA",
    "ASML.AS", "ADYEN.AS", "INGA.AS", "UNA.AS", "HEIA.AS", "AD.AS", "WKL.AS",
    "PRX.AS", "ASM.AS", "BESI.AS", "KPN.AS", "NN.AS", "ABI.BR", "UCB.BR", "KBC.BR",
    "ITX.MC", "IBE.MC", "SAN.MC", "BBVA.MC", "AMS.MC", "FER.MC", "AENA.MC",
    "CLNX.MC", "REP.MC", "TEF.MC", "CABK.MC", "ACS.MC", "ELE.MC", "NTGY.MC",
    "NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW", "ABBN.SW", "ZURN.SW", "CFR.SW",
    "SIKA.SW", "HOLN.SW", "LONN.SW", "GIVN.SW", "SREN.SW", "PGHN.SW",
    "SCMN.SW", "GEBN.SW", "SLHN.SW", "LOGN.SW", "SGSN.SW", "KNEBV.HE",
    "AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "REL.L", "BP.L", "GSK.L", "RIO.L",
    "DGE.L", "LSEG.L", "BA.L", "BATS.L", "NG.L", "CPG.L", "EXPN.L", "GLEN.L",
    "BARC.L", "LLOY.L", "NWG.L", "RR.L", "III.L", "AHT.L", "SSE.L",
    "NOVO-B.CO", "DSV.CO", "VWS.CO", "CARL-B.CO", "COLO-B.CO",
    "ATCO-A.ST", "INVE-B.ST", "VOLV-B.ST", "ASSA-B.ST", "SAND.ST", "ERIC-B.ST",
    "HM-B.ST", "SEB-A.ST", "NDA-FI.HE", "NOKIA.HE", "EQNR.OL", "DNB.OL",
]

SUFFIX_TO_CUR = {
    ".MI": "EUR", ".DE": "EUR", ".PA": "EUR", ".AS": "EUR", ".MC": "EUR",
    ".BR": "EUR", ".HE": "EUR", ".SW": "CHF", ".L": "GBp", ".ST": "SEK",
    ".CO": "DKK", ".OL": "NOK",
}

FX_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "GBp": 0.0127, "CHF": 1.12, "SEK": 0.095, "DKK": 0.145, "NOK": 0.092}


# ==========================================
# RACCOLTA UNIVERSO GLOBALE
# ==========================================
def guess_fx_to_usd(tk):
    for suf, cur in SUFFIX_TO_CUR.items():
        if tk.endswith(suf):
            return FX_TO_USD.get(cur, 1.0)
    return 1.0


def scrape_wiki_index(url, suffix, col_hints=("Ticker", "Symbol", "EPIC")):
    found = set()
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=20)
        tables = pd.read_html(io.StringIO(r.text))
        for tbl in tables:
            cols = [str(c) for c in tbl.columns]
            target_col = None
            for h in col_hints:
                for c in cols:
                    if h.lower() in c.lower():
                        target_col = c
                        break
                if target_col:
                    break
            if target_col is None or len(tbl) < 15:
                continue

            for val in tbl[target_col].dropna().astype(str):
                s = re.sub(r"\[.*?\]", "", val).strip().upper().split()[0]
                if not s or len(s) > 12:
                    continue
                if suffix and not s.endswith(suffix):
                    s = s.rstrip(".").replace(".", "-")
                    s = f"{s}{suffix}"
                if re.match(r"^[A-Z0-9\-]+(\.[A-Z]{1,3})?$", s):
                    found.add(s)
            if len(found) >= 15:
                break
    except Exception:
        pass
    return found


def build_global_universe():
    """Costruisce mappa {ticker: area} con USA (Big/Mid/Small) + Europa/Italia."""
    universe_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. USA: 110 leader + campione stratificato deterministico da NASDAQ/NYSE
    us_pool = set()
    for url, sym_col in [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", "Symbol"),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "ACT Symbol"),
    ]:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            df = pd.read_csv(io.StringIO(r.text), sep="|")
            df = df[(df["Test Issue"] == "N") & (df["ETF"] == "N")]
            col = sym_col if sym_col in df.columns else df.columns[0]
            for sym in df[col].dropna().astype(str):
                s = sym.strip().upper()
                if s.isalpha() and 1 <= len(s) <= 4:
                    us_pool.add(s)
        except Exception as e:
            print(f"Avviso lista USA ({url}): {e}")

    extra_candidates = sorted(us_pool - set(US_LEADERS))
    rng = random.Random(RANDOM_SEED)
    sampled_us = rng.sample(extra_candidates, min(MAX_US_EXTRA, len(extra_candidates))) if extra_candidates else []
    for tk in set(US_LEADERS) | set(sampled_us):
        universe_map[tk] = "USA"

    # 2. Europa e Italia
    eu_set = set(ITALY_BASE) | set(EUROPE_BASE)
    wiki_sources = [
        ("https://en.wikipedia.org/wiki/FTSE_MIB", ".MI"),
        ("https://en.wikipedia.org/wiki/DAX", ".DE"),
        ("https://en.wikipedia.org/wiki/CAC_40", ".PA"),
        ("https://en.wikipedia.org/wiki/AEX_index", ".AS"),
        ("https://en.wikipedia.org/wiki/IBEX_35", ".MC"),
        ("https://en.wikipedia.org/wiki/FTSE_100_Index", ".L"),
        ("https://en.wikipedia.org/wiki/Swiss_Market_Index", ".SW"),
    ]
    for url, suf in wiki_sources:
        eu_set.update(scrape_wiki_index(url, suf))

    for tk in eu_set:
        universe_map[tk] = "Europa/Italia"

    counts = pd.Series(list(universe_map.values())).value_counts().to_dict()
    print(f"Universo iniziale: {len(universe_map)} ticker -> {counts}")
    return universe_map


def download_weekly_data(universe_map):
    benchmarks = ["SPY", "EXSA.DE"]
    all_tks = sorted(set(universe_map.keys()) | set(benchmarks))
    print(f"Download storico settimanale ({START_DATE} -> {END_DATE}) per {len(all_tks)} simboli...")

    data_map = {}
    batch_size = 100
    for i in range(0, len(all_tks), batch_size):
        batch = all_tks[i : i + batch_size]
        try:
            raw = yf.download(
                batch,
                start=START_DATE,
                end=END_DATE,
                interval="1wk",
                auto_adjust=False,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception:
            continue
        if raw is None or raw.empty:
            continue

        for tk in batch:
            try:
                df = raw[tk].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
                req = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
                if not all(c in df.columns for c in req):
                    continue
                df = df[req].dropna()
                df = df[(df["Close"] > 0) & (df["Open"] > 0) & (df["Adj Close"] > 0) & (df["Volume"] > 0)]
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                if len(df) >= POC_WINDOW_WKS + 60:
                    data_map[tk] = df
            except Exception:
                continue
        time.sleep(0.35)

    valid_stocks = [t for t in data_map.keys() if t not in benchmarks]
    area_cnt = pd.Series([universe_map[t] for t in valid_stocks]).value_counts().to_dict()
    print(f"Serie storiche valide (min 6+ anni): {len(valid_stocks)} titoli -> {area_cnt}")
    return data_map


# ==========================================
# CALCOLO POC POINT-IN-TIME
# ==========================================
def compute_poc_pit(highs, lows, closes, vols, n_bins=POC_BINS):
    p_min = float(lows.min())
    p_max = float(highs.max())
    if p_max <= p_min:
        return None

    edges = np.linspace(p_min, p_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vol_bins = np.zeros(n_bins, dtype=float)

    typ_p = (highs + lows + closes) / 3.0
    dvols = vols * typ_p

    lo_idx = np.clip(np.searchsorted(edges, lows, side="right") - 1, 0, n_bins - 1)
    hi_idx = np.clip(np.searchsorted(edges, highs, side="right") - 1, 0, n_bins - 1)

    for j in range(len(closes)):
        l_i = lo_idx[j]
        h_i = hi_idx[j]
        if h_i >= l_i:
            vol_bins[l_i : h_i + 1] += dvols[j] / (h_i - l_i + 1)

    if vol_bins.sum() <= 0:
        return None
    return float(centers[int(np.argmax(vol_bins))])


# ==========================================
# EVENT STUDY: 1 EVENTO (DD <= -20%), 3 ZONE POC
# ==========================================
def run_event_study(data_map, universe_map):
    if "SPY" not in data_map:
        raise RuntimeError("Benchmark SPY mancante.")

    bench_prep = {}
    for b_tk in ["SPY", "EXSA.DE"]:
        if b_tk in data_map:
            bdf = data_map[b_tk]
            bfac = bdf["Adj Close"] / bdf["Close"]
            bench_prep[b_tk] = {
                "open_tr": bdf["Open"] * bfac,
                "close_tr": bdf["Adj Close"],
            }

    events = []
    tickers = [t for t in data_map.keys() if t in universe_map]

    for tk in tickers:
        df = data_map[tk]
        area = universe_map[tk]
        b_tk = "SPY" if (area == "USA" or "EXSA.DE" not in bench_prep) else "EXSA.DE"
        fx_usd = guess_fx_to_usd(tk)

        n = len(df)
        dates = df.index
        b_ent = bench_prep[b_tk]["open_tr"].reindex(dates).ffill().values
        b_ext = bench_prep[b_tk]["close_tr"].reindex(dates).ffill().values

        opens = df["Open"].values
        highs = df["High"].values
        lows = df["Low"].values
        closes = df["Close"].values
        adj_closes = df["Adj Close"].values
        vols = df["Volume"].values

        adj_factor = adj_closes / closes
        open_tr = opens * adj_factor
        low_tr = lows * adj_factor

        s_close = pd.Series(closes)
        roll_max_3y = s_close.rolling(156, min_periods=104).max().values
        dd_3y = closes / roll_max_3y - 1.0
        med_dvol_usd = pd.Series(closes * vols * fx_usd).rolling(26).median().values

        last_sig = -999

        for t in range(POC_WINDOW_WKS, n - 54):
            if t - last_sig < COOLDOWN_WKS:
                continue
            if np.isnan(dd_3y[t]) or np.isnan(med_dvol_usd[t]):
                continue
            if dd_3y[t] > DD_THRESHOLD:
                continue
            if (closes[t] * fx_usd) < MIN_PRICE_USD or med_dvol_usd[t] < MIN_WEEKLY_DVOL_USD:
                continue

            poc_p = compute_poc_pit(
                highs[t - POC_WINDOW_WKS + 1 : t + 1],
                lows[t - POC_WINDOW_WKS + 1 : t + 1],
                closes[t - POC_WINDOW_WKS + 1 : t + 1],
                vols[t - POC_WINDOW_WKS + 1 : t + 1],
            )
            if poc_p is None or poc_p <= 0:
                continue

            dist_poc = (closes[t] - poc_p) / poc_p
            if dist_poc > CLUSTER_BAND:
                zone = "Sopra POC (>+10%)"
            elif dist_poc >= -CLUSTER_BAND:
                zone = "Cluster POC (-10%/+10%)"
            else:
                zone = "Sotto POC (<-10%)"

            ent_idx = t + 1
            entry_p = open_tr[ent_idx]
            bench_entry = b_ent[ent_idx]
            if entry_p <= 0 or bench_entry <= 0 or np.isnan(bench_entry):
                continue

            # Controllo anti-glitch su split/dati corrotti di Yahoo
            ret_12m_raw = adj_closes[ent_idx + 52] / entry_p - 1.0
            if ret_12m_raw > 6.0 or ret_12m_raw < -0.99:
                continue

            rec = {
                "Ticker": tk,
                "Area": area,
                "Benchmark": b_tk,
                "Date": dates[t],
                "Year": int(dates[t].year),
                "Month": dates[t].strftime("%Y-%m"),
                "Period": "2013-2019" if dates[t] < pd.Timestamp(SPLIT_DATE) else "2020-2025",
                "Zone": zone,
                "Dist_POC_Pct": round(dist_poc * 100.0, 1),
                "DD_3Y_Pct": round(dd_3y[t] * 100.0, 1),
                "Med_DVol_USD": float(med_dvol_usd[t]),
            }

            for lbl, h in HORIZONS.items():
                exit_idx = ent_idx + h
                stk_ret = (adj_closes[exit_idx] / entry_p - 1.0) - COST_RT
                b_ret = b_ext[exit_idx] / bench_entry - 1.0
                rec[f"Ret_{lbl}"] = stk_ret * 100.0
                rec[f"ExRet_{lbl}"] = (stk_ret - b_ret) * 100.0

            min_low_6m = float(np.min(low_tr[ent_idx : ent_idx + 26]))
            rec["MAE_6M"] = min(0.0, (min_low_6m / entry_p - 1.0) * 100.0)

            last_sig = t
            events.append(rec)

    df_ev = pd.DataFrame(events)
    if df_ev.empty:
        return df_ev

    # Classificazione Big / Mid / Small point-in-time per Area e Anno (zero look-ahead)
    def assign_tier(s):
        if len(s) < 9:
            return pd.Series(["Mid"] * len(s), index=s.index)
        try:
            return pd.qcut(s.rank(method="first"), 3, labels=["Small", "Mid", "Big"])
        except Exception:
            return pd.Series(["Mid"] * len(s), index=s.index)

    df_ev["Size_Tier"] = df_ev.groupby(["Area", "Year"])["Med_DVol_USD"].transform(assign_tier)
    return df_ev


# ==========================================
# STATISTICHE, REPORT MARKDOWN & GRAFICO
# ==========================================
def monthly_tstat(df_sub, col):
    m_means = df_sub.groupby("Month")[col].mean().dropna()
    if len(m_means) < 5:
        return np.nan
    se = m_means.std(ddof=1) / np.sqrt(len(m_means))
    return float(m_means.mean() / se) if se > 0 else np.nan


def paired_spread_stats(df, zone_a, zone_b, col="ExRet_6M"):
    """Differenza mensile accoppiata (Zone A - Zone B) e relativo t-stat."""
    ma = df[df["Zone"] == zone_a].groupby("Month")[col].mean()
    mb = df[df["Zone"] == zone_b].groupby("Month")[col].mean()
    common = ma.index.intersection(mb.index)
    if len(common) < 6:
        return np.nan, np.nan, len(common)
    diff = ma.loc[common] - mb.loc[common]
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    t_val = float(diff.mean() / se) if se > 0 else np.nan
    return float(diff.mean()), t_val, len(common)


def build_summary_df(df):
    rows = []
    for z in ZONES_ORDER:
        sub = df[df["Zone"] == z]
        if sub.empty:
            continue
        rows.append({
            "Zona POC": z,
            "N Trade": len(sub),
            "ExRet 3M": f"{sub['ExRet_3M'].mean():+.2f}%",
            "ExRet 6M": f"{sub['ExRet_6M'].mean():+.2f}%",
            "t-stat 6M": f"{monthly_tstat(sub, 'ExRet_6M'):.2f}",
            "ExRet 12M": f"{sub['ExRet_12M'].mean():+.2f}%",
            "WinRate 6M": f"{(sub['ExRet_6M'] > 0).mean() * 100.0:.1f}%",
            "MAE Med 6M": f"{sub['MAE_6M'].median():.1f}%",
            "MAE P05 6M": f"{sub['MAE_6M'].quantile(0.05):.1f}%",
        })
    return pd.DataFrame(rows)


def df_to_md(df):
    if df.empty:
        return "_Nessun dato sufficiente._"
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + [":---:"] * (len(headers) - 1)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def save_4panel_chart(df):
    short_lbl = ["Sopra POC\n(>+10%)", "Cluster POC\n(-10%/+10%)", "Sotto POC\n(<-10%)"]
    colors = ["#58A6FF", "#2EA043", "#F85149"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    fig.patch.set_facecolor("#0D1117")
    for ax in axes.flat:
        ax.set_facecolor("#161B22")
        ax.tick_params(colors="#E6EDF3", labelsize=9.5)
        ax.spines["bottom"].set_color("#30363D")
        ax.spines["left"].set_color("#30363D")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axhline(0, color="#8B949E", linestyle="--", linewidth=0.9)

    def annotate_bars(ax, bars, fmt="{:+.1f}%"):
        for b in bars:
            h = b.get_height()
            if np.isnan(h):
                continue
            va = "bottom" if h >= 0 else "top"
            offset = 0.25 if h >= 0 else -0.35
            ax.text(
                b.get_x() + b.get_width() / 2.0, h + offset,
                fmt.format(h), ha="center", va=va,
                color="#E6EDF3", fontsize=9, fontweight="bold"
            )

    # Pannello 1: Excess Return Medio 6M e 12M
    x = np.arange(3)
    w = 0.35
    ex6 = [df[df["Zone"] == z]["ExRet_6M"].mean() for z in ZONES_ORDER]
    ex12 = [df[df["Zone"] == z]["ExRet_12M"].mean() for z in ZONES_ORDER]
    b1 = axes[0, 0].bar(x - w / 2, ex6, width=w, color="#2EA043", label="6 Mesi")
    b2 = axes[0, 0].bar(x + w / 2, ex12, width=w, color="#58A6FF", label="12 Mesi")
    annotate_bars(axes[0, 0], b1)
    annotate_bars(axes[0, 0], b2)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(short_lbl)
    axes[0, 0].set_title("1. Excess Return Medio vs Benchmark (%)", color="#E6EDF3", fontweight="bold")
    axes[0, 0].legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3")

    # Pannello 2: Protezione Rischio (MAE Mediano e Peggior 5%)
    mae_med = [df[df["Zone"] == z]["MAE_6M"].median() for z in ZONES_ORDER]
    mae_p05 = [df[df["Zone"] == z]["MAE_6M"].quantile(0.05) for z in ZONES_ORDER]
    b3 = axes[0, 1].bar(x - w / 2, mae_med, width=w, color="#D29922", label="MAE Mediano")
    b4 = axes[0, 1].bar(x + w / 2, mae_p05, width=w, color="#F85149", label="Coda Peggior 5%")
    annotate_bars(axes[0, 1], b3, fmt="{:.1f}%")
    annotate_bars(axes[0, 1], b4, fmt="{:.1f}%")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(short_lbl)
    axes[0, 1].set_title("2. Rischio Post-Ingresso a 6M (MAE %)", color="#E6EDF3", fontweight="bold")
    axes[0, 1].legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3")

    # Pannello 3: Stabilità nel tempo (2013-2019 vs 2020-2025)
    p1 = [df[(df["Zone"] == z) & (df["Period"] == "2013-2019")]["ExRet_6M"].mean() for z in ZONES_ORDER]
    p2 = [df[(df["Zone"] == z) & (df["Period"] == "2020-2025")]["ExRet_6M"].mean() for z in ZONES_ORDER]
    b5 = axes[1, 0].bar(x - w / 2, p1, width=w, color="#8B949E", label="2013-2019")
    b6 = axes[1, 0].bar(x + w / 2, p2, width=w, color="#A371F7", label="2020-2025")
    annotate_bars(axes[1, 0], b5)
    annotate_bars(axes[1, 0], b6)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(short_lbl)
    axes[1, 0].set_title("3. Stabilità Excess Return 6M: Prima vs Dopo 2020", color="#E6EDF3", fontweight="bold")
    axes[1, 0].legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3")

    # Pannello 4: USA vs Europa/Italia
    u_ex = [df[(df["Zone"] == z) & (df["Area"] == "USA")]["ExRet_6M"].mean() for z in ZONES_ORDER]
    e_ex = [df[(df["Zone"] == z) & (df["Area"] == "Europa/Italia")]["ExRet_6M"].mean() for z in ZONES_ORDER]
    b7 = axes[1, 1].bar(x - w / 2, u_ex, width=w, color="#58A6FF", label="USA (vs SPY)")
    b8 = axes[1, 1].bar(x + w / 2, e_ex, width=w, color="#F0883E", label="Europa/Italia (vs EXSA.DE)")
    annotate_bars(axes[1, 1], b7)
    annotate_bars(axes[1, 1], b8)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(short_lbl)
    axes[1, 1].set_title("4. Excess Return 6M per Area Geografica (%)", color="#E6EDF3", fontweight="bold")
    axes[1, 1].legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#E6EDF3")

    plt.tight_layout(pad=2.0)
    plt.savefig("backtest_poc_results.png", dpi=150, facecolor=fig.get_facecolor())
    print("Grafico salvato in: backtest_poc_results.png")


def generate_markdown_report(df):
    today = dt.date.today().strftime("%Y-%m-%d")
    n_tickers = df["Ticker"].nunique()
    area_counts = df.groupby("Area")["Ticker"].nunique().to_dict()
    area_txt = ", ".join(f"{k}: {v} titoli" for k, v in area_counts.items())

    z_cl = "Cluster POC (-10%/+10%)"
    z_up = "Sopra POC (>+10%)"
    z_dn = "Sotto POC (<-10%)"

    sp_dn, t_dn, m_dn = paired_spread_stats(df, z_cl, z_dn, "ExRet_6M")
    sp_up, t_up, m_up = paired_spread_stats(df, z_cl, z_up, "ExRet_6M")

    mae_cl = df[df["Zone"] == z_cl]["MAE_6M"].median()
    mae_up = df[df["Zone"] == z_up]["MAE_6M"].median()
    mae_dn = df[df["Zone"] == z_dn]["MAE_6M"].median()

    # Verdetto operativo automatico
    beats_down = pd.notna(sp_dn) and (sp_dn > 0.5)
    beats_up = pd.notna(sp_up) and (sp_up > 0.5)
    protects_mae = (mae_cl > mae_up + 1.0) and (mae_cl > mae_dn + 1.0)

    if beats_up and beats_down:
        verdict = "PROMOSSO: il Cluster POC batte sia 'Sopra POC' sia 'Sotto POC' sull'Excess Return a 6 mesi. Ha senso mantenerlo nello score."
    elif beats_down and not beats_up:
        verdict = "SEGNALE ASIMMETRICO (SOLO FILTRO RESISTENZA): stare Sotto POC penalizza rispetto al Cluster, ma comprare Sopra POC rende comunque di più. Ridurre il peso del POC o usarlo solo come penalità per chi è sotto."
    elif protects_mae:
        verdict = "FILTRO DI RISCHIO: il Cluster POC non genera extra-rendimento superiore, ma riduce sensibilmente il drawdown post-ingresso (MAE)."
    else:
        verdict = "NON VALIDATO COME FATTORE DI SCORE: il Cluster POC non batte le altre zone né su rendimento né su protezione dal drawdown. Tenerlo solo come supporto visivo su TradingView."

    sp_dn_txt = f"{sp_dn:+.2f}% (t = {t_dn:.2f}, {m_dn} mesi comuni)" if pd.notna(sp_dn) else "N/D"
    sp_up_txt = f"{sp_up:+.2f}% (t = {t_up:.2f}, {m_up} mesi comuni)" if pd.notna(sp_up) else "N/D"

    lines = [
        "# Backtest Segnale POC — Report Event Study (3 Zone)",
        f"- **Data esecuzione:** {today}",
        f"- **Campione effettivo:** {len(df)} segnali su {n_tickers} aziende ({area_txt})",
        f"- **Regola evento:** Drawdown 3Y <= -20%, liquidità >= 1M$/settimana, cooldown 26 settimane, costi 20 bps A/R.",
        f"- **Benchmark:** `SPY` per USA, `EXSA.DE` (STOXX Europe 600) per Europa/Italia.",
        "",
        "## Verdetto Sintetico",
        f"> **{verdict}**",
        "",
        f"- **Effetto Resistenza (Cluster POC − Sotto POC a 6M):** `{sp_dn_txt}`",
        f"- **Effetto Supporto (Cluster POC − Sopra POC a 6M):** `{sp_up_txt}`",
        f"- **Drawdown mediano post-ingresso (MAE 6M):** Sopra `{mae_up:.1f}%` · Cluster `{mae_cl:.1f}%` · Sotto `{mae_dn:.1f}%`",
        "",
        "![Risultati Backtest POC](backtest_poc_results.png)",
        "",
        "## 1. Risultati Generali (2013–2025)",
        df_to_md(build_summary_df(df)),
        "",
        "## 2. Stabilità nel Tempo",
        "### Periodo 1 (2013–2019)",
        df_to_md(build_summary_df(df[df["Period"] == "2013-2019"])),
        "",
        "### Periodo 2 (2020–2025)",
        df_to_md(build_summary_df(df[df["Period"] == "2020-2025"])),
        "",
        "## 3. Confronto Geografico (USA vs Europa/Italia)",
        "### Mercato USA (vs SPY)",
        df_to_md(build_summary_df(df[df["Area"] == "USA"])),
        "",
        "### Europa & Italia (vs EXSA.DE)",
        df_to_md(build_summary_df(df[df["Area"] == "Europa/Italia"])),
        "",
        "## 4. Spaccato per Dimensione / Liquidità (Point-in-Time)",
        "_Fasce calcolate sui terzili di Dollar Volume mediano per Area e Anno alla data del segnale (nessun look-ahead)._",
        "",
    ]

    for tier in ["Big", "Mid", "Small"]:
        lines.append(f"### Fascia {tier}")
        lines.append(df_to_md(build_summary_df(df[df["Size_Tier"] == tier])))
        lines.append("")

    lines.extend([
        "---",
        "**Nota metodologica:** i dati Yahoo Finance non includono i titoli falliti o delistati (*survivorship bias*). "
        "I rendimenti assoluti risultano quindi leggermente sovrastimati: per valutare il POC vanno guardate le **differenze tra le 3 zone**.",
    ])

    report_text = "\n".join(lines)
    with open("BACKTEST_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_text)
    print("Report salvato in: BACKTEST_REPORT.md")
    print("\n" + "=" * 80)
    print(verdict)
    print("=" * 80)


def main():
    universe_map = build_global_universe()
    data_map = download_weekly_data(universe_map)
    df_ev = run_event_study(data_map, universe_map)

    if df_ev.empty:
        raise RuntimeError("Nessun segnale generato.")

    df_ev.to_csv("backtest_poc_trades.csv", index=False)
    print(f"Totale segnali registrati: {len(df_ev)} su {df_ev['Ticker'].nunique()} titoli.")
    save_4panel_chart(df_ev)
    generate_markdown_report(df_ev)


if __name__ == "__main__":
    main()
