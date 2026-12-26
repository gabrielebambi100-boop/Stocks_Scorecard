import io
import re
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
    "Crescita & Sorprese": 0.15 / 0.85,
    "Rischio (Downside)": 0.15 / 0.85,
    "Struttura POC": 0.20 / 0.85,
}

US_SECTOR_LEADERS = [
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

# Base garantita Italia: FTSE MIB + principali Mid Cap liquide (.MI)
ITALY_BASE = [
    "A2A.MI", "AMP.MI", "AZM.MI", "BAMI.MI", "BMPS.MI", "BPE.MI", "BPSO.MI", "BZU.MI",
    "CPR.MI", "DIA.MI", "ENEL.MI", "ENI.MI", "ERG.MI", "FBK.MI", "G.MI", "HER.MI",
    "INW.MI", "IP.MI", "ISP.MI", "IVG.MI", "LDO.MI", "MB.MI", "MONC.MI", "NEXI.MI",
    "PIRC.MI", "PRY.MI", "PST.MI", "RACE.MI", "REC.MI", "SPM.MI", "SRG.MI", "STLAM.MI",
    "STMMI.MI", "TEN.MI", "TIT.MI", "TRN.MI", "UCG.MI", "UNI.MI", "BC.MI",
    # Mid Cap liquide
    "ACE.MI", "ANIM.MI", "BGN.MI", "BRE.MI", "BZU.MI", "CEM.MI", "CE.MI", "CRL.MI",
    "DAN.MI", "DLG.MI", "ELN.MI", "ENAV.MI", "FF.MI", "IF.MI", "IG.MI", "IRE.MI",
    "LTMC.MI", "MAIRE.MI", "MARR.MI", "MOL.MI", "PIA.MI", "REY.MI", "RWAY.MI",
    "SFER.MI", "SES.MI", "SL.MI", "SOL.MI", "TGYM.MI", "TIP.MI", "WBD.MI", "ZV.MI",
]

# Base garantita Europa Core (DE, FR, NL, ES, CH, UK, Nordics)
EUROPE_BASE = [
    # Germania (.DE)
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "AIR.DE", "MUV2.DE", "MBG.DE", "BMW.DE",
    "IFX.DE", "ADS.DE", "BAS.DE", "DHL.DE", "DB1.DE", "DBK.DE", "RHM.DE", "ENR.DE",
    "EOAN.DE", "HEN3.DE", "BEI.DE", "MRK.DE", "MTX.DE", "SHL.DE", "SY1.DE", "VOW3.DE",
    "FRE.DE", "HEI.DE", "CBK.DE", "DTG.DE", "HNR1.DE", "VNA.DE",
    # Francia (.PA)
    "MC.PA", "OR.PA", "RMS.PA", "TTE.PA", "SAN.PA", "SU.PA", "AI.PA", "SAF.PA",
    "EL.PA", "BNP.PA", "CS.PA", "DG.PA", "SGO.PA", "DSY.PA", "BN.PA", "CAP.PA",
    "ACA.PA", "LR.PA", "ML.PA", "ORA.PA", "PUB.PA", "RI.PA", "KER.PA", "VIE.PA",
    "HO.PA", "GLE.PA", "ENGI.PA", "AC.PA", "EDEN.PA", "RNO.PA",
    # Olanda & Belgio (.AS / .BR)
    "ASML.AS", "ADYEN.AS", "INGA.AS", "UNA.AS", "HEIA.AS", "AD.AS", "WKL.AS",
    "PRX.AS", "ASM.AS", "BESI.AS", "KPN.AS", "NN.AS", "ABI.BR", "UCB.BR", "KBC.BR",
    # Spagna (.MC)
    "ITX.MC", "IBE.MC", "SAN.MC", "BBVA.MC", "AMS.MC", "FER.MC", "AENA.MC",
    "CLNX.MC", "REP.MC", "TEF.MC", "CABK.MC", "ACS.MC", "ELE.MC", "NTGY.MC",
    # Svizzera (.SW)
    "NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW", "ABBN.SW", "ZURN.SW", "CFR.SW",
    "SIKA.SW", "HOLN.SW", "LONN.SW", "GIVN.SW", "ALCON.SW", "SREN.SW", "PGHN.SW",
    "SCMN.SW", "GEBN.SW", "SLHN.SW", "LOGN.SW", "SGSN.SW", "KNEBV.HE",
    # UK (.L)
    "AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "REL.L", "BP.L", "GSK.L", "RIO.L",
    "DGE.L", "LSEG.L", "BA.L", "BATS.L", "NG.L", "CPG.L", "EXPN.L", "GLEN.L",
    "BARC.L", "LLOY.L", "NWG.L", "RR.L", "III.L", "AHT.L", "HLN.L", "SSE.L",
    # Nordics (.CO / .ST / .HE / .OL)
    "NOVO-B.CO", "DSV.CO", "ORSTED.CO", "VWS.CO", "CARL-B.CO", "COLO-B.CO",
    "ATCO-A.ST", "INVE-B.ST", "VOLV-B.ST", "ASSA-B.ST", "SAND.ST", "ERIC-B.ST",
    "EVO.ST", "HM-B.ST", "SEB-A.ST", "NDA-FI.HE", "NOKIA.HE", "EQNR.OL", "DNB.OL",
]

SUFFIX_TO_CURRENCY = {
    ".MI": "EUR", ".DE": "EUR", ".PA": "EUR", ".AS": "EUR", ".MC": "EUR",
    ".BR": "EUR", ".HE": "EUR", ".SW": "CHF", ".L": "GBp", ".ST": "SEK",
    ".CO": "DKK", ".OL": "NOK",
}

POC_BINS = 50
MIN_WEEKS_HISTORY = 150
MIN_PRICE_USD = 1.5
MIN_WEEKLY_DVOL_US = 5_000_000   # 5M$/settimana per USA
MIN_WEEKLY_DVOL_EU = 2_000_000   # 2M$/settimana per Italia/Europa (include Mid Cap)

FX_CACHE = {}


# ==========================================
# GESTIONE VALUTE & CAMBI
# ==========================================
def _normalize_subunit(cur):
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


def get_fx_multiplier(from_cur, to_cur):
    if not from_cur or not to_cur or from_cur == to_cur:
        return 1.0
    b_from, mult_from = _normalize_subunit(from_cur)
    b_to, mult_to = _normalize_subunit(to_cur)
    if b_from == b_to:
        return float(mult_from / mult_to)

    key = (b_from, b_to)
    if key not in FX_CACHE:
        rate = None
        try:
            h = yf.Ticker(f"{b_from}{b_to}=X").history(period="5d")
            if h is not None and not h.empty and "Close" in h.columns:
                val = float(h["Close"].dropna().iloc[-1])
                if val > 0:
                    rate = val
        except Exception:
            pass
        if rate is None:
            try:
                h_inv = yf.Ticker(f"{b_to}{b_from}=X").history(period="5d")
                if h_inv is not None and not h_inv.empty and "Close" in h_inv.columns:
                    val = float(h_inv["Close"].dropna().iloc[-1])
                    if val > 0:
                        rate = 1.0 / val
            except Exception:
                pass
        FX_CACHE[key] = rate

    pair_rate = FX_CACHE[key]
    if pair_rate is None:
        return None
    return float(mult_from * pair_rate / mult_to)


def guess_currency_from_ticker(tk):
    for suf, cur in SUFFIX_TO_CURRENCY.items():
        if tk.endswith(suf):
            return cur
    return "USD"


def preload_stage1_fx():
    for cur in ["EUR", "GBP", "CHF", "SEK", "DKK", "NOK"]:
        get_fx_multiplier(cur, "USD")


# ==========================================
# UTILITY DI SCORING & BILANCI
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
# RACCOLTA UNIVERSO GLOBALE (USA + ITALIA + EUROPA)
# ==========================================
def scrape_wiki_index_tickers(url, suffix, col_hints=("Ticker", "Symbol", "EPIC")):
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
                s = re.sub(r"\[.*?\]", "", val).strip().upper()
                s = s.split()[0]
                if not s or len(s) > 12:
                    continue
                if suffix and not s.endswith(suffix):
                    if "." in s:
                        s = s.rstrip(".")
                        if "." in s:
                            s = s.replace(".", "-")
                    s = f"{s}{suffix}"
                if re.match(r"^[A-Z0-9\-]+(\.[A-Z]{1,3})?$", s):
                    found.add(s)
            if len(found) >= 15:
                break
    except Exception as e:
        print(f"Avviso wiki ({url}): {e}")
    return found


def fetch_global_universe():
    """Restituisce dizionario {ticker: area} per USA, Italia ed Europa."""
    universe_map = {}

    # 1. USA (NASDAQ + NYSE)
    headers = {"User-Agent": "Mozilla/5.0"}
    us_tickers = set(US_SECTOR_LEADERS)
    try:
        r = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", headers=headers, timeout=20)
        df_n = pd.read_csv(io.StringIO(r.text), sep="|")
        df_n = df_n[(df_n["Test Issue"] == "N") & (df_n["ETF"] == "N")]
        for sym in df_n["Symbol"].dropna().astype(str):
            s = sym.strip().upper()
            if s.isalpha() and 1 <= len(s) <= 4:
                us_tickers.add(s)
    except Exception as e:
        print(f"Avviso nasdaqlisted: {e}")

    try:
        r = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", headers=headers, timeout=20)
        df_o = pd.read_csv(io.StringIO(r.text), sep="|")
        df_o = df_o[(df_o["Test Issue"] == "N") & (df_o["ETF"] == "N")]
        col_sym = "ACT Symbol" if "ACT Symbol" in df_o.columns else df_o.columns[0]
        for sym in df_o[col_sym].dropna().astype(str):
            s = sym.strip().upper()
            if s.isalpha() and 1 <= len(s) <= 4:
                us_tickers.add(s)
    except Exception as e:
        print(f"Avviso otherlisted: {e}")

    for tk in us_tickers:
        universe_map[tk] = "USA"

    # 2. ITALIA (Base curata + FTSE MIB dinamico da Wikipedia)
    it_tickers = set(ITALY_BASE)
    it_tickers.update(scrape_wiki_index_tickers("https://en.wikipedia.org/wiki/FTSE_MIB", ".MI"))
    for tk in it_tickers:
        universe_map[tk] = "Italia"

    # 3. EUROPA ex-Italia (Base curata + indici principali da Wikipedia)
    eu_tickers = set(EUROPE_BASE)
    wiki_eu_sources = [
        ("https://en.wikipedia.org/wiki/DAX", ".DE"),
        ("https://en.wikipedia.org/wiki/CAC_40", ".PA"),
        ("https://en.wikipedia.org/wiki/AEX_index", ".AS"),
        ("https://en.wikipedia.org/wiki/IBEX_35", ".MC"),
        ("https://en.wikipedia.org/wiki/FTSE_100_Index", ".L"),
        ("https://en.wikipedia.org/wiki/Swiss_Market_Index", ".SW"),
    ]
    for url, suf in wiki_eu_sources:
        eu_tickers.update(scrape_wiki_index_tickers(url, suf))

    for tk in eu_tickers:
        if tk not in universe_map:
            universe_map[tk] = "Europa"

    counts = pd.Series(list(universe_map.values())).value_counts().to_dict()
    print(f"Universo globale raccolto: {len(universe_map)} ticker -> {counts}")
    return universe_map


# ==========================================
# STADIO 1: SCANSIONE MASSIVA PREZZI & VOLUMI
# ==========================================
def run_stage_1(universe_map):
    print("Avvio Stadio 1: scansione massiva prezzi settimanali 5Y...")
    preload_stage1_fx()

    tickers = sorted(universe_map.keys())
    stage1_rows = []
    batch_size = 100
    leaders_set = set(US_SECTOR_LEADERS) | set(ITALY_BASE)

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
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
                area = universe_map[tk]
                cur_guess = guess_currency_from_ticker(tk)
                fx_to_usd = get_fx_multiplier(cur_guess, "USD") or 1.0

                last_p_usd = last_p * fx_to_usd
                if last_p_usd < MIN_PRICE_USD:
                    continue

                avg_wk_dvol_usd = float((df_tk["Close"] * df_tk["Volume"]).tail(26).mean()) * fx_to_usd
                min_dvol = MIN_WEEKLY_DVOL_US if area == "USA" else MIN_WEEKLY_DVOL_EU
                if tk not in leaders_set and avg_wk_dvol_usd < min_dvol:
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
                    "Area": area,
                    "Price": last_p,
                    "AvgWkDVol_USD": avg_wk_dvol_usd,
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
    if not df_s1.empty:
        print(f"Stadio 1 completato: {len(df_s1)} titoli liquidi -> {df_s1['Area'].value_counts().to_dict()}")
    return df_s1


def select_stage2_candidates(df_s1):
    """Quote bilanciate per Area: Italia (tutti i liquidi), Europa (120), USA (~240)."""
    if df_s1.empty:
        return df_s1

    selected_parts = []

    # 1. ITALIA: promuovi tutti i titoli italiani liquidi dello Stadio 1
    df_it = df_s1[df_s1["Area"] == "Italia"]
    selected_parts.append(df_it)

    # 2. EUROPA: 60 più liquidi + 60 migliori per POC/Rischio
    df_eu = df_s1[df_s1["Area"] == "Europa"]
    eu_liq = df_eu.nlargest(60, "AvgWkDVol_USD")
    eu_rest = df_eu[~df_eu["Ticker"].isin(set(eu_liq["Ticker"]))]
    eu_poc = eu_rest.nlargest(60, "Stage1_Score")
    selected_parts.extend([eu_liq, eu_poc])

    # 3. USA: 110 leader settoriali + 60 più liquidi + 80 migliori small/mid cap POC/Rischio
    df_us = df_s1[df_s1["Area"] == "USA"]
    us_lead = df_us[df_us["Ticker"].isin(set(US_SECTOR_LEADERS))]
    us_rest = df_us[~df_us["Ticker"].isin(set(us_lead["Ticker"]))]
    us_liq = us_rest.nlargest(60, "AvgWkDVol_USD")
    us_rest2 = us_rest[~us_rest["Ticker"].isin(set(us_liq["Ticker"]))]
    us_poc = us_rest2.nlargest(80, "Stage1_Score")
    selected_parts.extend([us_lead, us_liq, us_poc])

    selected = pd.concat(selected_parts, ignore_index=True).drop_duplicates(subset=["Ticker"])
    print(f"Candidati promossi allo Stadio 2: {len(selected)} -> {selected['Area'].value_counts().to_dict()}")
    return selected


# ==========================================
# STADIO 2: ANALISI BILANCI & SCORECARD COMPLETA
# ==========================================
def analyze_single_stage2(row_s1):
    tk = row_s1["Ticker"]
    area = row_s1["Area"]
    t = yf.Ticker(tk)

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
    px_cur = info.get("currency") or guess_currency_from_ticker(tk)
    fin_cur = info.get("financialCurrency") or px_cur
    mcap = info.get("marketCap")

    # 1. Valutazione (con gestione valute e distinzione utili negativi vs dato mancante)
    pe_used = None
    pe_status = "missing"
    f_pe = info.get("forwardPE")
    t_pe = info.get("trailingPE")
    if f_pe and f_pe > 0 and t_pe and t_pe > 0:
        ratio = f_pe / t_pe
        pe_used = t_pe if (ratio < 0.40 or ratio > 2.50) else f_pe
        pe_status = "ok"
    elif f_pe and f_pe > 0:
        pe_used = f_pe
        pe_status = "ok"
    elif t_pe and t_pe > 0:
        pe_used = t_pe
        pe_status = "ok"
    else:
        eps_s = get_statement_row(inc, ["Diluted EPS", "Basic EPS"])
        ni_s = get_statement_row(inc, ["Net Income", "Net Income Common Stockholders"])
        if (not eps_s.empty and float(eps_s.iloc[-1]) <= 0) or (not ni_s.empty and float(ni_s.iloc[-1]) <= 0):
            pe_status = "negative"
        else:
            fx_fin_to_px = get_fx_multiplier(fin_cur, px_cur)
            if fx_fin_to_px is not None and not eps_s.empty and float(eps_s.iloc[-1]) > 0:
                eps_conv = float(eps_s.iloc[-1]) * fx_fin_to_px
                if eps_conv > 0:
                    pe_used = float(current_price / eps_conv)
                    pe_status = "ok"

    if pe_status == "ok":
        val_score = linear_score(pe_used, low=10.0, high=45.0, invert=True)
        val_has = True
    elif pe_status == "negative":
        val_score = 15.0
        val_has = True
    else:
        val_score = 50.0
        val_has = False

    # 2. Qualità Cassa (definizione unica Debt + Equity - Cash)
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

        debt_s = get_statement_row(bs, ["Total Debt"])
        eq_s = get_statement_row(bs, ["Stockholders Equity", "Common Stock Equity"])
        cash_s = get_statement_row(bs, ["Cash And Cash Equivalents"])
        ic = None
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

        if fcf is not None and ic is not None and ic > 0:
            croci_val = (fcf / ic) * 100.0
        elif info.get("returnOnEquity") is not None:
            croci_val = float(info["returnOnEquity"] * 100.0)

    cash_has = croci_val is not None
    cash_score = linear_score(croci_val, low=0.0, high=25.0, invert=False) if cash_has else 50.0

    # 3. Crescita & Sorprese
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
        growth_has = True
    elif s_rev is not None:
        growth_score = s_rev
        growth_has = True
    else:
        growth_score = 50.0
        growth_has = False

    # 5. POC (già calcolato in Stadio 1)
    poc_score = float(row_s1["Score_POC"])
    dist_poc = float(row_s1["Dist_POC"])

    covered_core = int(val_has) + int(cash_has) + int(growth_has) + 2  # Rischio + POC sempre coperti

    total_score = (
        STANDARD_WEIGHTS_5["Valutazione"] * val_score +
        STANDARD_WEIGHTS_5["Qualità Cassa"] * cash_score +
        STANDARD_WEIGHTS_5["Crescita & Sorprese"] * growth_score +
        STANDARD_WEIGHTS_5["Rischio (Downside)"] * risk_score +
        STANDARD_WEIGHTS_5["Struttura POC"] * poc_score
    )

    days_to_earn = extract_next_earnings_days(cal, ed)
    setup_poc = bool((-10.0 <= dist_poc <= 12.0) and (curr_dd_3y <= -20.0))

    b_px, _ = _normalize_subunit(px_cur)

    return {
        "Ticker": tk,
        "Nome": name,
        "Area": area,
        "Valuta": b_px or px_cur,
        "Settore": sector,
        "Prezzo": round(current_price, 2),
        "Market Cap (Mld)": round(mcap / 1e9, 2) if mcap else None,
        "Score Generale": round(total_score, 1),
        "Copertura": covered_core,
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
    universe_map = fetch_global_universe()
    df_s1 = run_stage_1(universe_map)
    if df_s1.empty:
        raise RuntimeError("Stadio 1 non ha prodotto risultati.")

    df_cands = select_stage2_candidates(df_s1)
    results = []

    for _, row in df_cands.iterrows():
        tk = row["Ticker"]
        try:
            res = analyze_single_stage2(row)
            if res is not None:
                results.append(res)
        except Exception as e:
            print(f"Skip {tk}: {e}")

        if (len(results) % 25) == 0 and len(results) > 0:
            print(f"Stadio 2: completati {len(results)} titoli...")
        time.sleep(0.35)

    df_out = pd.DataFrame(results)
    df_out = df_out.sort_values("Score Generale", ascending=False).reset_index(drop=True)
    df_out.to_csv("radar_market.csv", index=False)
    print(f"Salvataggio completato: radar_market.csv ({len(df_out)} titoli) -> {df_out['Area'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
