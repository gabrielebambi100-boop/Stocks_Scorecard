import io
import time
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==========================================
# PARAMETRI CONFIGURABILI
# ==========================================
USE_SP500 = False            # False = 110 leader settoriali (~2 min) | True = S&P 500 (~6 min)
START_DATE = "2008-01-01"    # Warm-up 5Y (2008-2012) -> Test effettivo dal 2013 in poi
END_DATE = "2026-12-31"
SPLIT_DATE = "2020-01-01"    # Divide il campione in Periodo 1 (2013-2019) e Periodo 2 (2020-2025)

DD_THRESHOLD = -0.20         # Drawdown 3Y minimo (-20%)
POC_WINDOW_WKS = 260         # Finestra rolling POC: 5 anni (260 settimane)
POC_BINS = 50                # Fasce di prezzo Volume Profile
CLUSTER_BAND = 0.10          # Banda cluster POC e SMA40W (-10% / +10%)
COOLDOWN_WKS = 26            # Settimane di pausa per ticker dopo un segnale
COST_RT = 0.0020             # Costi transazione andata/ritorno (20 bps)
MIN_WEEKLY_DVOL = 5_000_000  # Liquidità minima: 5M$/settimana (point-in-time)
MIN_PRICE = 2.0              # Esclude penny stock

HORIZONS = {"3M": 13, "6M": 26, "12M": 52}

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


# ==========================================
# UNIVERSO E DOWNLOAD DATI
# ==========================================
def get_universe():
    if not USE_SP500:
        return sorted(set(US_LEADERS))
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=20)
        tbl = pd.read_html(io.StringIO(r.text))[0]
        tickers = [str(s).replace(".", "-").strip().upper() for s in tbl["Symbol"].dropna()]
        return sorted(set(tickers))
    except Exception as e:
        print(f"Avviso Wikipedia S&P 500 ({e}): uso i 110 leader.")
        return sorted(set(US_LEADERS))


def download_weekly_data(tickers):
    print(f"Download dati settimanali ({START_DATE} -> {END_DATE}) per {len(tickers)} titoli + SPY...")
    all_tks = sorted(set(tickers + ["SPY"]))
    data_map = {}
    batch_size = 80

    for i in range(0, len(all_tks), batch_size):
        batch = all_tks[i : i + batch_size]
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
        if raw is None or raw.empty:
            continue

        for tk in batch:
            try:
                df = raw[tk].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
                req_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
                if not all(c in df.columns for c in req_cols):
                    continue
                df = df[req_cols].dropna()
                df = df[(df["Close"] > 0) & (df["Open"] > 0) & (df["Volume"] > 0)]
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                if len(df) >= POC_WINDOW_WKS + 60:
                    data_map[tk] = df
            except Exception:
                continue
        time.sleep(0.4)

    print(f"Serie storiche valide scaricate: {len(data_map) - (1 if 'SPY' in data_map else 0)} titoli.")
    return data_map


# ==========================================
# CALCOLO POC POINT-IN-TIME (SOLO FINESTRA PASSATA)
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
# MOTORE EVENT STUDY
# ==========================================
def run_event_study(data_map):
    if "SPY" not in data_map:
        raise RuntimeError("Benchmark SPY non scaricato.")
    spy_df = data_map["SPY"]
    spy_adj_factor = spy_df["Adj Close"] / spy_df["Close"]
    spy_open_tr = spy_df["Open"] * spy_adj_factor
    spy_close_tr = spy_df["Adj Close"]

    variants = ["A0", "B0", "A1", "B1", "C1"]
    events = []

    tickers = [t for t in data_map.keys() if t != "SPY"]
    for tk in tickers:
        df = data_map[tk]
        n = len(df)
        dates = df.index

        # Allineamento benchmark sulle date del titolo
        spy_ent = spy_open_tr.reindex(dates).ffill().values
        spy_ext = spy_close_tr.reindex(dates).ffill().values

        opens = df["Open"].values
        highs = df["High"].values
        lows = df["Low"].values
        closes = df["Close"].values
        adj_closes = df["Adj Close"].values
        vols = df["Volume"].values

        adj_factor = adj_closes / closes
        open_tr = opens * adj_factor
        low_tr = lows * adj_factor

        # Indicatori rolling (strictly point-in-time)
        s_close = pd.Series(closes)
        roll_max_3y = s_close.rolling(156, min_periods=104).max().values
        dd_3y = closes / roll_max_3y - 1.0
        sma30 = s_close.rolling(30).mean().values
        sma40 = s_close.rolling(40).mean().values
        med_dvol = pd.Series(closes * vols).rolling(26).median().values

        last_sig = {v: -999 for v in variants}

        # Loop fino a n - 54 per avere almeno 52 settimane di forward return dopo ingresso a t+1
        for t in range(POC_WINDOW_WKS, n - 54):
            if np.isnan(dd_3y[t]) or np.isnan(sma40[t]) or np.isnan(med_dvol[t]):
                continue
            if dd_3y[t] > DD_THRESHOLD:
                continue
            if closes[t] < MIN_PRICE or med_dvol[t] < MIN_WEEKLY_DVOL:
                continue

            # Trigger: recupero della SMA 30 settimane (crossover al rialzo)
            trigger = (closes[t] > sma30[t]) and (closes[t - 1] <= sma30[t - 1])

            # Controllo SMA 40W (proxy 200 giorni)
            dist_sma40 = (closes[t] - sma40[t]) / sma40[t]
            in_sma40_band = (-CLUSTER_BAND <= dist_sma40 <= CLUSTER_BAND)

            # Calcola il POC solo se almeno una variante con POC è fuori cooldown
            need_poc = (t - last_sig["B0"] >= COOLDOWN_WKS) or (trigger and (t - last_sig["B1"] >= COOLDOWN_WKS))
            in_poc_cluster = False
            if need_poc:
                poc_p = compute_poc_pit(
                    highs[t - POC_WINDOW_WKS + 1 : t + 1],
                    lows[t - POC_WINDOW_WKS + 1 : t + 1],
                    closes[t - POC_WINDOW_WKS + 1 : t + 1],
                    vols[t - POC_WINDOW_WKS + 1 : t + 1],
                )
                if poc_p is not None and poc_p > 0:
                    dist_poc = (closes[t] - poc_p) / poc_p
                    in_poc_cluster = (-CLUSTER_BAND <= dist_poc <= CLUSTER_BAND)

            # Verifica accensione delle 5 varianti
            fired = []
            if t - last_sig["A0"] >= COOLDOWN_WKS:
                fired.append("A0")
            if in_poc_cluster and (t - last_sig["B0"] >= COOLDOWN_WKS):
                fired.append("B0")
            if trigger and (t - last_sig["A1"] >= COOLDOWN_WKS):
                fired.append("A1")
            if trigger and in_poc_cluster and (t - last_sig["B1"] >= COOLDOWN_WKS):
                fired.append("B1")
            if trigger and in_sma40_band and (t - last_sig["C1"] >= COOLDOWN_WKS):
                fired.append("C1")

            if not fired:
                continue

            # Ingresso a t+1 Open (Total Return)
            ent_idx = t + 1
            entry_p = open_tr[ent_idx]
            spy_entry = spy_ent[ent_idx]
            if entry_p <= 0 or spy_entry <= 0 or np.isnan(spy_entry):
                continue

            # Rendimenti netti ed excess return a 3M, 6M, 12M
            rec_base = {
                "Ticker": tk,
                "Date": dates[t],
                "Month": dates[t].strftime("%Y-%m"),
                "Period": "2013-2019" if dates[t] < pd.Timestamp(SPLIT_DATE) else "2020-2025",
                "DD_3Y": dd_3y[t] * 100.0,
            }

            for lbl, h in HORIZONS.items():
                exit_idx = ent_idx + h
                stk_ret = (adj_closes[exit_idx] / entry_p - 1.0) - COST_RT
                spy_ret = spy_ext[exit_idx] / spy_entry - 1.0
                rec_base[f"Ret_{lbl}"] = stk_ret * 100.0
                rec_base[f"ExRet_{lbl}"] = (stk_ret - spy_ret) * 100.0

            # Max Adverse Excursion (peggior drawdown nei 6 mesi successivi all'ingresso)
            min_low_6m = float(np.min(low_tr[ent_idx : ent_idx + 26]))
            rec_base["MAE_6M"] = min(0.0, (min_low_6m / entry_p - 1.0) * 100.0)

            for v in fired:
                last_sig[v] = t
                row = rec_base.copy()
                row["Variant"] = v
                events.append(row)

    return pd.DataFrame(events)


# ==========================================
# STATISTICHE CLUSTERIZZATE PER MESE & REPORT
# ==========================================
def monthly_tstat(df_sub, col):
    """Calcola media e t-stat aggregando prima per mese di segnale (corregge il clustering temporale)."""
    m_means = df_sub.groupby("Month")[col].mean().dropna()
    if len(m_means) < 5:
        return np.nan
    se = m_means.std(ddof=1) / np.sqrt(len(m_means))
    return float(m_means.mean() / se) if se > 0 else np.nan


def summarize_table(df, title):
    order = ["A0", "B0", "A1", "B1", "C1"]
    desc = {
        "A0": "Solo Drawdown <= -20%",
        "B0": "Drawdown + Cluster POC",
        "A1": "Drawdown + Trigger SMA30W",
        "B1": "Drawdown + POC + Trigger",
        "C1": "Drawdown + SMA40W + Trigger",
    }
    rows = []
    for v in order:
        sub = df[df["Variant"] == v]
        if sub.empty:
            continue
        wins = sub[sub["ExRet_6M"] > 0]["ExRet_6M"]
        losses = sub[sub["ExRet_6M"] <= 0]["ExRet_6M"]
        payoff = (wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and losses.mean() != 0) else np.nan

        rows.append({
            "Var": v,
            "Regola": desc[v],
            "N_Trade": len(sub),
            "ExRet_3M%": round(sub["ExRet_3M"].mean(), 2),
            "ExRet_6M%": round(sub["ExRet_6M"].mean(), 2),
            "tStat_6M": round(monthly_tstat(sub, "ExRet_6M"), 2),
            "ExRet_12M%": round(sub["ExRet_12M"].mean(), 2),
            "WinRate_6M%": round((sub["ExRet_6M"] > 0).mean() * 100.0, 1),
            "Payoff_6M": round(payoff, 2) if pd.notna(payoff) else np.nan,
            "MAE_Med%": round(sub["MAE_6M"].median(), 1),
            "MAE_P05%": round(sub["MAE_6M"].quantile(0.05), 1),
        })

    res_df = pd.DataFrame(rows)
    print("\n" + "=" * 115)
    print(f" {title}")
    print("=" * 115)
    print(res_df.to_string(index=False))
    return res_df


def print_verdict(df_full, df_p2):
    print("\n" + "=" * 115)
    print(" VERDETTO TESTA-A-TESTA (B1 vs A1 e B1 vs C1)")
    print("=" * 115)

    for label, sub in [("CAMPIONE INTERO (2013-2025)", df_full), ("OUT-OF-SAMPLE RECENTE (2020-2025)", df_p2)]:
        b1 = sub[sub["Variant"] == "B1"]
        a1 = sub[sub["Variant"] == "A1"]
        c1 = sub[sub["Variant"] == "C1"]
        if b1.empty or a1.empty or c1.empty:
            continue

        d_ex6_a1 = b1["ExRet_6M"].mean() - a1["ExRet_6M"].mean()
        d_ex6_c1 = b1["ExRet_6M"].mean() - c1["ExRet_6M"].mean()
        d_mae_a1 = b1["MAE_6M"].median() - a1["MAE_6M"].median()   # Positivo = B1 perde MENO di A1
        d_p05_a1 = b1["MAE_6M"].quantile(0.05) - a1["MAE_6M"].quantile(0.05)

        print(f"\n[{label}]")
        print(f"  Delta Excess Return 6M  -> B1 vs A1: {d_ex6_a1:+.2f}%  |  B1 vs C1 (SMA200): {d_ex6_c1:+.2f}%")
        print(f"  Delta MAE Mediano 6M    -> B1 vs A1: {d_mae_a1:+.2f}%  |  Coda 5% peggiore:  {d_p05_a1:+.2f}%  (>0 = POC protegge di più)")

    # Criterio decisionale ex-ante su Out-of-Sample 2020-2025
    b1_o = df_p2[df_p2["Variant"] == "B1"]
    a1_o = df_p2[df_p2["Variant"] == "A1"]
    c1_o = df_p2[df_p2["Variant"] == "C1"]
    if not b1_o.empty and not a1_o.empty and not c1_o.empty:
        beats_ret = (b1_o["ExRet_6M"].mean() > a1_o["ExRet_6M"].mean() + 0.5) and (b1_o["ExRet_6M"].mean() > c1_o["ExRet_6M"].mean() + 0.5)
        cuts_mae = (b1_o["MAE_6M"].median() > a1_o["MAE_6M"].median() + 1.0) or (b1_o["MAE_6M"].quantile(0.05) > a1_o["MAE_6M"].quantile(0.05) + 2.0)

        print("\n>>> CONCLUSIONE OPERATIVA EX-ANTE:")
        if beats_ret:
            print("    PROMOSSO: B1 batte sia A1 sia C1 sull'Excess Return out-of-sample. Il POC merita il 20% nello score.")
        elif cuts_mae:
            print("    FILTRO DI RISCHIO: B1 non batte nettamente i rendimenti, ma riduce il drawdown post-ingresso (MAE). Ridurre il peso al 10% o usarlo come flag.")
        else:
            print("    SCARTATO DALLO SCORE: B1 non batte né A1 né la semplice SMA200 (C1). Tenerlo solo come riferimento visivo su TradingView.")

    print("\nNOTA METODOLOGICA: i dati Yahoo Finance soffrono di survivorship bias (mancano i titoli falliti/delistati).")
    print("Usa quindi i rendimenti assoluti con cautela e guarda soprattutto i DIFFERENZIALI (B1 - A1 e B1 - C1).")


def save_chart(df_full):
    order = ["A0", "B0", "A1", "B1", "C1"]
    ex6 = [df_full[df_full["Variant"] == v]["ExRet_6M"].mean() for v in order]
    mae = [df_full[df_full["Variant"] == v]["MAE_6M"].median() for v in order]
    colors = ["#6E7681", "#58A6FF", "#D29922", "#2EA043", "#A371F7"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.patch.set_facecolor("#0D1117")
    for ax in axes:
        ax.set_facecolor("#161B22")
        ax.tick_params(colors="#E6EDF3")
        ax.spines["bottom"].set_color("#30363D")
        ax.spines["left"].set_color("#30363D")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].bar(order, ex6, color=colors)
    axes[0].axhline(0, color="#8B949E", linestyle="--", linewidth=1)
    axes[0].set_title("Excess Return Medio 6M vs SPY (%)", color="#E6EDF3", fontweight="bold")

    axes[1].bar(order, mae, color=colors)
    axes[1].axhline(0, color="#8B949E", linestyle="--", linewidth=1)
    axes[1].set_title("MAE Mediano 6M (Peggior Drawdown Post-Ingresso %)", color="#E6EDF3", fontweight="bold")

    plt.tight_layout()
    plt.savefig("backtest_poc_results.png", dpi=150, facecolor=fig.get_facecolor())
    print("\nGrafico salvato in: backtest_poc_results.png")


def main():
    universe = get_universe()
    data_map = download_weekly_data(universe)
    df_events = run_event_study(data_map)

    if df_events.empty:
        print("Nessun segnale generato.")
        return

    df_events.to_csv("backtest_poc_trades.csv", index=False)
    print(f"\nTotale segnali registrati (tutte le varianti): {len(df_events)}")
    print("Dettaglio singolo trade salvato in: backtest_poc_trades.csv")

    df_p1 = df_events[df_events["Period"] == "2013-2019"]
    df_p2 = df_events[df_events["Period"] == "2020-2025"]

    summarize_table(df_events, "RISULTATI COMPLESSIVI (2013-2025)")
    summarize_table(df_p1, "SOTTO-CAMPIONE 1 (2013-2019)")
    summarize_table(df_p2, "SOTTO-CAMPIONE 2 — OUT-OF-SAMPLE (2020-2025)")
    print_verdict(df_events, df_p2)
    save_chart(df_events)


if __name__ == "__main__":
    main()
