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


# --- FUNZIONI DI SCORING E CALCOLO ---
def linear_score(value, low, high, invert=False):
    """Mappa un valore grezzo su scala 0-100 tramite interpolazione lineare con clipping."""
    if value is None or pd.isna(value) or np.isinf(value):
        return 50.0
    if invert:
        score = 100.0 * (high - value) / (high - low)
    else:
        score = 100.0 * (value - low) / (high - low)
    return float(np.clip(score, 0.0, 100.0))


def extract_close_prices(raw_df, tickers):
    """Gestisce in modo sicuro il formato colonne di yfinance (MultiIndex o piatto)."""
    if raw_df.empty:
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
    return close.dropna(how="all")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_bundle(ticker_symbol, portfolio_tickers):
    t = yf.Ticker(ticker_symbol)
    info = t.info or {}
    if not info or ("regularMarketPrice" not in info and "currentPrice" not in info and "previousClose" not in info):
        return None

    all_tickers = list(dict.fromkeys([ticker_symbol] + portfolio_tickers))
    raw_prices = yf.download(all_tickers, period="3y", auto_adjust=True, progress=False)
    prices = extract_close_prices(raw_prices, all_tickers)

    try:
        cf = t.cashflow
        bs = t.balance_sheet
    except Exception:
        cf, bs = pd.DataFrame(), pd.DataFrame()

    try:
        ed = t.earnings_dates
    except Exception:
        ed = pd.DataFrame()

    return {
        "info": info,
        "prices": prices,
        "cashflow": cf,
        "balance_sheet": bs,
        "earnings_dates": ed
    }


def compute_croci(info, cf, bs):
    """Calcola CROCI = Free Cash Flow / Capitale Investito. Fallback su ROE per finanziari."""
    sector = info.get("sector", "")
    if sector == "Financial Services":
        roe = info.get("returnOnEquity")
        return (roe * 100.0 if roe is not None else None), "ROE (Settore Finanziario)"

    fcf = None
    if cf is not None and not cf.empty:
        for key in ["Free Cash Flow", "FreeCashFlow"]:
            if key in cf.index and not cf.loc[key].dropna().empty:
                fcf = cf.loc[key].dropna().iloc[0]
                break
        if fcf is None and "Operating Cash Flow" in cf.index and "Capital Expenditure" in cf.index:
            ocf_s = cf.loc["Operating Cash Flow"].dropna()
            capex_s = cf.loc["Capital Expenditure"].dropna()
            if not ocf_s.empty and not capex_s.empty:
                fcf = ocf_s.iloc[0] + capex_s.iloc[0]

    if fcf is None:
        fcf = info.get("freeCashflow")

    ic = None
    if bs is not None and not bs.empty:
        if "Invested Capital" in bs.index and not bs.loc["Invested Capital"].dropna().empty:
            ic = bs.loc["Invested Capital"].dropna().iloc[0]
        else:
            debt = bs.loc["Total Debt"].dropna().iloc[0] if "Total Debt" in bs.index and not bs.loc["Total Debt"].dropna().empty else 0.0
            equity = bs.loc["Stockholders Equity"].dropna().iloc[0] if "Stockholders Equity" in bs.index and not bs.loc["Stockholders Equity"].dropna().empty else 0.0
            cash = bs.loc["Cash And Cash Equivalents"].dropna().iloc[0] if "Cash And Cash Equivalents" in bs.index and not bs.loc["Cash And Cash Equivalents"].dropna().empty else 0.0
            if (debt + equity - cash) > 0:
                ic = debt + equity - cash

    if fcf is not None and ic is not None and ic > 0:
        return (fcf / ic) * 100.0, "CROCI (FCF / Invested Capital)"

    roe = info.get("returnOnEquity")
    return (roe * 100.0 if roe is not None else None), "ROE (Fallback)"


def compute_scorecard(ticker, portfolio_tickers, bundle, mar_annual):
    info = bundle["info"]
    prices = bundle["prices"]
    cf = bundle["cashflow"]
    bs = bundle["balance_sheet"]
    ed = bundle["earnings_dates"]

    flags = []

    # 1. VALUTAZIONE (con sanity check tra Forward P/E e Trailing P/E)
    f_pe = info.get("forwardPE")
    t_pe = info.get("trailingPE")
    pe_used = None
    val_display = "N/A o Utili negativi"

    if f_pe is not None and f_pe > 0 and t_pe is not None and t_pe > 0:
        ratio = f_pe / t_pe
        if ratio < 0.40 or ratio > 2.50:
            pe_used = t_pe
            val_display = f"Trailing {t_pe:.1f}x (Fwd {f_pe:.1f}x scartato)"
            flags.append(
                f"Anomalia Yahoo Finance: Forward P/E ({f_pe:.1f}x) diverge troppo dal Trailing P/E ({t_pe:.1f}x). Applicato il Trailing P/E."
            )
        else:
            pe_used = f_pe
            val_display = f"Fwd {f_pe:.1f}x | Trail {t_pe:.1f}x"
    elif f_pe is not None and f_pe > 0:
        pe_used = f_pe
        val_display = f"Fwd {f_pe:.1f}x"
    elif t_pe is not None and t_pe > 0:
        pe_used = t_pe
        val_display = f"Trailing {t_pe:.1f}x"

    if pe_used is None:
        val_score = 15.0
        flags.append("Utili negativi o assenti: penalizzazione applicata sul pilastro Valutazione.")
    else:
        val_score = linear_score(pe_used, low=10.0, high=45.0, invert=True)

    # 2. QUALITA' DELLA CASSA (CROCI)
    croci_val, croci_label = compute_croci(info, cf, bs)
    if croci_val is None:
        cash_score = 50.0
        cash_display = "N/A"
        flags.append("Dati di cassa incompleti: assegnato punteggio neutro (50).")
    else:
        cash_score = linear_score(croci_val, low=0.0, high=25.0, invert=False)
        cash_display = f"{croci_val:.1f}% ({croci_label})"

    # 3. ASPETTATIVE DI CRESCITA (Revenue Growth + Earnings Surprise)
    rev_growth = info.get("revenueGrowth")
    rev_pct = rev_growth * 100.0 if rev_growth is not None else None

    avg_surprise = None
    if ed is not None and not ed.empty and "Surprise(%)" in ed.columns:
        valid_surp = ed["Surprise(%)"].dropna().head(4)
        if not valid_surp.empty:
            avg_surprise = float(valid_surp.mean())

    s_rev = linear_score(rev_pct, low=-5.0, high=30.0) if rev_pct is not None else None
    s_surp = linear_score(avg_surprise, low=-10.0, high=15.0) if avg_surprise is not None else None

    if s_rev is not None and s_surp is not None:
        growth_score = 0.6 * s_rev + 0.4 * s_surp
        growth_display = f"Ricavi {rev_pct:+.1f}% | Surprise {avg_surprise:+.1f}%"
    elif s_rev is not None:
        growth_score = s_rev
        growth_display = f"Ricavi {rev_pct:+.1f}% (Surprise N/D)"
    else:
        growth_score = 50.0
        growth_display = "N/A"

    # SERIE PREZZI TARGET
    if ticker not in prices.columns or prices[ticker].dropna().shape[0] < 60:
        return None
    s_price = prices[ticker].dropna()
    rets = s_price.pct_change().dropna()

    # 4. RISCHIO DI RIBASSO (Sortino Ratio 3Y)
    mar_daily = (1.0 + mar_annual) ** (1.0 / 252.0) - 1.0
    ann_ret = (1.0 + rets.mean()) ** 252 - 1.0
    downside_diff = np.minimum(0.0, rets - mar_daily)
    downside_dev = np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(252)
    sortino = (ann_ret - mar_annual) / downside_dev if downside_dev > 0 else 0.0

    cum = (1.0 + rets).cumprod()
    max_dd = float((cum / cum.cummax() - 1.0).min() * 100.0)

    risk_score = linear_score(sortino, low=0.0, high=2.2, invert=False)
    risk_display = f"Sortino {sortino:.2f} | MaxDD {max_dd:.1f}%"
    if max_dd < -40.0:
        flags.append(f"Drawdown storico severo ({max_dd:.1f}% negli ultimi 3 anni): valutare size ridotta.")

    # 5. TREND & MOMENTUM (12-1M Momentum + Distanza SMA200)
    if len(s_price) >= 252:
        mom_12_1 = (s_price.iloc[-21] / s_price.iloc[-252] - 1.0) * 100.0
    else:
        mom_12_1 = (s_price.iloc[-1] / s_price.iloc[0] - 1.0) * 100.0

    sma200 = s_price.rolling(200).mean().iloc[-1] if len(s_price) >= 200 else s_price.mean()
    dist_sma = (s_price.iloc[-1] / sma200 - 1.0) * 100.0

    s_mom = linear_score(mom_12_1, low=-15.0, high=50.0)
    s_sma = linear_score(dist_sma, low=-15.0, high=25.0)
    trend_score = 0.7 * s_mom + 0.3 * s_sma
    trend_display = f"Mom 12-1M {mom_12_1:+.1f}% | vs SMA200 {dist_sma:+.1f}%"
    if dist_sma < 0:
        flags.append("Prezzo sotto la media mobile a 200 giorni: trend primario debole.")

    # 6. PORTFOLIO FIT (Correlazione media + Downside Correlation)
    valid_port = [p for p in portfolio_tickers if p in prices.columns and p != ticker]
    corr_matrix = None
    if valid_port:
        port_rets = prices[[ticker] + valid_port].pct_change().dropna()
        corr_matrix = port_rets.corr()
        avg_corr = float(corr_matrix.loc[ticker, valid_port].mean())

        ew_port = port_rets[valid_port].mean(axis=1)
        down_days = port_rets[ew_port < 0]
        if len(down_days) > 20:
            down_corr = float(down_days.corr().loc[ticker, valid_port].mean())
        else:
            down_corr = avg_corr

        blended_corr = 0.4 * avg_corr + 0.6 * down_corr
        fit_score = linear_score(blended_corr, low=0.10, high=0.85, invert=True)
        fit_display = f"Corr {avg_corr:.2f} | Downside {down_corr:.2f}"
        if down_corr > 0.75:
            flags.append(f"Alta correlazione nei ribassi ({down_corr:.2f}): rischio di crollo simultaneo col portafoglio.")
    else:
        fit_score = None
        fit_display = "Escluso (nessun portafoglio)"

    pillars = {
        "Valutazione": {"score": val_score, "detail": val_display},
        "Qualità Cassa": {"score": cash_score, "detail": cash_display},
        "Crescita & Stime": {"score": growth_score, "detail": growth_display},
        "Rischio (Sortino)": {"score": risk_score, "detail": risk_display},
        "Trend (Momentum)": {"score": trend_score, "detail": trend_display},
        "Portfolio Fit": {"score": fit_score, "detail": fit_display},
    }

    return {
        "pillars": pillars,
        "flags": flags,
        "cum_returns": cum,
        "drawdown": (cum / cum.cummax() - 1.0) * 100.0,
        "corr_matrix": corr_matrix,
        "name": info.get("shortName", ticker),
        "sector": info.get("sector", "N/A"),
        "currency": info.get("currency", ""),
        "price": info.get("currentPrice") or info.get("regularMarketPrice") or float(s_price.iloc[-1])
    }


# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Parametri Modello")
    ticker_input = st.text_input("Ticker da analizzare", value="NVDA", help="Es. NVDA, MSFT, ASML.AS, RACE.MI").strip().upper()
    portfolio_input = st.text_input(
        "Il tuo portafoglio attuale (separati da virgola)",
        value="",
        placeholder="Es. MSFT, JPM, XOM, LLY",
        help="Se vuoto, Portfolio Fit viene escluso (peso 0%) e gli altri 5 pilastri vengono rinormalizzati."
    )
    mar_input = st.slider("Tasso soglia Sortino (MAR %)", 0.0, 6.0, 2.0, 0.5) / 100.0

    st.divider()
    st.subheader("Pesi dei 6 Pilastri")
    st.caption("I pesi dei pilastri attivi vengono normalizzati al 100%.")
    w_val = st.slider("1. Valutazione (P/E)", 0, 40, 15)
    w_cash = st.slider("2. Qualità Cassa (CROCI)", 0, 40, 20)
    w_grow = st.slider("3. Crescita & Sorprese", 0, 40, 15)
    w_risk = st.slider("4. Rischio (Sortino)", 0, 40, 15)
    w_mom = st.slider("5. Trend (Momentum)", 0, 40, 20)
    w_fit = st.slider("6. Portfolio Fit", 0, 40, 15)

    raw_weights = {
        "Valutazione": w_val,
        "Qualità Cassa": w_cash,
        "Crescita & Stime": w_grow,
        "Rischio (Sortino)": w_risk,
        "Trend (Momentum)": w_mom,
        "Portfolio Fit": w_fit,
    }

    st.button("Analizza Titolo", type="primary", use_container_width=True)

# --- CORPO PRINCIPALE ---
st.title("📊 Systematic Equity Scorecard")
st.caption("Framework quantitativo a 6 pilastri su dati reali Yahoo Finance.")

port_list = [p.strip().upper() for p in portfolio_input.split(",") if p.strip()]

with st.spinner(f"Scaricamento dati e bilanci per {ticker_input}..."):
    bundle = fetch_stock_bundle(ticker_input, port_list)

if bundle is None:
    st.error(f"Impossibile trovare dati validi per il ticker **{ticker_input}**. Verifica il suffisso di borsa (es. `.MI`, `.AS`).")
    st.stop()

res = compute_scorecard(ticker_input, port_list, bundle, mar_input)
if res is None:
    st.error("Serie storica insufficiente (servono almeno 60 sedute di borsa).")
    st.stop()

# Calcolo pesi effettivi (Portfolio Fit a 0% se nessun portafoglio valido)
has_portfolio = res["corr_matrix"] is not None
active_raw = raw_weights.copy()
if not has_portfolio:
    active_raw["Portfolio Fit"] = 0

total_w = sum(active_raw.values()) or 1
active_weights = {k: v / total_w for k, v in active_raw.items()}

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

# --- HEADER RISULTATI ---
c1, c2 = st.columns([1.2, 2.2], gap="large")

with c1:
    st.markdown(f"""
    <div class="score-card">
        <div class="muted">{res['name']} ({ticker_input}) · {res['sector']}</div>
        <div class="score-value" style="color: {color};">{final_score:.1f}<span style="font-size:1.3rem; color:#8B949E;">/100</span></div>
        <div class="verdict-badge" style="background-color:{color}22; color:{color}; border: 1px solid {color};">{verdict}</div>
        <div class="muted" style="margin-top:0.9rem;">Prezzo attuale: <b>{res['price']:.2f} {res['currency']}</b></div>
        <div class="muted" style="margin-top:0.3rem;">Position Sizing suggerito: <b>{sizing}</b></div>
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
    # Grafico Radar (solo pilastri con score valido)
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

# --- DETTAGLIO DEI 6 PILASTRI ---
st.subheader("Dettaglio dei 6 Pilastri")
cols = st.columns(3)
for idx, (k, v) in enumerate(res["pillars"].items()):
    with cols[idx % 3]:
        s = v["score"]
        w_pct = active_weights[k] * 100.0
        if s is None:
            score_txt = "N/A"
            bar_color = "#484F58"
            bar_width = 0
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

# --- GRAFICI DI RISCHIO E CORRELAZIONE ---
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
        st.info("Inserisci almeno un ticker diverso nel portafoglio a sinistra per attivare il pilastro Portfolio Fit.")
