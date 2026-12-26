import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import ta
from typing import Optional, Tuple, List, Dict, Any

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Stock Risk AI Agent v2",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CSS ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-title {
        font-size: 2.4rem; font-weight: 700; text-align: center;
        background: linear-gradient(90deg, #1E88E5, #7C4DFF);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title { text-align: center; color: #64748b; margin-bottom: 1.5rem; font-size: 1.05rem; }
    .risk-low { color: #22c55e; font-weight: 700; }
    .risk-med { color: #f59e0b; font-weight: 700; }
    .risk-high { color: #ef4444; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px; padding: 8px 16px; background: #1e293b;
    }
    div[data-testid="stMetricValue"] { font-size: 1.4rem; }
    .insight-box {
        background: #0f172a; border-left: 4px solid #3b82f6;
        padding: 1rem 1.25rem; border-radius: 0 10px 10px 0; margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== HELPERS ====================
@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker: str, period: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """Fetch OHLCV + info. Never return yfinance Ticker (not picklable)."""
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, auto_adjust=True)
        if df is None or df.empty:
            return None, {}
        # info can be heavy / sometimes messy — keep only useful keys
        raw_info = {}
        try:
            raw_info = t.info or {}
        except Exception:
            raw_info = {}
        # Keep only serializable simple values
        safe_keys = [
            "longName", "shortName", "symbol", "exchange", "currency", "sector", "industry",
            "website", "longBusinessSummary",
            "currentPrice", "regularMarketPrice", "previousClose",
            "marketCap", "trailingPE", "forwardPE", "pegRatio", "priceToBook",
            "trailingEps", "profitMargins", "returnOnEquity", "revenueGrowth", "earningsGrowth",
            "debtToEquity", "dividendYield",
            "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
        ]
        info = {}
        for k in safe_keys:
            v = raw_info.get(k)
            if v is None:
                continue
            # only keep basic types
            if isinstance(v, (str, int, float, bool)):
                info[k] = v
            elif isinstance(v, (np.integer, np.floating)):
                info[k] = float(v)
        return df, info
    except Exception:
        return None, {}

def safe_get(d: dict, key: str, default=None):
    try:
        v = d.get(key, default)
        return v if v is not None else default
    except Exception:
        return default

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    df["SMA_20"] = ta.trend.sma_indicator(close, 20)
    df["SMA_50"] = ta.trend.sma_indicator(close, 50)
    df["SMA_200"] = ta.trend.sma_indicator(close, 200)
    df["EMA_12"] = ta.trend.ema_indicator(close, 12)
    df["EMA_26"] = ta.trend.ema_indicator(close, 26)

    df["RSI"] = ta.momentum.rsi(close, 14)
    df["Stoch_K"] = ta.momentum.stoch(high, low, close, 14)
    df["Stoch_D"] = ta.momentum.stoch_signal(high, low, close, 14)

    df["MACD"] = ta.trend.macd_diff(close)
    df["MACD_signal"] = ta.trend.macd_signal(close)
    df["MACD_hist"] = ta.trend.macd_diff(close)

    df["BB_upper"] = ta.volatility.bollinger_hband(close)
    df["BB_mid"] = ta.volatility.bollinger_mavg(close)
    df["BB_lower"] = ta.volatility.bollinger_lband(close)
    df["ATR"] = ta.volatility.average_true_range(high, low, close, 14)

    df["OBV"] = ta.volume.on_balance_volume(close, volume)
    return df

def calc_risk(df: pd.DataFrame, market_df: Optional[pd.DataFrame] = None) -> dict:
    if df is None or len(df) < 30:
        return {}

    returns = df["Close"].pct_change().dropna()
    if returns.empty:
        return {}

    vol = float(returns.std() * np.sqrt(252) * 100)
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = float(dd.min() * 100)

    var_95 = float(np.percentile(returns, 5) * 100)
    var_99 = float(np.percentile(returns, 1) * 100)
    cvar_95 = float(returns[returns <= np.percentile(returns, 5)].mean() * 100)

    rf_daily = 0.05 / 252
    excess = returns - rf_daily
    sharpe = float((excess.mean() / returns.std()) * np.sqrt(252)) if returns.std() > 0 else 0.0

    downside = returns[returns < 0]
    sortino = float((excess.mean() / downside.std()) * np.sqrt(252)) if len(downside) > 0 and downside.std() > 0 else 0.0

    calmar = float((returns.mean() * 252 * 100) / abs(max_dd)) if max_dd != 0 else 0.0

    beta = alpha = None
    if market_df is not None and len(market_df) > 30:
        mret = market_df["Close"].pct_change().dropna()
        aligned = pd.concat([returns, mret], axis=1, join="inner").dropna()
        if len(aligned) > 30:
            cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
            var_m = aligned.iloc[:, 1].var()
            if var_m > 0:
                beta = float(cov / var_m)
                alpha = float((returns.mean() - beta * mret.mean()) * 252 * 100)

    score = 0.0
    score += min(40.0, vol / 60 * 40)
    score += min(25.0, abs(max_dd) / 60 * 25)
    score += min(20.0, abs(var_95) / 6 * 20)
    if beta is not None:
        score += min(15.0, abs(beta - 1) * 15)
    else:
        score += 7.0
    risk_score = round(min(100.0, max(0.0, score)), 1)

    return {
        "volatility": round(vol, 2),
        "max_drawdown": round(max_dd, 2),
        "var_95": round(var_95, 2),
        "var_99": round(var_99, 2),
        "cvar_95": round(cvar_95, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "beta": round(beta, 2) if beta is not None else None,
        "alpha": round(alpha, 2) if alpha is not None else None,
        "risk_score": risk_score,
        "avg_daily_ret": round(float(returns.mean() * 100), 3),
        "positive_days": round(float((returns > 0).mean() * 100), 1),
        "skew": round(float(returns.skew()), 2),
        "kurtosis": round(float(returns.kurtosis()), 2),
        "underwater": dd,
    }

def technical_score(df: pd.DataFrame) -> Tuple[int, List[str]]:
    signals = []
    score = 50
    if df is None or len(df) < 50:
        return 50, ["Data kurang"]

    last = df.iloc[-1]
    prev = df.iloc[-2]

    sma200 = last.get("SMA_200", last["SMA_50"])
    if last["SMA_20"] > last["SMA_50"] > sma200:
        score += 15
        signals.append("✅ Tren naik kuat (SMA 20 > 50 > 200)")
    elif last["SMA_20"] < last["SMA_50"]:
        score -= 12
        signals.append("⚠️ Tren turun (SMA 20 < 50)")

    rsi = last["RSI"]
    if pd.isna(rsi):
        pass
    elif 40 <= rsi <= 60:
        score += 8
        signals.append(f"RSI netral ({rsi:.1f})")
    elif rsi > 70:
        score -= 10
        signals.append(f"🔴 Overbought RSI {rsi:.1f}")
    elif rsi < 30:
        score += 5
        signals.append(f"🟢 Oversold RSI {rsi:.1f} (potensi rebound)")

    if not pd.isna(last["MACD"]):
        if last["MACD"] > 0 and last["MACD"] > prev["MACD"]:
            score += 8
            signals.append("MACD positif & menguat")
        elif last["MACD"] < 0:
            score -= 6
            signals.append("MACD negatif")

    if not pd.isna(last.get("BB_upper")):
        if last["Close"] > last["BB_upper"]:
            score -= 5
            signals.append("Harga di atas Bollinger atas")
        elif last["Close"] < last["BB_lower"]:
            score += 5
            signals.append("Harga di bawah Bollinger bawah")

    if not pd.isna(last.get("Stoch_K")):
        if last["Stoch_K"] < 20:
            signals.append("Stochastic oversold")
            score += 4
        elif last["Stoch_K"] > 80:
            signals.append("Stochastic overbought")
            score -= 4

    return max(0, min(100, score)), signals

def fundamental_score(info: dict) -> Tuple[int, List[str]]:
    score = 50
    notes = []
    if not info:
        return 50, ["Data fundamental terbatas"]

    pe = safe_get(info, "trailingPE")
    if isinstance(pe, (int, float)):
        if 0 < pe < 15:
            score += 12
            notes.append(f"PE menarik ({pe:.1f})")
        elif pe > 40:
            score -= 10
            notes.append(f"PE tinggi ({pe:.1f})")

    peg = safe_get(info, "pegRatio")
    if isinstance(peg, (int, float)) and 0 < peg < 1.2:
        score += 8
        notes.append(f"PEG bagus ({peg:.2f})")

    roe = safe_get(info, "returnOnEquity")
    if isinstance(roe, (int, float)):
        if roe > 0.15:
            score += 10
            notes.append(f"ROE kuat ({roe*100:.1f}%)")
        elif roe < 0:
            score -= 12
            notes.append("ROE negatif")

    de = safe_get(info, "debtToEquity")
    if isinstance(de, (int, float)):
        if de < 50:
            score += 6
            notes.append("Debt/Equity rendah")
        elif de > 150:
            score -= 8
            notes.append("Debt/Equity tinggi")

    margin = safe_get(info, "profitMargins")
    if isinstance(margin, (int, float)) and margin > 0.15:
        score += 6
        notes.append(f"Profit margin sehat ({margin*100:.1f}%)")

    return max(0, min(100, score)), notes

def overall_score(tech: int, fund: int, risk_score: float) -> int:
    risk_component = 100 - risk_score
    return int(round(0.35 * tech + 0.30 * fund + 0.35 * risk_component))

def risk_label(score: float) -> Tuple[str, str]:
    if score < 30:
        return "RENDAH", "risk-low"
    if score < 60:
        return "SEDANG", "risk-med"
    return "TINGGI", "risk-high"

def generate_insight(ticker, info, risk, tech_score, tech_signals, fund_score, fund_notes, overall):
    lines = []
    name = safe_get(info, "longName") or safe_get(info, "shortName") or ticker
    price = safe_get(info, "currentPrice") or safe_get(info, "regularMarketPrice")

    lines.append(f"### 📌 Ringkasan {name} ({ticker})")
    if isinstance(price, (int, float)):
        lines.append(f"Harga terakhir: **${price:,.2f}**")

    rlabel, rclass = risk_label(risk.get("risk_score", 50))
    lines.append(f"**Tingkat Risiko:** <span class='{rclass}'>{rlabel}</span> (Score {risk.get('risk_score', 'N/A')}/100)")
    lines.append(f"**Skor Keseluruhan:** **{overall}/100** (Teknis {tech_score} • Fundamental {fund_score} • Risiko terbalik)")

    lines.append("\n#### 🔍 Insight Utama")
    lines.append(f"- Volatilitas annualized **{risk.get('volatility', 0)}%**")
    lines.append(f"- Maximum Drawdown historis **{risk.get('max_drawdown', 0)}%**")
    lines.append(f"- VaR 95% harian **{risk.get('var_95', 0)}%** | CVaR **{risk.get('cvar_95', 0)}%**")
    if risk.get("beta") is not None:
        lines.append(f"- Beta vs pasar: **{risk['beta']}** | Alpha: **{risk.get('alpha', 0)}%**")
    lines.append(f"- Sharpe: **{risk.get('sharpe', 0)}** | Sortino: **{risk.get('sortino', 0)}** | Calmar: **{risk.get('calmar', 0)}**")

    if tech_signals:
        lines.append("\n#### 📊 Sinyal Teknis")
        for s in tech_signals[:6]:
            lines.append(f"- {s}")

    if fund_notes:
        lines.append("\n#### 🏦 Fundamental")
        for n in fund_notes[:5]:
            lines.append(f"- {n}")

    lines.append("\n---")
    lines.append("*Analisis otomatis berbasis data historis. Bukan rekomendasi investasi. Lakukan riset mandiri.*")
    return "\n".join(lines)

def plot_main_chart(df: pd.DataFrame, ticker: str):
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.45, 0.18, 0.18, 0.19],
        subplot_titles=("Harga + MA + Bollinger", "Volume", "MACD", "RSI + Stochastic")
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing_line_color="#22c55e", decreasing_line_color="#ef4444"
    ), row=1, col=1)

    for col, color, name in [
        ("SMA_20", "#f59e0b", "SMA 20"),
        ("SMA_50", "#3b82f6", "SMA 50"),
        ("SMA_200", "#a855f7", "SMA 200"),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name,
                                    line=dict(color=color, width=1.2)), row=1, col=1)

    if "BB_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
                                 line=dict(color="#94a3b8", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB Lower",
                                 line=dict(color="#94a3b8", width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(148,163,184,0.08)"), row=1, col=1)

    colors = ["#ef4444" if c < o else "#22c55e" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=colors, opacity=0.7), row=2, col=1)

    if "MACD" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                                 line=dict(color="#3b82f6", width=1.5)), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal",
                                 line=dict(color="#f59e0b", width=1)), row=3, col=1)
        colors_macd = ["#22c55e" if v >= 0 else "#ef4444" for v in df["MACD_hist"]]
        fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="Hist",
                             marker_color=colors_macd, opacity=0.6), row=3, col=1)

    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                 line=dict(color="#a855f7", width=1.5)), row=4, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=4, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", row=4, col=1)
    if "Stoch_K" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["Stoch_K"], name="Stoch %K",
                                 line=dict(color="#06b6d4", width=1)), row=4, col=1)

    fig.update_layout(
        height=820, template="plotly_dark",
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=40, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(gridcolor="#1e293b")
    fig.update_xaxes(gridcolor="#1e293b")
    return fig

def plot_underwater(dd: pd.Series):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd * 100, fill="tozeroy",
        line=dict(color="#ef4444", width=1.5),
        fillcolor="rgba(239,68,68,0.25)", name="Drawdown %"
    ))
    fig.update_layout(
        title="Underwater Chart (Drawdown)",
        height=280, template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title="Drawdown %"
    )
    return fig

def plot_returns_dist(returns: pd.Series):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=returns * 100, nbinsx=50, name="Daily Return %",
                               marker_color="#3b82f6", opacity=0.8))
    fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(
        title="Distribusi Return Harian", height=280,
        template="plotly_dark", margin=dict(l=40, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Return %", yaxis_title="Frekuensi"
    )
    return fig

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    mode = st.radio("Mode", ["Single Ticker", "Multi Ticker (Bandingkan)"], horizontal=True)

    if mode == "Single Ticker":
        ticker_input = st.text_input("Ticker", value="AAPL",
                                    help="Contoh: AAPL, TSLA, BBCA.JK, GOTO.JK").upper().strip()
        tickers = [ticker_input] if ticker_input else []
    else:
        multi = st.text_area("Ticker (pisahkan koma, max 5)",
                             value="AAPL, MSFT, NVDA, TSLA, GOOGL",
                             height=80)
        tickers = [t.strip().upper() for t in multi.split(",") if t.strip()][:5]

    period = st.selectbox("Periode", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"], index=3)
    benchmark = st.selectbox("Benchmark untuk Beta", ["SPY", "^GSPC", "QQQ", "IHSG.JK", "Tidak ada"], index=0)

    st.markdown("---")
    analyze = st.button("🚀 Analisis Sekarang", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("**Contoh Ticker Indonesia**")
    st.code("BBCA.JK  BBRI.JK\nTLKM.JK  ASII.JK\nGOTO.JK  BMRI.JK")
    st.caption("Data: Yahoo Finance • Bukan saran investasi")

# ==================== MAIN ====================
st.markdown('<div class="main-title">📈 Stock Risk AI Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Analisis Teknis • Fundamental • Risiko — Versi 2.0</div>', unsafe_allow_html=True)

if not analyze or not tickers:
    st.info("👈 Masukkan ticker di sidebar lalu klik **Analisis Sekarang**")
    st.markdown("""
    ### Yang bisa kamu dapatkan
    | Modul | Isi |
    |-------|-----|
    | **Chart** | Candlestick + SMA/EMA + Bollinger + Volume + MACD + RSI + Stochastic |
    | **Risiko** | Volatilitas, Max DD, VaR 95/99, CVaR, Beta, Alpha, Sharpe, Sortino, Calmar, Risk Score |
    | **Fundamental** | PE, PEG, ROE, Debt/Equity, Margin, Dividend, 52w range |
    | **Skor** | Technical Score + Fundamental Score + Overall Score |
    | **Multi** | Bandingkan hingga 5 ticker + correlation |
    """)
    st.stop()

# ---- Fetch benchmark ----
market_df = None
if benchmark != "Tidak ada":
    market_df, _ = fetch_data(benchmark, period)

# ---- Process each ticker ----
results = {}
progress = st.progress(0, text="Mengambil data...")

for i, tk in enumerate(tickers):
    progress.progress(i / max(len(tickers), 1), text=f"Memproses {tk}...")
    df, info = fetch_data(tk, period)
    if df is None or df.empty:
        st.warning(f"⚠️ Tidak ada data untuk **{tk}**")
        continue
    df = add_indicators(df)
    risk = calc_risk(df, market_df)
    t_score, t_signals = technical_score(df)
    f_score, f_notes = fundamental_score(info)
    overall = overall_score(t_score, f_score, risk.get("risk_score", 50))
    results[tk] = {
        "df": df, "info": info, "risk": risk,
        "tech_score": t_score, "tech_signals": t_signals,
        "fund_score": f_score, "fund_notes": f_notes,
        "overall": overall
    }
progress.progress(1.0, text="Selesai!")
progress.empty()

if not results:
    st.error("Tidak ada data valid. Coba ticker lain atau periode lebih pendek.")
    st.stop()

# ==================== MULTI MODE SUMMARY ====================
if len(results) > 1:
    st.subheader("📊 Perbandingan Multi-Ticker")
    rows = []
    for tk, r in results.items():
        rows.append({
            "Ticker": tk,
            "Overall": r["overall"],
            "Tech": r["tech_score"],
            "Fund": r["fund_score"],
            "Risk Score": r["risk"].get("risk_score", "-"),
            "Vol %": r["risk"].get("volatility", "-"),
            "Max DD %": r["risk"].get("max_drawdown", "-"),
            "Sharpe": r["risk"].get("sharpe", "-"),
            "Beta": r["risk"].get("beta", "-"),
        })
    cmp_df = pd.DataFrame(rows).sort_values("Overall", ascending=False)
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    rets = {}
    for tk, r in results.items():
        rets[tk] = r["df"]["Close"].pct_change()
    corr = pd.DataFrame(rets).corr()
    fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, title="Korelasi Return")
    fig_corr.update_layout(height=360, template="plotly_dark",
                           paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_corr, use_container_width=True)

# ==================== DETAIL ====================
selected = st.selectbox("Pilih ticker untuk detail", list(results.keys()), index=0) if len(results) > 1 else list(results.keys())[0]

r = results[selected]
df = r["df"]
info = r["info"]
risk = r["risk"]

price = float(df["Close"].iloc[-1])
prev = float(df["Close"].iloc[-2]) if len(df) > 1 else price
chg = (price / prev - 1) * 100

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Harga", f"${price:,.2f}", f"{chg:+.2f}%")
c2.metric("Risk Score", f"{risk.get('risk_score', 0)}")
c3.metric("Volatilitas", f"{risk.get('volatility', 0)}%")
c4.metric("Max DD", f"{risk.get('max_drawdown', 0)}%")
c5.metric("Sharpe", f"{risk.get('sharpe', 0)}")
c6.metric("Overall Score", f"{r['overall']}/100")

rs = risk.get("risk_score", 50)
if rs < 30:
    st.success(f"✅ Tingkat Risiko **RENDAH** — cocok untuk profil lebih konservatif (dengan catatan)")
elif rs < 60:
    st.warning(f"⚠️ Tingkat Risiko **SEDANG** — perhatikan position sizing")
else:
    st.error(f"🚨 Tingkat Risiko **TINGGI** — volatil / spekulatif, size kecil")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Chart", "⚠️ Risiko Detail", "🧠 Insight AI",
    "🏦 Fundamental", "📋 Data & Export", "ℹ️ Info"
])

with tab1:
    st.plotly_chart(plot_main_chart(df, selected), use_container_width=True)

with tab2:
    st.subheader("Metrik Risiko Lengkap")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Volatilitas Ann.", f"{risk.get('volatility', 0)}%")
    m2.metric("Max Drawdown", f"{risk.get('max_drawdown', 0)}%")
    m3.metric("VaR 95%", f"{risk.get('var_95', 0)}%")
    m4.metric("VaR 99%", f"{risk.get('var_99', 0)}%")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("CVaR 95%", f"{risk.get('cvar_95', 0)}%")
    m6.metric("Sharpe", f"{risk.get('sharpe', 0)}")
    m7.metric("Sortino", f"{risk.get('sortino', 0)}")
    m8.metric("Calmar", f"{risk.get('calmar', 0)}")

    m9, m10, m11, m12 = st.columns(4)
    m9.metric("Beta", f"{risk.get('beta')}" if risk.get("beta") is not None else "N/A")
    m10.metric("Alpha %", f"{risk.get('alpha')}" if risk.get("alpha") is not None else "N/A")
    m11.metric("% Hari +", f"{risk.get('positive_days', 0)}%")
    m12.metric("Skewness", f"{risk.get('skew', 0)}")

    col_a, col_b = st.columns(2)
    with col_a:
        if "underwater" in risk and risk["underwater"] is not None:
            st.plotly_chart(plot_underwater(risk["underwater"]), use_container_width=True)
    with col_b:
        rets = df["Close"].pct_change().dropna()
        st.plotly_chart(plot_returns_dist(rets), use_container_width=True)

    with st.expander("📖 Cara membaca metrik ini"):
        st.markdown("""
        - **Volatilitas < 20%** → relatif stabil  
        - **20–40%** → normal growth stock  
        - **> 40%** → tinggi / spekulatif  
        - **Max DD > -35%** → butuh manajemen risiko ketat  
        - **VaR 95%** = kerugian yang diharapkan tidak dilampaui 95% waktu  
        - **CVaR** = rata-rata kerugian di luar VaR (lebih konservatif)  
        - **Sharpe > 1** bagus, **> 2** sangat bagus  
        - **Sortino** fokus hanya downside  
        - **Beta > 1.3** lebih volatile dari pasar  
        - **Risk Score > 70** → kurangi ukuran posisi  
        """)

with tab3:
    insight = generate_insight(
        selected, info, risk,
        r["tech_score"], r["tech_signals"],
        r["fund_score"], r["fund_notes"],
        r["overall"]
    )
    st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)

    st.subheader("Skor Komponen")
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Technical Score", f"{r['tech_score']}/100")
    sc2.metric("Fundamental Score", f"{r['fund_score']}/100")
    sc3.metric("Overall Score", f"{r['overall']}/100")

with tab4:
    st.subheader("Data Fundamental")
    if not info:
        st.warning("Data fundamental tidak tersedia untuk ticker ini.")
    else:
        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown("**Valuasi**")
            mc = safe_get(info, "marketCap")
            st.write(f"Market Cap: {mc:,.0f}" if isinstance(mc, (int, float)) else "Market Cap: N/A")
            st.write(f"PE (Trailing): {safe_get(info, 'trailingPE', 'N/A')}")
            st.write(f"PE (Forward): {safe_get(info, 'forwardPE', 'N/A')}")
            st.write(f"PEG: {safe_get(info, 'pegRatio', 'N/A')}")
            st.write(f"Price/Book: {safe_get(info, 'priceToBook', 'N/A')}")
        with f2:
            st.markdown("**Profitabilitas & Growth**")
            st.write(f"EPS: {safe_get(info, 'trailingEps', 'N/A')}")
            st.write(f"Profit Margin: {safe_get(info, 'profitMargins', 'N/A')}")
            st.write(f"ROE: {safe_get(info, 'returnOnEquity', 'N/A')}")
            st.write(f"Revenue Growth: {safe_get(info, 'revenueGrowth', 'N/A')}")
            st.write(f"Earnings Growth: {safe_get(info, 'earningsGrowth', 'N/A')}")
        with f3:
            st.markdown("**Lainnya**")
            st.write(f"Debt/Equity: {safe_get(info, 'debtToEquity', 'N/A')}")
            st.write(f"Dividend Yield: {safe_get(info, 'dividendYield', 'N/A')}")
            st.write(f"52w High: {safe_get(info, 'fiftyTwoWeekHigh', 'N/A')}")
            st.write(f"52w Low: {safe_get(info, 'fiftyTwoWeekLow', 'N/A')}")
            st.write(f"Sektor: {safe_get(info, 'sector', 'N/A')}")
            st.write(f"Industri: {safe_get(info, 'industry', 'N/A')}")

        high52 = safe_get(info, "fiftyTwoWeekHigh")
        low52 = safe_get(info, "fiftyTwoWeekLow")
        if isinstance(high52, (int, float)) and isinstance(low52, (int, float)) and price:
            from_high = (price / high52 - 1) * 100
            from_low = (price / low52 - 1) * 100
            st.markdown(f"**Jarak dari 52w High:** {from_high:+.1f}%  |  **dari 52w Low:** {from_low:+.1f}%")

with tab5:
    st.subheader("Data Historis")
    show_cols = ["Open", "High", "Low", "Close", "Volume", "SMA_20", "SMA_50", "RSI", "MACD", "ATR"]
    show_cols = [c for c in show_cols if c in df.columns]
    st.dataframe(df[show_cols].tail(30), use_container_width=True)

    csv = df.to_csv().encode("utf-8")
    st.download_button(
        "⬇️ Download CSV", data=csv,
        file_name=f"{selected}_{period}_data.csv",
        mime="text/csv", use_container_width=True
    )

with tab6:
    summary = safe_get(info, "longBusinessSummary", "Tidak tersedia")
    if isinstance(summary, str) and len(summary) > 800:
        summary = summary[:800] + "..."
    st.markdown(f"""
    **Ticker:** `{selected}`  
    **Nama:** {safe_get(info, 'longName', '-')}  
    **Exchange:** {safe_get(info, 'exchange', '-')}  
    **Currency:** {safe_get(info, 'currency', '-')}  
    **Website:** {safe_get(info, 'website', '-')}  

    **Ringkasan bisnis:**  
    {summary}
    """)

st.markdown("---")
st.caption("Stock Risk AI Agent v2.0 • Data Yahoo Finance • Bukan saran investasi • Gunakan dengan bijak")
