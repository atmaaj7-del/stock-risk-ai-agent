import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import ta

st.set_page_config(
    page_title="Stock Risk AI Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .risk-low { color: #4CAF50; font-weight: bold; }
    .risk-medium { color: #FF9800; font-weight: bold; }
    .risk-high { color: #F44336; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

def get_stock_data(ticker: str, period: str = "1y"):
    """Fetch stock data from Yahoo Finance"""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        info = stock.info
        return df, info, stock
    except Exception as e:
        st.error(f"Gagal mengambil data: {e}")
        return None, None, None

def calculate_risk_metrics(df: pd.DataFrame, market_df: pd.DataFrame = None):
    """Calculate comprehensive risk metrics"""
    if df is None or len(df) < 20:
        return {}
    
    returns = df['Close'].pct_change().dropna()
    
    # Volatility (annualized)
    volatility = returns.std() * np.sqrt(252) * 100
    
    # Maximum Drawdown
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min() * 100
    
    # Value at Risk (95%)
    var_95 = np.percentile(returns, 5) * 100
    
    # Sharpe Ratio (assuming risk-free rate 5%)
    excess_returns = returns - 0.05/252
    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
    
    # Beta vs market (SPY)
    beta = None
    if market_df is not None and len(market_df) > 20:
        market_returns = market_df['Close'].pct_change().dropna()
        aligned = pd.concat([returns, market_returns], axis=1).dropna()
        if len(aligned) > 20:
            cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
            var_market = aligned.iloc[:, 1].var()
            beta = cov / var_market if var_market > 0 else None
    
    # Risk Score (0-100, higher = riskier)
    risk_score = min(100, max(0, 
        (volatility / 50 * 40) +  # Vol component
        (abs(max_drawdown) / 50 * 30) +  # Drawdown component
        (abs(var_95) / 5 * 20) +  # VaR component
        (abs(beta - 1) * 10 if beta else 10)  # Beta deviation
    ))
    
    return {
        "volatility": round(volatility, 2),
        "max_drawdown": round(max_drawdown, 2),
        "var_95": round(var_95, 2),
        "sharpe": round(sharpe, 2),
        "beta": round(beta, 2) if beta else None,
        "risk_score": round(risk_score, 1),
        "avg_return_daily": round(returns.mean() * 100, 3),
        "positive_days": round((returns > 0).sum() / len(returns) * 100, 1)
    }

def add_technical_indicators(df: pd.DataFrame):
    """Add technical indicators"""
    df = df.copy()
    df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
    df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
    df['MACD'] = ta.trend.macd_diff(df['Close'])
    df['BB_upper'] = ta.volatility.bollinger_hband(df['Close'])
    df['BB_lower'] = ta.volatility.bollinger_lband(df['Close'])
    return df

def generate_insight(ticker, info, risk, df):
    """Generate AI-style insight"""
    insights = []
    
    price = df['Close'].iloc[-1]
    change = ((df['Close'].iloc[-1] / df['Close'].iloc[-2]) - 1) * 100
    
    insights.append(f"**{ticker}** saat ini diperdagangkan di **${price:.2f}** ({change:+.2f}% hari ini).")
    
    # Risk level
    score = risk.get('risk_score', 50)
    if score < 30:
        risk_level = "RENDAH"
        risk_class = "risk-low"
    elif score < 60:
        risk_level = "SEDANG"
        risk_class = "risk-medium"
    else:
        risk_level = "TINGGI"
        risk_class = "risk-high"
    
    insights.append(f"Tingkat Risiko: <span class='{risk_class}'>{risk_level}</span> (Score: {score}/100)")
    
    # Volatility insight
    vol = risk.get('volatility', 0)
    if vol > 40:
        insights.append(f"⚠️ Volatilitas tinggi ({vol}%). Harga bisa bergerak sangat cepat.")
    elif vol < 20:
        insights.append(f"✅ Volatilitas relatif rendah ({vol}%). Lebih stabil.")
    else:
        insights.append(f"Volatilitas sedang ({vol}%).")
    
    # Drawdown
    dd = risk.get('max_drawdown', 0)
    insights.append(f"Maximum Drawdown historis: **{dd}%**. Ini menunjukkan penurunan terbesar dari puncak.")
    
    # RSI
    if 'RSI' in df.columns:
        rsi = df['RSI'].iloc[-1]
        if rsi > 70:
            insights.append(f"RSI saat ini **{rsi:.1f}** → potensi overbought (hati-hati).")
        elif rsi < 30:
            insights.append(f"RSI saat ini **{rsi:.1f}** → potensi oversold (peluang rebound).")
        else:
            insights.append(f"RSI saat ini **{rsi:.1f}** → netral.")
    
    # Trend
    if 'SMA_20' in df.columns and 'SMA_50' in df.columns:
        if df['SMA_20'].iloc[-1] > df['SMA_50'].iloc[-1]:
            insights.append("Tren jangka pendek **bullish** (SMA20 di atas SMA50).")
        else:
            insights.append("Tren jangka pendek **bearish** (SMA20 di bawah SMA50).")
    
    # Company info
    if info:
        name = info.get('longName') or info.get('shortName') or ticker
        sector = info.get('sector', 'N/A')
        insights.append(f"Perusahaan: **{name}** | Sektor: {sector}")
    
    insights.append("\n---\n*Ini adalah analisis otomatis berbasis data historis. Bukan rekomendasi beli/jual. Selalu lakukan riset sendiri.*")
    
    return "\n\n".join(insights)

def plot_price_chart(df):
    """Create interactive price chart"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=("Harga & Moving Average", "Volume", "RSI")
    )
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'], high=df['High'],
        low=df['Low'], close=df['Close'],
        name="Price"
    ), row=1, col=1)
    
    # SMAs
    if 'SMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name="SMA 20", line=dict(color='orange', width=1)), row=1, col=1)
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name="SMA 50", line=dict(color='blue', width=1)), row=1, col=1)
    
    # Bollinger
    if 'BB_upper' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_upper'], name="BB Upper", line=dict(color='gray', width=1, dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_lower'], name="BB Lower", line=dict(color='gray', width=1, dash='dash'), fill='tonexty', fillcolor='rgba(128,128,128,0.1)'), row=1, col=1)
    
    # Volume
    colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' for i in range(len(df))]
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name="Volume", marker_color=colors), row=2, col=1)
    
    # RSI
    if 'RSI' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name="RSI", line=dict(color='purple')), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    fig.update_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    fig.update_yaxes(title_text="Harga", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1, range=[0, 100])
    
    return fig

# ==================== UI ====================
st.markdown('<div class="main-header">📈 Stock Risk AI Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Analisis Saham + Penilaian Risiko Otomatis</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    ticker = st.text_input("Kode Saham (Ticker)", value="AAPL", help="Contoh: AAPL, TSLA, BBCA.JK, GOTO.JK").upper().strip()
    period = st.selectbox("Periode Data", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
    analyze_btn = st.button("🔍 Analisis Sekarang", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### Contoh Ticker")
    st.code("AAPL, MSFT, GOOGL\nTSLA, NVDA, AMZN\nBBCA.JK, BBRI.JK\nGOTO.JK, TLKM.JK")
    st.markdown("---")
    st.caption("Data dari Yahoo Finance. Bukan saran investasi.")

if analyze_btn and ticker:
    with st.spinner(f"Sedang menganalisis {ticker}..."):
        df, info, stock = get_stock_data(ticker, period)
        
        if df is not None and not df.empty:
            # Market data for beta
            market_df, _, _ = get_stock_data("SPY", period)
            
            df = add_technical_indicators(df)
            risk = calculate_risk_metrics(df, market_df)
            
            # Header metrics
            col1, col2, col3, col4, col5 = st.columns(5)
            current_price = df['Close'].iloc[-1]
            prev_close = df['Close'].iloc[-2] if len(df) > 1 else current_price
            change_pct = ((current_price / prev_close) - 1) * 100
            
            col1.metric("Harga Saat Ini", f"${current_price:.2f}", f"{change_pct:+.2f}%")
            col2.metric("Volatilitas (Ann.)", f"{risk.get('volatility', 0)}%")
            col3.metric("Max Drawdown", f"{risk.get('max_drawdown', 0)}%")
            col4.metric("VaR 95%", f"{risk.get('var_95', 0)}%")
            col5.metric("Risk Score", f"{risk.get('risk_score', 0)}/100")
            
            # Risk level banner
            score = risk.get('risk_score', 50)
            if score < 30:
                st.success(f"✅ Tingkat Risiko: **RENDAH** ({score}/100)")
            elif score < 60:
                st.warning(f"⚠️ Tingkat Risiko: **SEDANG** ({score}/100)")
            else:
                st.error(f"🚨 Tingkat Risiko: **TINGGI** ({score}/100)")
            
            # Tabs
            tab1, tab2, tab3, tab4 = st.tabs(["📊 Chart", "⚠️ Analisis Risiko", "🧠 Insight AI", "📋 Detail Data"])
            
            with tab1:
                st.plotly_chart(plot_price_chart(df), use_container_width=True)
            
            with tab2:
                st.subheader("Metrik Risiko Detail")
                rcol1, rcol2, rcol3 = st.columns(3)
                
                with rcol1:
                    st.metric("Volatilitas Annualized", f"{risk.get('volatility', 0)}%")
                    st.caption("Standar deviasi return harian × √252")
                    st.metric("Sharpe Ratio", f"{risk.get('sharpe', 0)}")
                    st.caption("Return excess / volatilitas (rf=5%)")
                
                with rcol2:
                    st.metric("Maximum Drawdown", f"{risk.get('max_drawdown', 0)}%")
                    st.caption("Penurunan terbesar dari peak ke trough")
                    st.metric("VaR 95% (harian)", f"{risk.get('var_95', 0)}%")
                    st.caption("Kerugian maksimal yang diharapkan di 5% kasus terburuk")
                
                with rcol3:
                    beta_val = risk.get('beta')
                    st.metric("Beta vs S&P 500", f"{beta_val}" if beta_val else "N/A")
                    st.caption("Sensitivitas terhadap pasar (1.0 = sama dengan pasar)")
                    st.metric("% Hari Positif", f"{risk.get('positive_days', 0)}%")
                    st.caption("Proporsi hari dengan return positif")
                
                st.markdown("---")
                st.subheader("Interpretasi Risiko")
                st.markdown(f"""
                - **Volatilitas < 20%**: Relatif stabil  
                - **Volatilitas 20–40%**: Normal untuk saham growth  
                - **Volatilitas > 40%**: Tinggi / spekulatif  
                - **Max Drawdown > -30%**: Perlu manajemen posisi ketat  
                - **Beta > 1.3**: Lebih volatile dari pasar  
                - **Risk Score > 70**: Pertimbangkan size posisi lebih kecil  
                """)
            
            with tab3:
                st.subheader("Ringkasan & Insight")
                insight_text = generate_insight(ticker, info, risk, df)
                st.markdown(insight_text, unsafe_allow_html=True)
            
            with tab4:
                st.subheader("Data Historis (20 baris terakhir)")
                st.dataframe(
                    df[['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50', 'RSI']].tail(20).style.format({
                        'Open': '{:.2f}', 'High': '{:.2f}', 'Low': '{:.2f}', 'Close': '{:.2f}',
                        'SMA_20': '{:.2f}', 'SMA_50': '{:.2f}', 'RSI': '{:.1f}'
                    }),
                    use_container_width=True
                )
                
                if info:
                    with st.expander("Info Perusahaan"):
                        st.json({
                            "Name": info.get('longName'),
                            "Sector": info.get('sector'),
                            "Industry": info.get('industry'),
                            "Market Cap": info.get('marketCap'),
                            "PE Ratio": info.get('trailingPE'),
                            "Dividend Yield": info.get('dividendYield'),
                            "52 Week High": info.get('fiftyTwoWeekHigh'),
                            "52 Week Low": info.get('fiftyTwoWeekLow'),
                        })
        else:
            st.error(f"Tidak bisa menemukan data untuk ticker **{ticker}**. Coba cek ejaan atau gunakan format yang benar (contoh: BBCA.JK untuk saham Indonesia).")
else:
    st.info("👈 Masukkan kode saham di sidebar lalu klik **Analisis Sekarang**")
    st.markdown("""
    ### Cara Pakai
    1. Masukkan ticker saham (contoh: `AAPL`, `TSLA`, `BBCA.JK`)
    2. Pilih periode data
    3. Klik **Analisis Sekarang**
    4. Lihat chart, metrik risiko, dan insight otomatis
    
    ### Yang Dianalisis
    - Harga & volume real-time
    - Indikator teknikal (SMA, RSI, MACD, Bollinger)
    - **Risiko**: Volatilitas, Max Drawdown, VaR, Beta, Risk Score
    """)
