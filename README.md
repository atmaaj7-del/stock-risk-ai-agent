# 📈 Stock Risk AI Agent v2.0

**Web AI Agent paling lengkap** untuk analisis saham + penilaian risiko.

## ✨ Fitur Utama

### Analisis Teknis
- Candlestick interaktif + Volume
- SMA 20/50/200, EMA 12/26
- RSI, MACD, Bollinger Bands, Stochastic, ATR
- Support & Resistance sederhana

### Analisis Fundamental
- Market Cap, PE, Forward PE, PEG
- EPS, Revenue growth, Profit Margin
- Dividend Yield, ROE, Debt/Equity
- 52-week high/low & jarak dari high/low

### Analisis Risiko (inti)
- Volatilitas historis (annualized)
- Maximum Drawdown + underwater chart
- Value at Risk (VaR 95% & 99%) historis
- Conditional VaR (Expected Shortfall)
- Beta & Alpha vs S&P 500 / IHSG
- Sharpe, Sortino, Calmar Ratio
- Risk Score 0–100 dengan interpretasi jelas
- Correlation matrix (multi-ticker)

### Multi-Ticker & Perbandingan
- Bandingkan hingga 5 saham sekaligus
- Ranking berdasarkan Risk Score & Return
- Correlation heatmap

### Insight & Alert
- Ringkasan otomatis berbahasa Indonesia
- Alert overbought/oversold, tren, risiko tinggi
- Skor gabungan (Technical + Fundamental + Risk)

### Lainnya
- Support saham Indonesia (`.JK`) & global
- Export data ke CSV
- Dark / Light mode (Streamlit native)
- Responsive & siap deploy Streamlit Cloud

## 🚀 Cara Menjalankan

### Lokal
```bash
git clone https://github.com/atmaaj7-del/stock-risk-ai-agent.git
cd stock-risk-ai-agent
pip install -r requirements.txt
streamlit run app.py
```

### Streamlit Cloud (gratis)
1. Buka https://share.streamlit.io
2. Connect repo ini
3. Main file: `app.py` → Deploy

## 📌 Contoh Ticker
| Pasar | Contoh |
|-------|--------|
| US | `AAPL`, `TSLA`, `NVDA`, `MSFT` |
| Indonesia | `BBCA.JK`, `BBRI.JK`, `TLKM.JK`, `GOTO.JK`, `ASII.JK` |
| ETF | `SPY`, `QQQ`, `IHSG.JK` |

## ⚠️ Disclaimer
Ini adalah alat analisis data historis. **Bukan saran investasi**. Selalu lakukan riset sendiri dan pertimbangkan kondisi keuangan pribadi.

---
Dibuat dengan ❤️ • v2.0 • Streamlit + yfinance + Plotly
