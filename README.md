# Stock Risk AI Agent

Web AI Agent untuk menganalisis saham **dengan penilaian risiko**.

## Fitur
- Analisis harga & volume real-time (Yahoo Finance)
- Indikator teknikal: SMA, RSI, MACD, Bollinger Bands
- Metrik fundamental sederhana (jika tersedia)
- **Analisis Risiko**:
  - Volatilitas historis (annualized)
  - Maximum Drawdown
  - Value at Risk (VaR 95%)
  - Beta vs S&P 500 (jika ticker US)
  - Risk Score (0–100)
- Ringkasan AI-style (rule-based + insight)
- Interface web modern dengan Streamlit

## Cara Menjalankan

### Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Streamlit Cloud
1. Fork repo ini
2. Deploy di [share.streamlit.io](https://share.streamlit.io)
3. Main file: `app.py`

## Catatan
- Data dari Yahoo Finance (gratis, bisa delay)
- Bukan saran investasi. Hanya alat analisis.
- Untuk saham Indonesia (IDX) gunakan format `.JK` (contoh: BBCA.JK)

Dibuat dengan ❤️ menggunakan Streamlit + yfinance
