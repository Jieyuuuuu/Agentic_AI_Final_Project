# 🤖 FinMind × Grok/Groq — Multi-Agent Stock Debate System

A multi-agent AI system for Taiwan stock market analysis. Two legendary investment personas (**Cathie Wood** and **Michael Burry**) engage in a structured two-round debate over real FinMind market data, with a **Portfolio Manager** chairman delivering the final verdict.

---

## ✨ Features

- **Multi-Agent Debate**: Cathie Wood (BUY momentum) vs. Michael Burry (SELL/contrarian) — 2 rounds
- **Real-Time Data via FinMind**: Technical (price/MA), Institutional flows, Valuation (PER/PBR), Margin trading, Monthly revenue, and **Stock News**
- **Time-Travel Simulation**: Simulate historical trading decisions with a virtual 1M TWD portfolio ledger
- **NiceGUI Web Dashboard**: One-page glassmorphism UI with live typewriter animations for the debate
- **CLI Mode**: Full terminal interface with ANSI colors, all in English

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up your API keys

```bash
cp .env.example .env
```

Then edit `.env` and fill in your API key:

- **Groq (recommended, free)**: Get a key at [console.groq.com](https://console.groq.com/). Keys start with `gsk_` — the system auto-detects Groq and uses `llama-3.3-70b-versatile`.
- **xAI Grok**: Get a key at [console.x.ai](https://console.x.ai/).
- **FinMind token** *(optional)*: Register at [finmindtrade.com](https://finmindtrade.com/) for higher API rate limits.

### 3. Run the system

**Web UI (recommended for demo):**
```bash
python gui.py
```
Then open [http://localhost:8080](http://localhost:8080) in your browser.

**CLI mode:**
```bash
python debate_system.py
```

---

## 📁 Project Structure

```
agent-project/
├── debate_system.py     # Core CLI debate engine + PortfolioLedger
├── gui.py               # NiceGUI one-page web dashboard
├── requirements.txt     # Python dependencies
├── portfolio.json       # Virtual trading ledger (auto-created)
├── .env.example         # API key template — copy to .env and fill in
└── assets/              # Avatar images for the web UI
```

---

## 🔑 API Keys Required

| Service | Purpose | Where to Get |
|---|---|---|
| Groq or xAI Grok | LLM inference for all agents | [console.groq.com](https://console.groq.com/) / [console.x.ai](https://console.x.ai/) |
| FinMind *(optional)* | Taiwan stock data | [finmindtrade.com](https://finmindtrade.com/) |

> **⚠️ Never commit your `.env` file!** It is listed in `.gitignore`.

---

## 🎮 How to Use

1. Open the Web UI and set the **Simulated Date** using Time-Warp controls
2. Enter a **Taiwan stock ticker** (e.g. `2330`, `2317`, `2454`)
3. Click **🔥 DEBATE** — the system will:
   - Download real FinMind data for the selected date
   - Show a live terminal log of the download progress
   - Run the 2-round AI debate with typewriter animations
   - Display the Portfolio Manager's final verdict (BUY / SELL / HOLD)
   - Automatically execute a virtual trade in your ledger

---

## 📦 Requirements

```
nicegui
openai
python-dotenv
pandas
FinMind
```
