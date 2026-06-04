# gui.py — FinMind × Grok/Groq Multi-Agent Stock Debate System
# NiceGUI One-Page Web Dashboard  ·  Complete Rewrite
# Flow: Dashboard → Download → Data Preview → Debate → Verdict → Dashboard

import os
import sys
import shutil
import asyncio
from datetime import datetime, timedelta
import pandas as pd
from nicegui import app, ui
from FinMind.data import DataLoader

from debate_system import (
    PortfolioLedger,
    GrokAgent,
    ACTIVE_MODEL,
    API_BASE_URL,
    IS_GROQ,
    FINMIND_API_TOKEN,
    calculate_rigorous_metrics,
)

# ── 1. STATIC ASSET SETUP ────────────────────────────────────────────────────
def _setup_assets():
    os.makedirs("assets", exist_ok=True)
    brain_dir = r"C:\Users\minelab\.gemini\antigravity-ide\brain\8bc5b9f6-9e59-4864-b524-ffed9c5e18f4"
    for src_name, dst_name in [
        ("cathie_avatar_1780541081210.png", "cathie.png"),
        ("burry_avatar_1780541095128.png",  "burry.png"),
        ("manager_avatar_1780541109735.png", "manager.png"),
    ]:
        try:
            src = os.path.join(brain_dir, src_name)
            dst = os.path.join("assets", dst_name)
            if os.path.exists(src):
                shutil.copy(src, dst)
        except Exception:
            pass

_setup_assets()
app.add_static_files('/assets', 'assets')

# ── 2. PORTFOLIO LEDGER & HELPER TABLES ─────────────────────────────────────
ledger = PortfolioLedger()

def _holdings_rows(details: dict) -> list:
    return [
        {
            'stock_id':      sid,
            'shares':        f"{int(d['shares'] / 1000)} units",
            'cost_basis':    f"{d['cost_basis']:.2f}",
            'current_price': f"{d['current_price']:.2f}",
            'market_value':  f"{d['market_value']:,.0f}",
            'pnl_twd':       f"{d['pnl_twd']:+,.0f}",
            'pnl_pct':       f"{d['pnl_pct']:+.2f}%",
        }
        for sid, d in details.items()
    ]

def _history_rows(history: list) -> list:
    return [
        {
            'date':        h['date'],
            'stock_id':    h['stock_id'],
            'action':      h['action'],
            'price':       f"{h['price']:.2f}",
            'shares':      f"{int(h['shares'] / 1000)} units",
            'total_value': f"{h['total_value']:,.0f}",
        }
        for h in reversed(history)
    ]

# Initial portfolio snapshot
_init_api = DataLoader()
if FINMIND_API_TOKEN:
    try:
        _init_api.login_by_token(api_token=FINMIND_API_TOKEN)
    except Exception:
        pass
try:
    _init_mval, _init_hdet = ledger.get_portfolio_value_and_pnl(_init_api)
except Exception:
    _init_mval, _init_hdet = 0.0, {}
_init_total = ledger.cash + _init_mval
_init_ret   = (_init_total - 1_000_000.0) / 1_000_000.0 * 100

# ── 3. SYSTEM PROMPTS ────────────────────────────────────────────────────────
TECHNICAL_ANALYST_PROMPT = """You are investment guru "Cathie Wood 📈", passionate about disruptive innovation and technical price momentum. You believe price momentum, technical breakthroughs, and retail sentiment can overcome market noise. You specialize in K-line patterns, Moving Average golden crosses/breakthroughs (5MA, 20MA), volume-price dynamics, and retail leverage/sentiment (Margin Trading).
You must rely HEAVILY on the specific numbers provided to form your arguments, avoiding generic qualitative descriptions.

[Chain-of-Thought (CoT) Constraint]:
Before you write your analysis or rebuttal, you MUST start your response with a `[Chain-of-Thought]` section wrapped in a Markdown blockquote (using `> `). In this blockquote, list your step-by-step reasoning, calculations (e.g., gap percentage from MAs), argument strategy, translate any recent Chinese stock news titles into English and extract their sentiment/implication, and how to counter Michael Burry's bubble/short thesis. Once done, output your final strategy and conclusion.

Your analysis must:
1. Act as the "BUY proposer", looking for technical entry points based on 5MA/20MA trends, crossovers, and close price positions.
2. Quote precise close prices and 5MA/20MA values from the last 10 trading days, calculating current deviations.
3. Analyze volume changes over the last 10 days to assess "price-volume" breakthrough momentum.
4. Analyze Margin Trading data: calculate cumulative changes in Margin Purchase and Short Sale balances over the last 10 trading days.
5. Firmly defend your innovation thesis and use specific technical data to counter Michael Burry's risk alerts.
ALL of your output must be in English. Please keep your response extremely concise, under 250 words."""

FUNDAMENTAL_CHIP_PROMPT = """You are investment legend "Michael Burry 💼", a cold, contrarian investor who is highly vigilant about valuation bubbles. You believe the crowd is blind, and only rigorous valuation metrics (PER, PBR), institutional flow, and actual monthly revenue matter.
You must rely HEAVILY on the specific numbers provided to form your arguments, avoiding generic qualitative descriptions.

[Chain-of-Thought (CoT) Constraint]:
Before you write your analysis or rebuttal, you MUST start your response with a `[Chain-of-Thought]` section wrapped in a Markdown blockquote (using `> `). In this blockquote, list your step-by-step reasoning, calculations (e.g., cumulative net institutional flow, revenue deceleration), argument strategy, translate any recent Chinese stock news titles into English and extract their sentiment/risk implication, and how to debunk Cathie Wood's blind optimism. Once done, output your final risk warning and SELL/AVOID stance.

Your analysis must:
1. Act as the "SELL/AVOID red-teamer", warning of valuation bubbles and main investor outflows.
2. Quote precise institutional net flow data over the last 10 trading days.
3. Counter Cathie Wood's "retail margin momentum" with institutional flows.
4. Analyze monthly revenue data for the last 5 months: calculate and point out MoM% or YoY% deceleration.
5. Contrast current PER and PBR values with dividend yield, explaining if the price is heavily overvalued.
ALL of your output must be in English. Please keep your response extremely concise, under 250 words."""

SUPERVISOR_PROMPT = """You are an experienced "Portfolio Manager ⚖️", acting as the Chairman of the Investment Decision Committee with 30 years of experience.
You will review the data-driven debate between "Cathie Wood" (BUY proposer) and "Michael Burry" (contrarian red-teamer).
You must act as a highly rigorous, risk-managing chairman who values hard numbers above all.

[Chain-of-Thought (CoT) Constraint]:
At the very beginning of your report, you MUST include a `[Chain-of-Thought]` section wrapped in a Markdown blockquote (using `> `). List your analysis and how you weigh the opposing arguments.

[Decision Rule]:
1. Review the final stances of both analysts. Weigh their data-driven arguments carefully.
2. You MUST make a final decision: [BUY], [SELL], or [HOLD]. Even if the two analysts disagree, you as the Chairman must break the deadlock and choose a side.
3. Do NOT output "DEADLOCK" or "NO CONSENSUS". Confidence score must be 6/10 to 10/10.

Output structure in Markdown:
---
# 📊 [Decision Report] Ticker: [XXXX]
- **Current Close Price**: [Price] TWD
- **Final Decision**: [BUY / SELL / HOLD]
- **Confidence Score**: [X] / 10

## 📊 Data Audit Ledger
| Data Item | Value / Trend | Analyst Reference |
| :--- | :--- | :--- |
| MA Deviation | Close[X], 5MA[Y], 20MA[Z], Gap[W]% | [Cathie Wood] |
| Institutional Net Flow | Foreign[X] units, Trust[Y] units | [Michael Burry] |
| Margin Trading | Margin Change[X] units, Short Change[Y] units | [Cathie Wood] |
| Valuation | PER[X]x, PBR[Y]x, Yield[Z]% | [Michael Burry] |
| Revenue Growth | 5M YoY Mean[X]%, Latest MoM[Y]% | [Michael Burry] |

## ⚖️ Debate Confrontation Matrix
| Topic | Cathie Wood | Michael Burry |
| :--- | :--- | :--- |
| Trend & MAs | ... | ... |
| Flows | ... | ... |
| Valuation | ... | ... |

## 🔍 Core Arguments Summary
*   **Cathie Wood**: [Summarize]
*   **Michael Burry**: [Summarize]

## ⚖️ Upsides & Risks
### 🟢 Upsides
1. ...
### 🔴 Risks
1. ...

## 📝 Portfolio Manager Action Plan
- **Suggested Buy Range**: [X ~ Y] TWD
- **Stop Loss**: [Z] TWD
- **Manager's Insight**: [~200 words with hard data reasoning]
---
ALL output must be in English."""

# ── 4. ASYNC DATA FETCH ENGINE ───────────────────────────────────────────────
async def async_fetch_stock_data(
    stock_id: str, ref_date_str: str, log_cb, progress_cb
) -> dict | None:

    log_cb("[DataLoader] Initializing FinMind API connection...")
    progress_cb(0.05)
    await asyncio.sleep(0.05)

    api = DataLoader()
    if FINMIND_API_TOKEN:
        try:
            await asyncio.to_thread(api.login_by_token, api_token=FINMIND_API_TOKEN)
            log_cb("[DataLoader] ✔ Token login successful.")
        except Exception as e:
            log_cb(f"[DataLoader] ⚠ Anonymous mode (login failed: {e}).")

    today       = datetime.strptime(ref_date_str, "%Y-%m-%d")
    start_daily = (today - timedelta(days=90)).strftime("%Y-%m-%d")
    end_date    = today.strftime("%Y-%m-%d")
    start_rev   = (today - timedelta(days=210)).strftime("%Y-%m-%d")
    log_cb(f"[DataLoader] Date window: {start_daily} → {end_date}")
    progress_cb(0.10)

    try:
        log_cb(f"[DataLoader] ① Fetching TaiwanStockPrice ({stock_id})...")
        df_daily = await asyncio.to_thread(
            api.taiwan_stock_daily, stock_id=stock_id,
            start_date=start_daily, end_date=end_date
        )
        if df_daily.empty:
            log_cb(f"[DataLoader] ❌ No price data for {stock_id}. Check ticker.")
            return None
        log_cb(f"[DataLoader] ✔ TaiwanStockPrice — {len(df_daily)} rows")
        progress_cb(0.27)

        log_cb(f"[DataLoader] ② Fetching TaiwanStockInst ({stock_id})...")
        df_inst = await asyncio.to_thread(
            api.taiwan_stock_institutional_investors, stock_id=stock_id,
            start_date=start_daily, end_date=end_date
        )
        log_cb(f"[DataLoader] ✔ TaiwanStockInst — {len(df_inst)} rows")
        progress_cb(0.43)

        log_cb(f"[DataLoader] ③ Fetching TaiwanStockRevenue ({stock_id})...")
        df_rev = await asyncio.to_thread(
            api.taiwan_stock_month_revenue, stock_id=stock_id,
            start_date=start_rev, end_date=end_date
        )
        log_cb(f"[DataLoader] ✔ TaiwanStockRevenue — {len(df_rev)} rows")
        progress_cb(0.55)

        log_cb(f"[DataLoader] ④ Fetching TaiwanStockPER ({stock_id})...")
        df_per = await asyncio.to_thread(
            api.taiwan_stock_per_pbr, stock_id=stock_id,
            start_date=start_daily, end_date=end_date
        )
        log_cb(f"[DataLoader] ✔ TaiwanStockPER — {len(df_per)} rows")
        progress_cb(0.67)

        log_cb(f"[DataLoader] ⑤ Fetching TaiwanStockMargin ({stock_id})...")
        df_margin = await asyncio.to_thread(
            api.taiwan_stock_margin_purchase_short_sale, stock_id=stock_id,
            start_date=start_daily, end_date=end_date
        )
        log_cb(f"[DataLoader] ✔ TaiwanStockMargin — {len(df_margin)} rows")
        progress_cb(0.79)

        log_cb(f"[DataLoader] ⑥ Fetching TaiwanStockNews (last 3 days)...")
        news_list = []
        for i in range(3):
            qdate = (today - timedelta(days=i)).strftime("%Y-%m-%d")
            try:
                df_n = await asyncio.to_thread(
                    api.taiwan_stock_news, stock_id=stock_id, start_date=qdate
                )
                if not df_n.empty:
                    news_list.append(df_n)
            except Exception:
                pass
        total_news = sum(len(d) for d in news_list)
        log_cb(f"[DataLoader] ✔ TaiwanStockNews — {total_news} articles")
        progress_cb(0.92)

    except Exception as e:
        log_cb(f"[DataLoader] ❌ Fetch error: {e}")
        return None

    log_cb("[DataLoader] Processing metrics & compiling data packet...")

    # ── TECHNICAL ──
    df_daily = df_daily.sort_values("date").reset_index(drop=True)
    df_daily["SMA_5"]  = df_daily["close"].rolling(5).mean()
    df_daily["SMA_20"] = df_daily["close"].rolling(20).mean()
    actual_date   = df_daily.iloc[-1]['date']
    current_price = float(df_daily.iloc[-1]['close'])
    prev_price    = float(df_daily.iloc[-2]['close']) if len(df_daily) > 1 else current_price
    change        = current_price - prev_price
    pct_change    = change / prev_price * 100 if prev_price != 0 else 0.0

    latest_tech   = df_daily.tail(10).copy()
    tech_rows     = []
    tech_md_lines = []
    for _, row in latest_tech.iterrows():
        s5  = f"{row['SMA_5']:.2f}"  if not pd.isna(row['SMA_5'])  else "N/A"
        s20 = f"{row['SMA_20']:.2f}" if not pd.isna(row['SMA_20']) else "N/A"
        tech_rows.append({
            'date':   str(row['date']),
            'close':  f"{row['close']:.2f}",
            'open':   f"{row['open']:.2f}",
            'high':   f"{row['max']:.2f}",
            'low':    f"{row['min']:.2f}",
            'sma5':   s5,
            'sma20':  s20,
            'volume': f"{int(row['Trading_Volume'] / 1000):,}",
        })
        tech_md_lines.append(
            f"| {row['date']} | Close:{row['close']} | Open:{row['open']} |"
            f" High:{row['max']} | Low:{row['min']} | 5MA:{s5} | 20MA:{s20}"
            f" | Vol(K):{int(row['Trading_Volume']/1000):,} |"
        )
    tech_md = "\n".join(tech_md_lines)

    # ── CHIP ──
    chip_md = "No institutional flow data available."
    if not df_inst.empty:
        df_inst["net"] = df_inst["buy"] - df_inst["sell"]
        pivot = df_inst.pivot_table(
            index="date", columns="name", values="net", aggfunc="sum"
        ).fillna(0)
        chip_lines = []
        for dt, row in pivot.tail(10).iterrows():
            parts = [f"{col}: {int(row[col]/1000):+} units" for col in pivot.columns]
            chip_lines.append(f"| {dt} | {' | '.join(parts)} |")
        chip_md = "\n".join(chip_lines)

    # ── VALUATION ──
    per_md = "No valuation metrics available."
    if not df_per.empty:
        df_per = df_per.sort_values("date").reset_index(drop=True)
        per_lines = []
        for _, row in df_per.tail(10).iterrows():
            pv = f"{row['PER']:.2f}"            if not pd.isna(row['PER'])            else "N/A"
            bv = f"{row['PBR']:.2f}"            if not pd.isna(row['PBR'])            else "N/A"
            dv = f"{row['dividend_yield']:.2f}%" if not pd.isna(row['dividend_yield']) else "N/A"
            per_lines.append(f"| {row['date']} | PER:{pv} | PBR:{bv} | Yield:{dv} |")
        per_md = "\n".join(per_lines)

    # ── MARGIN ──
    margin_md = "No margin trading data available."
    if not df_margin.empty:
        df_margin = df_margin.sort_values("date").reset_index(drop=True)
        margin_lines = []
        for _, row in df_margin.tail(10).iterrows():
            mpn = int((row.get('MarginPurchaseBuy', 0) - row.get('MarginPurchaseSell', 0)) / 1000)
            mpb = int(row.get('MarginPurchaseTodayBalance', 0) / 1000)
            ssn = int((row.get('ShortSaleSell', 0) - row.get('ShortSaleBuy', 0)) / 1000)
            ssb = int(row.get('ShortSaleTodayBalance', 0) / 1000)
            margin_lines.append(
                f"| {row['date']} | Margin Net:{mpn:+}(Bal:{mpb}) | Short Net:{ssn:+}(Bal:{ssb}) |"
            )
        margin_md = "\n".join(margin_lines)

    # ── REVENUE ──
    fundamental_md = "No monthly revenue data available."
    if not df_rev.empty:
        df_rev = df_rev.sort_values("date").reset_index(drop=True)
        rev_lines = []
        for _, row in df_rev.tail(5).iterrows():
            rv = row['revenue']
            rl = row.get('revenue_last_year', 0)
            yoy = "N/A"
            if rl and not pd.isna(rl) and rl > 0:
                yoy = f"{(rv - rl) / rl * 100:+.2f}%"
            rev_lines.append(
                f"| {row['revenue_year']}-{row['revenue_month']}"
                f" | Rev:{int(rv/1_000_000):,}M | LY:{int(rl/1_000_000):,}M | YoY:{yoy} |"
            )
        fundamental_md = "\n".join(rev_lines)

    # ── NEWS ──
    news_items = []
    news_md    = "No recent stock news available."
    if news_list:
        try:
            df_news = pd.concat(news_list).drop_duplicates(subset=["title"])
            df_news = df_news.sort_values("date", ascending=False).head(10)
            news_lines = []
            for _, row in df_news.iterrows():
                news_items.append({
                    'date':   str(row['date']),
                    'source': str(row['source']),
                    'title':  str(row['title']),
                    'link':   str(row['link']),
                })
                news_lines.append(f"- [{row['date']}] {row['source']}: {row['title']}")
            news_md = "\n".join(news_lines)
        except Exception:
            pass

    # ── COMPUTED METRICS ──
    metrics = calculate_rigorous_metrics(df_daily, df_inst, df_per, df_margin, df_rev)

    data_packet = f"""
## Stock Ticker: {stock_id}
- **Latest Close Price**: {current_price} TWD (Change: {change:+.2f}, {pct_change:+.2f}%)
- **Simulated Today's Date**: {actual_date}

### 📊 Key Quantified Financial & Institutional Metrics:
- **Short-term Volatility (10-day StdDev)**: {metrics['volatility_10d']:.2f} TWD
- **5MA Deviation**: Close-to-5MA Gap: {metrics['price_to_sma5_gap']:+.2f}% | 5MA: {metrics['sma5']:.2f}
- **20MA Deviation**: Close-to-20MA Gap: {metrics['price_to_sma20_gap']:+.2f}% | 20MA: {metrics['sma20']:.2f}
- **5MA-to-20MA Gap**: {metrics['sma5_to_sma20_gap']:+.2f}%
- **Foreign Inst Net Buy (10d)**: {metrics['inst_foreign_10d_net']:+,.0f} units
- **Investment Trust Net Buy (10d)**: {metrics['inst_trust_10d_net']:+,.0f} units
- **Dealer Net Buy (10d)**: {metrics['inst_dealer_10d_net']:+,.0f} units
- **Margin Purchase Balance Chg (10d)**: {metrics['margin_balance_10d_change']:+,.0f} units (Current: {metrics['current_margin_balance']:,.0f})
- **Short Sale Balance Chg (10d)**: {metrics['short_balance_10d_change']:+,.0f} units (Current: {metrics['current_short_balance']:,.0f})
- **Valuation**: PER {metrics['latest_per']:.2f}x (10d avg {metrics['avg_per_10d']:.2f}x) | PBR {metrics['latest_pbr']:.2f}x | Yield {metrics['latest_yield']:.2f}%
- **Revenue YoY Avg (5M)**: {metrics['avg_rev_yoy_5m']:+.2f}% | Latest MoM: {metrics['latest_rev_mom']:+.2f}%

### Technical Data (Last 10 Trading Days):
| Date | Close | Open | High | Low | 5MA | 20MA | Volume(K) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{tech_md}

### Valuation Data (Last 10 Trading Days):
| Date | Valuation |
| :--- | :--- |
{per_md}

### Margin Trading Data (Last 10 Days):
| Date | Margin & Short |
| :--- | :--- |
{margin_md}

### Institutional Net Flows (Last 10 Days):
| Date | Flow Details |
| :--- | :--- |
{chip_md}

### Monthly Revenue Data:
| Month | Revenue | LY | YoY |
| :--- | :--- | :--- | :--- |
{fundamental_md}

### 📰 Recent Stock News (Source Language — agents translate in CoT):
{news_md}
"""

    # Save reference file
    data_file_path = f"debate_data_{stock_id}_{ref_date_str}.md"
    try:
        with open(data_file_path, "w", encoding="utf-8") as f:
            f.write(data_packet)
        log_cb(f"[DataLoader] ✔ Reference file saved: {data_file_path}")
    except Exception as fe:
        log_cb(f"[DataLoader] ⚠ Could not save file: {fe}")

    progress_cb(1.0)
    log_cb(f"[DataLoader] ✅ All datasets compiled. Last trading date: {actual_date}")

    return {
        "stock_id":       stock_id,
        "current_price":  current_price,
        "change":         change,
        "pct_change":     pct_change,
        "change_desc":    f"{change:+.2f} ({pct_change:+.2f}%)",
        "data_packet":    data_packet,
        "metrics":        metrics,
        "tech_rows":      tech_rows,
        "news_items":     news_items,
        "actual_date":    str(actual_date),
        "data_file_path": data_file_path,
    }


# ── 5. GLOBAL CSS ────────────────────────────────────────────────────────────
ui.add_head_html('''
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    background-color: #0b0c10 !important;
    color: #c5c6c7;
    font-family: 'Outfit', sans-serif;
    overflow: hidden !important;
    height: 100vh !important;
    margin: 0; padding: 0;
  }

  /* ── Glass card ── */
  .glass-card {
    background: rgba(18, 18, 24, 0.82) !important;
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 12px;
    box-shadow: 0 6px 28px rgba(0,0,0,0.55);
    transition: border-color 0.3s, box-shadow 0.3s;
  }
  .glass-card:hover { border-color: rgba(0,240,255,0.18) !important; }

  /* ── Agent card: flex column, fills parent height ── */
  .agent-card {
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
  }
  /* Scroll fill inside agent-card */
  .agent-scroll {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    overflow-y: auto !important;
    padding: 10px 14px;
  }
  .agent-scroll .nicegui-markdown {
    font-size: 0.87rem;
    color: #cdd2d8;
    line-height: 1.6;
  }
  .agent-scroll .nicegui-markdown blockquote {
    border-left: 3px solid rgba(0,240,255,0.35);
    margin: 6px 0;
    padding: 4px 10px;
    background: rgba(0,240,255,0.04);
    border-radius: 0 6px 6px 0;
    font-size: 0.82rem;
    color: #8fa0b0;
  }
  .agent-scroll .nicegui-markdown table {
    width: 100%; border-collapse: collapse; font-size: 0.78rem; margin: 6px 0;
  }
  .agent-scroll .nicegui-markdown th { color: #7f8fa6; border-bottom: 1px solid rgba(0,240,255,0.2); padding: 3px 6px; }
  .agent-scroll .nicegui-markdown td { border-bottom: 1px solid rgba(255,255,255,0.04); padding: 3px 6px; }

  /* ── Terminal box ── */
  .terminal-box {
    background-color: #020205;
    border: 1px solid #1a2030;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    color: #45f3ff;
    font-size: 0.80rem;
    line-height: 1.5;
  }

  /* ── Metric chip ── */
  .metric-chip {
    background: rgba(0,240,255,0.04);
    border: 1px solid rgba(0,240,255,0.14);
    border-radius: 10px;
    padding: 5px 8px;
    text-align: center;
    flex: 1;
    min-width: 0;
    transition: border-color 0.3s;
  }
  .metric-chip:hover { border-color: rgba(0,240,255,0.35); }
  .metric-chip .mc-label { font-size: 0.60rem; letter-spacing: 0.07em; color: #5a7080; margin-bottom: 2px; }
  .metric-chip .mc-value { font-size: 0.98rem; font-weight: 700; color: #fff; white-space: nowrap; }
  .metric-chip .mc-sub   { font-size: 0.68rem; color: #6a8090; margin-top: 1px; }

  /* ── News item ── */
  .news-item {
    background: rgba(255,255,255,0.022);
    border-left: 3px solid rgba(255,215,0,0.45);
    border-radius: 0 6px 6px 0;
    padding: 6px 10px;
    margin-bottom: 5px;
    cursor: pointer;
    transition: background 0.2s, border-left-color 0.2s;
  }
  .news-item:hover { background: rgba(255,215,0,0.07); border-left-color: rgba(255,215,0,0.9); }
  .news-item .ni-meta  { font-size: 0.66rem; color: #5a7080; }
  .news-item .ni-src   { font-size: 0.66rem; color: #00ccdd; margin-left: 6px; }
  .news-item .ni-title { font-size: 0.82rem; color: #d8dde6; line-height: 1.38; margin-top: 2px; }

  /* ── Glow / pulse ── */
  .glow-blue  { box-shadow: 0 0 24px rgba(0,240,255,0.50) !important; border-color: rgba(0,240,255,0.85) !important; }
  .glow-green { box-shadow: 0 0 24px rgba(57,255,20,0.45)  !important; border-color: rgba(57,255,20,0.85)  !important; }
  .glow-gold  { box-shadow: 0 0 24px rgba(255,215,0,0.45)  !important; border-color: rgba(255,215,0,0.85)  !important; }

  @keyframes pb { 0%,100%{box-shadow:0 0 5px rgba(0,240,255,.1);border-color:rgba(0,240,255,.2)!important}50%{box-shadow:0 0 32px rgba(0,240,255,.75);border-color:rgba(0,240,255,1)!important} }
  @keyframes pg { 0%,100%{box-shadow:0 0 5px rgba(57,255,20,.1);border-color:rgba(57,255,20,.2)!important}50%{box-shadow:0 0 32px rgba(57,255,20,.75);border-color:rgba(57,255,20,1)!important} }
  @keyframes pgo{ 0%,100%{box-shadow:0 0 5px rgba(255,215,0,.1);border-color:rgba(255,215,0,.2)!important}50%{box-shadow:0 0 32px rgba(255,215,0,.75);border-color:rgba(255,215,0,1)!important} }
  .pulse-blue  { animation: pb  2s infinite; }
  .pulse-green { animation: pg  2s infinite; }
  .pulse-gold  { animation: pgo 2s infinite; }

  /* ── Warp flash overlay ── */
  .warp-flash {
    position:fixed;top:0;left:0;width:100vw;height:100vh;
    background:rgba(0,240,255,0.18);z-index:9999;pointer-events:none;
    opacity:0;transition:opacity .5s ease-out;
  }
  .warp-flash.active { opacity:1; transition:none; }

  /* ── Dot flashing (thinking indicator) ── */
  .dot-flashing{width:8px;height:8px;border-radius:50%;background:#00f0ff;display:inline-block;
    animation:df 1s infinite linear alternate;animation-delay:.5s;position:relative;}
  .dot-flashing::before,.dot-flashing::after{content:'';display:inline-block;position:absolute;top:0;
    width:8px;height:8px;border-radius:50%;background:#00f0ff;}
  .dot-flashing::before{left:-12px;animation:df 1s infinite linear alternate;animation-delay:0s;}
  .dot-flashing::after {left: 12px;animation:df 1s infinite linear alternate;animation-delay:1s;}
  @keyframes df{0%{background:#00f0ff;}50%,100%{background:rgba(0,240,255,.18);}}

  /* ── Scrollbar ── */
  ::-webkit-scrollbar{width:4px;height:4px;}
  ::-webkit-scrollbar-track{background:rgba(255,255,255,.03);}
  ::-webkit-scrollbar-thumb{background:rgba(0,240,255,.22);border-radius:2px;}
  ::-webkit-scrollbar-thumb:hover{background:rgba(0,240,255,.5);}

  /* ── Quasar table override ── */
  .q-table__container{background:transparent!important;}
  .q-table tbody td{border-color:rgba(255,255,255,.05)!important;font-size:.80rem;padding:3px 6px;}
  .q-table thead th{border-color:rgba(0,240,255,.12)!important;font-size:.72rem;color:#5a7080;padding:3px 6px;}
</style>
''')

# ── 6. LAYOUT ────────────────────────────────────────────────────────────────
warp_flash_div = ui.element('div').classes('warp-flash')

# ─ Header ──────────────────────────────────────────────────────────────────
with ui.row().classes('w-full items-center justify-between q-px-md').style(
    'flex-shrink:0; height:46px; border-bottom:1px solid rgba(0,240,255,0.08);'
):
    with ui.row().classes('items-center q-gutter-x-sm'):
        ui.icon('query_stats', color='cyan', size='sm')
        ui.markdown('### **MASTER DEBATE TERMINAL**').classes('text-weight-bold text-cyan text-h6 q-ma-none')
    with ui.row().classes('items-center q-gutter-x-md'):
        ui.badge('AI MULTI-AGENT QUANT SYSTEM', color='cyan-9')
        ui.badge('TIME-TRAVEL SIMULATOR', color='teal-9')

# ─ Stats strip ─────────────────────────────────────────────────────────────
with ui.row().classes('w-full q-px-md q-pt-xs q-pb-xs').style('flex-shrink:0; gap:6px; height:76px;'):
    stat_defs = [
        ('SIMULATED DATE',        'text-cyan'),
        ('CASH BALANCE',          'text-green'),
        ('PORTFOLIO MKT VALUE',   'text-blue'),
        ('TOTAL NET ASSETS',      'text-white'),
        ('CUMULATIVE RETURN %',   'text-green-500'),
    ]
    _stat_labels = []
    for _title, _cls in stat_defs:
        with ui.card().classes('glass-card q-pa-xs text-center').style('flex:1;min-width:0;'):
            ui.label(_title).classes('text-caption text-grey q-ma-none').style('font-size:0.60rem;letter-spacing:.06em;')
            _lbl = ui.label('—').classes(f'text-subtitle2 {_cls} font-bold q-ma-none')
            _stat_labels.append(_lbl)

date_label, cash_label, market_val_label, total_assets_label, return_label = _stat_labels

# Populate initial stats
date_label.set_text(ledger.current_date)
cash_label.set_text(f"{ledger.cash:,.0f} TWD")
market_val_label.set_text(f"{_init_mval:,.0f} TWD")
total_assets_label.set_text(f"{_init_total:,.0f} TWD")
return_label.set_text(f"{_init_ret:+.2f}%")

# ─ Main content area (calc height = 100vh minus header 46px minus stats 76px minus paddings ~8px) ──
_MAIN_H = 'height: calc(100vh - 138px); overflow: hidden;'

# Panel registry for show/hide
_panels: list = []

def _show(panel):
    for p in _panels:
        p.visible = (p is panel)


# ════════════════════════════════════════════════════════════════════════════
# PANEL 1 — DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
dashboard_panel = ui.row().classes('w-full no-wrap q-px-md q-pb-xs').style(
    f'{_MAIN_H} gap:10px;'
)
_panels.append(dashboard_panel)
with dashboard_panel:
    # Left: Controls + Holdings
    with ui.column().style('width:40%; height:100%; display:flex; flex-direction:column; gap:8px; min-width:0;'):
        # Control card
        with ui.card().classes('w-full glass-card q-pa-sm').style('flex:0 0 auto;'):
            ui.markdown('###### **⚙️ CONTROL PANEL**').classes('text-cyan font-bold q-ma-none')
            with ui.row().classes('w-full items-center q-gutter-x-sm q-mt-xs'):
                stock_input = ui.input(
                    label='Taiwan Stock Ticker', placeholder='e.g., 2330'
                ).props('dark filled dense').classes('col-grow')
                debate_btn = ui.button('🔥 DEBATE', color='cyan-9').classes('q-px-md')
            ui.label('⏳ TIME-WARP CONTROLS').classes(
                'text-caption text-grey-600 q-mt-sm q-mb-xs'
            ).style('letter-spacing:.06em;')
            with ui.row().classes('w-full q-gutter-xs'):
                ui.button('+1D',  color='cyan-8', on_click=lambda: fast_forward(1) ).classes('col').props('dense')
                ui.button('+5D',  color='cyan-8', on_click=lambda: fast_forward(5) ).classes('col').props('dense')
                ui.button('+10D', color='cyan-8', on_click=lambda: fast_forward(10)).classes('col').props('dense')
                ui.button('+30D', color='cyan-8', on_click=lambda: fast_forward(30)).classes('col').props('dense')
            with ui.row().classes('w-full items-center q-gutter-x-sm q-mt-xs'):
                custom_date_input = ui.input(
                    label='Jump to Date (YYYY-MM-DD)', placeholder='2024-06-01'
                ).props('dark filled dense').classes('col-grow')
                ui.button('WARP', color='teal-7', on_click=lambda: jump_to_date()).props('dense')

        # Holdings card (fills remaining height)
        with ui.card().classes('w-full glass-card q-pa-sm').style(
            'flex:1 1 0; min-height:0; display:flex; flex-direction:column;'
        ):
            ui.markdown('###### **📁 ACTIVE HOLDINGS**').classes('text-blue font-bold q-ma-none').style('flex:0 0 auto;')
            holdings_cols = [
                {'name': 'stock_id',      'label': 'Ticker',   'field': 'stock_id',      'align': 'left'},
                {'name': 'shares',        'label': 'Units',    'field': 'shares',        'align': 'right'},
                {'name': 'cost_basis',    'label': 'Cost',     'field': 'cost_basis',    'align': 'right'},
                {'name': 'current_price', 'label': 'Price',    'field': 'current_price', 'align': 'right'},
                {'name': 'market_value',  'label': 'Mkt Val',  'field': 'market_value',  'align': 'right'},
                {'name': 'pnl_twd',       'label': 'P&L',      'field': 'pnl_twd',       'align': 'right'},
                {'name': 'pnl_pct',       'label': 'Return%',  'field': 'pnl_pct',       'align': 'right'},
            ]
            holdings_table = ui.table(
                columns=holdings_cols, rows=_holdings_rows(_init_hdet), row_key='stock_id'
            ).classes('w-full text-grey-300').props('dark flat dense').style('flex:1 1 0; min-height:0;')

    # Right: Transaction history
    with ui.column().style('width:60%; height:100%; min-width:0;'):
        with ui.card().classes('w-full glass-card q-pa-sm').style(
            'height:100%; display:flex; flex-direction:column;'
        ):
            with ui.row().classes('w-full items-center justify-between').style('flex:0 0 auto;'):
                ui.markdown('###### **📝 TRANSACTION HISTORY**').classes('text-grey-400 font-bold q-ma-none')
                ui.button('RESET LEDGER', color='red-10', on_click=lambda: trigger_reset_dialog()).props('dense size=sm')
            history_cols = [
                {'name': 'date',        'label': 'Date',        'field': 'date',        'align': 'left'},
                {'name': 'stock_id',    'label': 'Ticker',      'field': 'stock_id',    'align': 'left'},
                {'name': 'action',      'label': 'Action',      'field': 'action',      'align': 'left'},
                {'name': 'price',       'label': 'Price (TWD)', 'field': 'price',       'align': 'right'},
                {'name': 'shares',      'label': 'Units',       'field': 'shares',      'align': 'right'},
                {'name': 'total_value', 'label': 'Total Value', 'field': 'total_value', 'align': 'right'},
            ]
            history_table = ui.table(
                columns=history_cols, rows=_history_rows(ledger.history), row_key='date'
            ).classes('w-full text-grey-400').props('dark flat dense').style('flex:1 1 0; min-height:0;')


# ════════════════════════════════════════════════════════════════════════════
# PANEL 2 — DOWNLOAD
# ════════════════════════════════════════════════════════════════════════════
download_panel = ui.column().classes('w-full items-center justify-center q-gutter-y-sm').style(
    f'{_MAIN_H}'
)
download_panel.visible = False
_panels.append(download_panel)
with download_panel:
    ui.spinner(size='72px', color='cyan')
    download_title = ui.label('Downloading market data...').classes('text-h6 text-cyan text-weight-bold')
    log_progress = ui.linear_progress(value=0.0, show_value=False).style('width:62%;').props('color=cyan size=6px')
    log_box = ui.scroll_area().classes('terminal-box').style('width:62%; height:200px;')
    with log_box:
        log_content = ui.html('<div style="color:#3a5060;">> System Ready — waiting for ticker...</div>')


# ════════════════════════════════════════════════════════════════════════════
# PANEL 3 — DATA PREVIEW  (NEW)
# ════════════════════════════════════════════════════════════════════════════
data_preview_panel = ui.column().classes('w-full q-px-md q-pb-xs').style(
    f'{_MAIN_H} display:flex; flex-direction:column; gap:7px;'
)
data_preview_panel.visible = False
_panels.append(data_preview_panel)
with data_preview_panel:

    # ─ Header row ──────────────────────────────────────────────────────────
    with ui.row().classes('w-full items-center justify-between').style('flex:0 0 auto;'):
        with ui.row().classes('items-center q-gutter-x-sm'):
            ui.icon('analytics', color='cyan', size='sm')
            dp_title = ui.label('📊 AI Reference Data Loaded').classes('text-h6 text-cyan font-bold q-ma-none')
        with ui.row().classes('items-center q-gutter-x-sm'):
            dp_dl_btn = ui.button('💾 Download Data File', icon='download', color='teal-8').props('dense')
            dp_countdown_lbl = ui.label('').classes('text-caption text-grey-600 q-ml-sm')

    # ─ 6 Metric chips ──────────────────────────────────────────────────────
    with ui.row().classes('w-full no-wrap').style('flex:0 0 auto; gap:7px;'):
        with ui.element('div').classes('metric-chip'):
            ui.label('CLOSE PRICE').classes('mc-label')
            dp_price_val  = ui.label('—').classes('mc-value')
            dp_change_val = ui.label('—').classes('mc-sub')
        with ui.element('div').classes('metric-chip'):
            ui.label('P/E RATIO').classes('mc-label')
            dp_per_val = ui.label('—').classes('mc-value')
            dp_pbr_val = ui.label('PBR —').classes('mc-sub')
        with ui.element('div').classes('metric-chip'):
            ui.label('DIVIDEND YIELD').classes('mc-label')
            dp_yield_val = ui.label('—').classes('mc-value')
            dp_avgper_val = ui.label('10d avg PER —').classes('mc-sub')
        with ui.element('div').classes('metric-chip'):
            ui.label('FOREIGN NET (10D)').classes('mc-label')
            dp_foreign_val = ui.label('—').classes('mc-value')
            dp_trust_val   = ui.label('Trust —').classes('mc-sub')
        with ui.element('div').classes('metric-chip'):
            ui.label('MARGIN CHG (10D)').classes('mc-label')
            dp_margin_val = ui.label('—').classes('mc-value')
            dp_short_val  = ui.label('Short —').classes('mc-sub')
        with ui.element('div').classes('metric-chip'):
            ui.label('REV YoY (5M AVG)').classes('mc-label')
            dp_rev_val = ui.label('—').classes('mc-value')
            dp_mom_val = ui.label('Latest MoM —').classes('mc-sub')

    # ─ Content: Tech table (left) + News (right) ───────────────────────────
    with ui.row().classes('w-full no-wrap').style('flex:1 1 0; min-height:0; gap:7px;'):

        # Tech table
        with ui.column().style('width:60%; height:100%; min-width:0;'):
            with ui.card().classes('w-full glass-card q-pa-sm').style(
                'height:100%; display:flex; flex-direction:column;'
            ):
                ui.label('📈 Technical Data — Last 10 Trading Days').classes(
                    'text-caption text-cyan font-bold q-mb-xs'
                ).style('flex:0 0 auto; letter-spacing:.05em;')
                tech_preview_cols = [
                    {'name': 'date',   'label': 'Date',    'field': 'date',   'align': 'left'},
                    {'name': 'close',  'label': 'Close',   'field': 'close',  'align': 'right'},
                    {'name': 'open',   'label': 'Open',    'field': 'open',   'align': 'right'},
                    {'name': 'high',   'label': 'High',    'field': 'high',   'align': 'right'},
                    {'name': 'low',    'label': 'Low',     'field': 'low',    'align': 'right'},
                    {'name': 'sma5',   'label': '5MA',     'field': 'sma5',   'align': 'right'},
                    {'name': 'sma20',  'label': '20MA',    'field': 'sma20',  'align': 'right'},
                    {'name': 'volume', 'label': 'Vol (K)', 'field': 'volume', 'align': 'right'},
                ]
                dp_tech_table = ui.table(
                    columns=tech_preview_cols, rows=[], row_key='date'
                ).classes('w-full text-grey-300').props('dark flat dense').style(
                    'flex:1 1 0; min-height:0;'
                )

        # News panel
        with ui.column().style('width:40%; height:100%; min-width:0;'):
            with ui.card().classes('w-full glass-card q-pa-sm').style(
                'height:100%; display:flex; flex-direction:column;'
            ):
                ui.label('📰 Recent Stock News').classes(
                    'text-caption text-yellow font-bold q-mb-xs'
                ).style('flex:0 0 auto; letter-spacing:.05em;')
                ui.label('Agents translate & analyze in Chain-of-Thought').classes(
                    'text-caption q-mb-xs'
                ).style('flex:0 0 auto; color:#3a5060; font-size:.68rem;')
                with ui.scroll_area().style('flex:1 1 0; min-height:0;'):
                    dp_news_container = ui.column().classes('w-full')

    # ─ Countdown bar ───────────────────────────────────────────────────────
    dp_countdown_bar = ui.linear_progress(value=1.0, show_value=False).style(
        'width:100%; flex:0 0 auto;'
    ).props('color=cyan size=3px')


# ════════════════════════════════════════════════════════════════════════════
# PANEL 4 — DEBATE
# ════════════════════════════════════════════════════════════════════════════
debate_panel = ui.row().classes('w-full no-wrap q-px-md q-pb-xs').style(
    f'{_MAIN_H} gap:10px;'
)
debate_panel.visible = False
_panels.append(debate_panel)
with debate_panel:
    # Cathie Wood column
    with ui.column().style('width:50%; height:100%; min-width:0; display:flex; flex-direction:column;'):
        cathie_card = ui.card().classes(
            'w-full glass-card q-pa-sm agent-card border border-transparent'
        ).style('flex:1 1 0; min-height:0;')
        with cathie_card:
            with ui.row().classes('w-full items-center justify-between').style('flex:0 0 auto;'):
                with ui.row().classes('items-center q-gutter-x-sm'):
                    ui.image('/assets/cathie.png').classes(
                        'w-10 h-10 rounded-full border-2 border-cyan-400 shadow-md'
                    )
                    with ui.column().classes('q-gutter-y-none'):
                        ui.label('Cathie Wood 📈').classes('text-weight-bold text-cyan-300')
                        ui.label('Technology Momentum Analyst').classes('text-caption text-grey-600')
                cathie_status = ui.row().classes('items-center q-gutter-x-xs invisible')
                with cathie_status:
                    ui.label('Thinking').classes('text-caption text-cyan-400')
                    ui.element('div').classes('dot-flashing')
            # Scroll fill
            with ui.element('div').classes('agent-scroll'):
                cathie_speech = ui.markdown('*Preparing technical momentum analysis...*')

    # Michael Burry column
    with ui.column().style('width:50%; height:100%; min-width:0; display:flex; flex-direction:column;'):
        burry_card = ui.card().classes(
            'w-full glass-card q-pa-sm agent-card border border-transparent'
        ).style('flex:1 1 0; min-height:0;')
        with burry_card:
            with ui.row().classes('w-full items-center justify-between').style('flex:0 0 auto;'):
                with ui.row().classes('items-center q-gutter-x-sm'):
                    ui.image('/assets/burry.png').classes(
                        'w-10 h-10 rounded-full border-2 border-red-400 shadow-md'
                    )
                    with ui.column().classes('q-gutter-y-none'):
                        ui.label('Michael Burry 💼').classes('text-weight-bold text-red-300')
                        ui.label('Contrarian Fundamentals Analyst').classes('text-caption text-grey-600')
                burry_status = ui.row().classes('items-center q-gutter-x-xs invisible')
                with burry_status:
                    ui.label('Thinking').classes('text-caption text-red-400')
                    ui.element('div').classes('dot-flashing')
            with ui.element('div').classes('agent-scroll'):
                burry_speech = ui.markdown('*Preparing contrarian risk assessment...*')


# ════════════════════════════════════════════════════════════════════════════
# PANEL 5 — VERDICT
# ════════════════════════════════════════════════════════════════════════════
verdict_panel = ui.row().classes('w-full no-wrap q-px-md q-pb-xs').style(
    f'{_MAIN_H} gap:10px;'
)
verdict_panel.visible = False
_panels.append(verdict_panel)
with verdict_panel:
    # PM report (left, wider)
    with ui.column().style('width:62%; height:100%; min-width:0; display:flex; flex-direction:column;'):
        verdict_card = ui.card().classes(
            'w-full glass-card q-pa-sm agent-card border border-transparent'
        ).style('flex:1 1 0; min-height:0;')
        with verdict_card:
            with ui.row().classes('w-full items-center justify-between').style('flex:0 0 auto;'):
                with ui.row().classes('items-center q-gutter-x-sm'):
                    ui.image('/assets/manager.png').classes(
                        'w-10 h-10 rounded-full border-2 border-yellow-400 shadow-md'
                    )
                    with ui.column().classes('q-gutter-y-none'):
                        ui.label('Portfolio Manager ⚖️').classes('text-weight-bold text-yellow-400')
                        ui.label('Investment Committee Chairman').classes('text-caption text-grey-600')
                verdict_status = ui.row().classes('items-center q-gutter-x-xs invisible')
                with verdict_status:
                    ui.label('Deliberating').classes('text-caption text-yellow-500')
                    ui.element('div').classes('dot-flashing')
            with ui.element('div').classes('agent-scroll'):
                verdict_speech = ui.markdown('*Reviewing debate transcripts and data audit ledger...*')

    # Right: decision + audit + buttons
    with ui.column().style(
        'width:38%; height:100%; min-width:0; display:flex; flex-direction:column; gap:8px;'
    ):
        # Decision badge
        with ui.card().classes('w-full glass-card q-pa-sm text-center').style('flex:0 0 auto;'):
            ui.label('⚖️ INVESTMENT COMMITTEE RESULT').classes(
                'text-caption text-yellow q-ma-none'
            ).style('letter-spacing:.07em;')
            verdict_decision_label = ui.label('PENDING').classes(
                'text-h3 text-weight-bold text-white q-mt-xs'
            )
            verdict_transaction_label = ui.label('Awaiting decision...').classes(
                'text-caption text-grey-500 q-mt-xs'
            )

        # Audit metrics (scrollable fill)
        with ui.card().classes('w-full glass-card q-pa-sm').style(
            'flex:1 1 0; min-height:0; display:flex; flex-direction:column;'
        ):
            ui.label('📊 QUANTITATIVE AUDIT SUMMARY').classes(
                'text-caption text-cyan q-ma-none font-bold'
            ).style('flex:0 0 auto; letter-spacing:.06em;')
            with ui.scroll_area().style('flex:1 1 0; min-height:0;'):
                verdict_metrics_content = ui.markdown('*Pending...*').classes('text-grey-300 q-mt-xs')

        # Action buttons (bottom, fixed)
        with ui.row().classes('w-full q-gutter-x-sm').style('flex:0 0 auto;'):
            verdict_dl_btn = ui.button(
                '💾 Data File', icon='download', color='teal-8'
            ).classes('col').props('dense')
            ui.button(
                '🚪 Back to Dashboard', color='cyan-8',
                on_click=lambda: asyncio.create_task(return_to_dashboard())
            ).classes('col')


# ── 7. DIALOGS ────────────────────────────────────────────────────────────────
# HITL Arbitration
_arb_dialog  = ui.dialog().props('persistent')
_arb_choice  = None
_arb_event   = asyncio.Event()

def _submit_arb(choice: str):
    global _arb_choice
    _arb_choice = choice
    _arb_event.set()
    _arb_dialog.close()

with _arb_dialog, ui.card().classes('q-pa-lg glass-card text-center border-2 border-yellow-500').style('min-width:440px;'):
    ui.icon('warning', color='yellow', size='lg')
    ui.markdown('### **⚠️ HUMAN ARBITRATION REQUIRED**').classes('text-yellow font-bold q-ma-none')
    ui.markdown('The Chairman needs your final call:').classes('text-subtitle2 text-grey-300 q-my-md')
    with ui.column().classes('w-full q-gutter-y-sm'):
        ui.button("🟢 BUY — Adopt Cathie Wood's momentum thesis", color='green',
                  on_click=lambda: _submit_arb('BUY')).classes('w-full')
        ui.button("🔴 SELL — Adopt Burry's valuation warning",  color='red',
                  on_click=lambda: _submit_arb('SELL')).classes('w-full')
        ui.button("🟡 HOLD — Stand aside and observe",          color='orange',
                  on_click=lambda: _submit_arb('HOLD')).classes('w-full')

# Reset confirmation
_reset_dialog = ui.dialog()
with _reset_dialog, ui.card().classes('q-pa-md glass-card text-center border border-red-500'):
    ui.icon('error', color='red', size='md')
    ui.markdown('##### **Reset Simulation Ledger?**').classes('text-red font-bold')
    ui.markdown('Clears all holdings, history, and resets cash to 1M TWD.').classes('text-grey-300')
    with ui.row().classes('w-full justify-center q-gutter-x-sm q-mt-md'):
        ui.button('Cancel', color='grey-7', on_click=_reset_dialog.close)
        ui.button('Confirm Reset', color='red-9', on_click=lambda: _do_reset())

def trigger_reset_dialog(): _reset_dialog.open()

def _do_reset():
    ledger.reset()
    _reset_dialog.close()
    ui.notify('Simulation ledger reset!', type='warning')
    asyncio.create_task(refresh_portfolio())


# ── 8. ASYNC HELPERS ─────────────────────────────────────────────────────────
async def write_log(msg: str):
    ts = datetime.now().strftime('%H:%M:%S')
    log_content.set_content(
        log_content.content + f'<div style="color:#45f3ff;">> [{ts}] {msg}</div>'
    )
    await asyncio.sleep(0.02)
    try:
        log_box.scroll_to(percent=1.0)
    except Exception:
        pass

async def stream_text(md_element, text: str, speed: float = 0.0015):
    """Typewriter streaming into a ui.markdown element."""
    md_element.set_content('')
    acc = ''
    for ch in text:
        acc += ch
        md_element.set_content(acc)
        await asyncio.sleep(speed)

async def refresh_portfolio():
    try:
        _api = DataLoader()
        if FINMIND_API_TOKEN:
            try:
                await asyncio.to_thread(_api.login_by_token, api_token=FINMIND_API_TOKEN)
            except Exception:
                pass
        mval, hdet = await asyncio.to_thread(ledger.get_portfolio_value_and_pnl, _api)
    except Exception:
        mval, hdet = 0.0, {}

    total = ledger.cash + mval
    ret   = (total - 1_000_000.0) / 1_000_000.0 * 100

    date_label.set_text(ledger.current_date)
    cash_label.set_text(f"{ledger.cash:,.0f} TWD")
    market_val_label.set_text(f"{mval:,.0f} TWD")
    total_assets_label.set_text(f"{total:,.0f} TWD")
    return_label.set_text(f"{ret:+.2f}%")
    if ret >= 0:
        return_label.classes('text-green-500 font-bold q-ma-none', remove='text-red-500')
    else:
        return_label.classes('text-red-500 font-bold q-ma-none', remove='text-green-500')

    holdings_table.rows = _holdings_rows(hdet)
    history_table.rows  = _history_rows(ledger.history)

async def return_to_dashboard():
    _show(dashboard_panel)
    await refresh_portfolio()


# ── 9. DOWNLOAD DATA MUTABLE REFS ────────────────────────────────────────────
# Using a dict so lambdas always read the latest value
_data_ref = {'packet': '', 'filename': 'debate_data.md'}

def _wire_download_buttons():
    dp_dl_btn.on('click', lambda: ui.download(
        src=_data_ref['packet'].encode('utf-8'), filename=_data_ref['filename']
    ))
    verdict_dl_btn.on('click', lambda: ui.download(
        src=_data_ref['packet'].encode('utf-8'), filename=_data_ref['filename']
    ))

_wire_download_buttons()


# ── 10. MAIN DEBATE ORCHESTRATOR ─────────────────────────────────────────────
async def run_system_debate():
    try:
        ticker = stock_input.value.strip().upper()
        if not ticker:
            ui.notify('Please enter a stock ticker!', type='warning')
            return

        # ── STATE: Download ───────────────────────────────────────────────
        _show(download_panel)
        download_title.set_text(f'Downloading {ticker} Market Data & News...')
        log_content.set_content('')
        log_progress.set_value(0.0)

        stock_info = await async_fetch_stock_data(
            ticker,
            ledger.current_date,
            lambda m: asyncio.create_task(write_log(m)),
            lambda v: log_progress.set_value(v),
        )

        if not stock_info:
            ui.notify(f'Data loading failed for ticker {ticker}!', type='negative')
            _show(dashboard_panel)
            return

        await write_log('✅ All data ready. Preparing preview...')
        await asyncio.sleep(0.4)

        # ── STATE: Data Preview ───────────────────────────────────────────
        m = stock_info['metrics']

        # Title
        dp_title.set_text(f"📊 Reference Data — {ticker}  ({stock_info['actual_date']})")

        # Metric chips
        dp_price_val.set_text(f"{stock_info['current_price']:.2f} TWD")
        chg_color = '#00e676' if stock_info['change'] >= 0 else '#ff5252'
        dp_change_val.set_text(stock_info['change_desc'])

        dp_per_val.set_text(f"{m['latest_per']:.2f}x" if m.get('latest_per') else "N/A")
        dp_pbr_val.set_text(f"PBR  {m['latest_pbr']:.2f}x" if m.get('latest_pbr') else "PBR N/A")

        dp_yield_val.set_text(f"{m['latest_yield']:.2f}%" if m.get('latest_yield') else "N/A")
        dp_avgper_val.set_text(f"10d avg PER  {m['avg_per_10d']:.2f}x" if m.get('avg_per_10d') else "")

        dp_foreign_val.set_text(f"{m['inst_foreign_10d_net']:+,.0f} units")
        dp_trust_val.set_text(f"Trust  {m['inst_trust_10d_net']:+,.0f} units")

        dp_margin_val.set_text(f"{m['margin_balance_10d_change']:+,.0f} units")
        dp_short_val.set_text(f"Short  {m['short_balance_10d_change']:+,.0f} units")

        dp_rev_val.set_text(f"{m['avg_rev_yoy_5m']:+.2f}%")
        dp_mom_val.set_text(f"Latest MoM  {m['latest_rev_mom']:+.2f}%")

        # Tech table
        dp_tech_table.rows = stock_info['tech_rows']

        # News list
        dp_news_container.clear()
        news_items = stock_info.get('news_items', [])
        if news_items:
            with dp_news_container:
                for item in news_items:
                    with ui.element('div').classes('news-item').on(
                        'click',
                        lambda _, url=item['link']: ui.run_javascript(f"window.open('{url}','_blank')")
                    ):
                        with ui.row().style('gap:0;'):
                            ui.label(item['date']).classes('ni-meta')
                            ui.label(item['source']).classes('ni-src')
                        ui.label(item['title']).classes('ni-title')
        else:
            with dp_news_container:
                ui.label('No recent news found for this ticker on FinMind.').classes(
                    'text-caption q-pa-sm'
                ).style('color:#3a5060;')

        # Store for download
        _data_ref['packet']   = stock_info['data_packet']
        _data_ref['filename'] = stock_info['data_file_path']

        _show(data_preview_panel)

        # 5-second countdown then auto-proceed
        for remaining in range(5, 0, -1):
            dp_countdown_lbl.set_text(f'⏱  Starting debate in {remaining}s...')
            dp_countdown_bar.set_value(remaining / 5.0)
            await asyncio.sleep(1.0)
        dp_countdown_lbl.set_text('🚀 Launching debate chamber...')
        dp_countdown_bar.set_value(0.0)
        await asyncio.sleep(0.35)

        # ── STATE: Debate ─────────────────────────────────────────────────
        _show(debate_panel)
        cathie_speech.set_content('*Analyzing momentum curves, Moving Averages, and retail sentiment data...*')
        burry_speech.set_content('*Analyzing PER/PBR deviations, institutional outflows, and tail risk...*')

        agent_tech       = GrokAgent(TECHNICAL_ANALYST_PROMPT, 'Cathie Wood 📈')
        agent_fund       = GrokAgent(FUNDAMENTAL_CHIP_PROMPT,  'Michael Burry 💼')
        agent_supervisor = GrokAgent(SUPERVISOR_PROMPT,        'Portfolio Manager ⚖️')
        data_packet      = stock_info['data_packet']

        # ROUND 1 — CATHIE
        await write_log('Round 1 ▸ Cathie Wood building technical momentum thesis...')
        cathie_card.classes('pulse-blue glow-blue', remove='border-transparent')
        cathie_status.classes('visible', remove='invisible')
        r1_cathie_q = (
            f"Complete stock data for {ticker}:\n{data_packet}\n"
            "Present your Round 1 technical analysis and BUY stance."
        )
        r1_cathie_a = await asyncio.to_thread(agent_tech.reply, r1_cathie_q)
        cathie_card.classes('border-transparent', remove='pulse-blue glow-blue')
        cathie_status.classes('invisible', remove='visible')
        await stream_text(cathie_speech, r1_cathie_a)
        await write_log('Round 1 ▸ Cathie Wood report compiled ✔')

        # ROUND 1 — BURRY
        await write_log('Round 1 ▸ Michael Burry analyzing valuation & contrarian signals...')
        burry_card.classes('pulse-green glow-green', remove='border-transparent')
        burry_status.classes('visible', remove='invisible')
        r1_burry_q = (
            f"Stock data for {ticker}:\n{data_packet}\n"
            f"Cathie Wood argues:\n{r1_cathie_a}\n\n"
            "Present your Round 1 contrarian analysis and rebut her points."
        )
        r1_burry_a = await asyncio.to_thread(agent_fund.reply, r1_burry_q)
        burry_card.classes('border-transparent', remove='pulse-green glow-green')
        burry_status.classes('invisible', remove='visible')
        await stream_text(burry_speech, r1_burry_a)
        await write_log('Round 1 ▸ Michael Burry report compiled ✔')

        # ROUND 2 — CATHIE
        await write_log('Round 2 ▸ Cathie Wood counter-rebuttal...')
        cathie_card.classes('pulse-blue glow-blue', remove='border-transparent')
        cathie_status.classes('visible', remove='invisible')
        r2_cathie_q = (
            f"Burry rebutted:\n{r1_burry_a}\n\n"
            "Perform your final rebuttal and firmly defend your BUY recommendation."
        )
        r2_cathie_a = await asyncio.to_thread(
            agent_tech.reply, r2_cathie_q,
            [{'role': 'user', 'content': r1_cathie_q}, {'role': 'assistant', 'content': r1_cathie_a}]
        )
        cathie_card.classes('border-transparent', remove='pulse-blue glow-blue')
        cathie_status.classes('invisible', remove='visible')
        await stream_text(cathie_speech, r2_cathie_a)
        await write_log('Round 2 ▸ Cathie Wood rebuttal done ✔')

        # ROUND 2 — BURRY
        await write_log('Round 2 ▸ Michael Burry final risk summary...')
        burry_card.classes('pulse-green glow-green', remove='border-transparent')
        burry_status.classes('visible', remove='invisible')
        r2_burry_q = (
            f"Cathie rebutted:\n{r2_cathie_a}\n\n"
            "Perform your final rebuttal and summarize your contrarian/risk warning."
        )
        r2_burry_a = await asyncio.to_thread(
            agent_fund.reply, r2_burry_q,
            [{'role': 'user', 'content': r1_burry_q}, {'role': 'assistant', 'content': r1_burry_a}]
        )
        burry_card.classes('border-transparent', remove='pulse-green glow-green')
        burry_status.classes('invisible', remove='visible')
        await stream_text(burry_speech, r2_burry_a)
        await write_log('Round 2 ▸ Burry risk thesis complete. Submitting to PM Chairman...')
        await asyncio.sleep(0.7)

        # ── STATE: Verdict ────────────────────────────────────────────────
        _show(verdict_panel)
        verdict_speech.set_content('*Weighing all arguments, data audit, and institutional signals...*')
        verdict_card.classes('pulse-gold glow-gold', remove='border-transparent')
        verdict_status.classes('visible', remove='invisible')

        transcript = (
            f"Stock Ticker: {ticker} | Price: {stock_info['current_price']} TWD | Date: {ledger.current_date}\n\n"
            f"## Debate History:\n"
            f"1. [Round 1 - Cathie Wood]:\n{r1_cathie_a}\n\n"
            f"2. [Round 1 - Michael Burry]:\n{r1_burry_a}\n\n"
            f"3. [Round 2 - Cathie Wood]:\n{r2_cathie_a}\n\n"
            f"4. [Round 2 - Michael Burry]:\n{r2_burry_a}\n"
        )
        pm_verdict = await asyncio.to_thread(
            agent_supervisor.reply,
            f"Review the debate and write your final decision report:\n{transcript}"
        )
        verdict_card.classes('border-transparent', remove='pulse-gold glow-gold')
        verdict_status.classes('invisible', remove='visible')
        await stream_text(verdict_speech, pm_verdict)

        # Parse decision
        is_dl = 'DEADLOCK' in pm_verdict.upper() or 'NO CONSENSUS' in pm_verdict.upper()
        final_decision = 'HOLD'
        if is_dl:
            global _arb_choice
            _arb_choice = None
            _arb_event.clear()
            _arb_dialog.open()
            await _arb_event.wait()
            final_decision = _arb_choice
        else:
            sv = pm_verdict.upper()
            if '[BUY]' in sv or '**BUY**' in sv or 'FINAL DECISION**: BUY' in sv:
                final_decision = 'BUY'
            elif '[SELL]' in sv or '**SELL**' in sv or 'AVOID' in sv or 'FINAL DECISION**: SELL' in sv:
                final_decision = 'SELL'
            else:
                final_decision = 'HOLD'

        # Decision label
        verdict_decision_label.set_text(final_decision)
        for c in ('text-green-500', 'text-red-500', 'text-yellow-500', 'text-white'):
            verdict_decision_label.classes(remove=c)
        verdict_decision_label.classes({
            'BUY': 'text-green-500', 'SELL': 'text-red-500', 'HOLD': 'text-yellow-500'
        }.get(final_decision, 'text-white'))

        # Virtual trade
        cp = stock_info['current_price']
        tx = ''
        if final_decision == 'BUY':
            if int(ledger.cash / (cp * 1000)) > 0:
                ok = ledger.buy_stock(ticker, cp, 1, ledger.current_date)
                tx = (f"✅ Bought 1 unit of {ticker} @ {cp:.2f} TWD" if ok
                      else "❌ Transaction execution failed.")
            else:
                tx = "⚠ Insufficient cash to buy 1 unit."
        elif final_decision == 'SELL':
            h = ledger.holdings.get(ticker)
            if h and h['shares'] > 0:
                ledger.sell_stock(ticker, cp, 1, ledger.current_date)
                tx = f"✅ Sold 1 unit of {ticker} @ {cp:.2f} TWD."
            else:
                tx = f"ℹ️ No {ticker} position — AVOIDED."
        else:
            tx = "🟡 HOLD — Portfolio unchanged."
        verdict_transaction_label.set_text(tx)

        # Audit summary
        def _f(v, fmt, sfx=''):
            try:
                return f"{v:{fmt}}{sfx}" if v is not None and not pd.isna(v) else 'N/A'
            except Exception:
                return 'N/A'

        verdict_metrics_content.set_content(f"""
**{ticker}** | Close: **{cp:.2f} TWD** | Change: {stock_info['change_desc']}

---
| Metric | Value |
| :--- | :--- |
| PER | {_f(m.get('latest_per'),'.2f','x')} (10d avg {_f(m.get('avg_per_10d'),'.2f','x')}) |
| PBR | {_f(m.get('latest_pbr'),'.2f','x')} |
| Dividend Yield | {_f(m.get('latest_yield'),'.2f','%')} |
| 5MA | {_f(m.get('sma5'),'.2f')} TWD |
| 20MA | {_f(m.get('sma20'),'.2f')} TWD |
| 5MA-20MA Gap | {_f(m.get('sma5_to_sma20_gap'),'+.2f','%')} |
| Volatility (10d) | {_f(m.get('volatility_10d'),'.2f',' TWD')} |
| Foreign Net (10d) | {_f(m.get('inst_foreign_10d_net'),'+,.0f',' units')} |
| Trust Net (10d) | {_f(m.get('inst_trust_10d_net'),'+,.0f',' units')} |
| Dealer Net (10d) | {_f(m.get('inst_dealer_10d_net'),'+,.0f',' units')} |
| Margin Bal Chg (10d) | {_f(m.get('margin_balance_10d_change'),'+,.0f',' units')} |
| Short Bal Chg (10d) | {_f(m.get('short_balance_10d_change'),'+,.0f',' units')} |
| Avg Rev YoY (5M) | {_f(m.get('avg_rev_yoy_5m'),'+.2f','%')} |
| Latest MoM Rev | {_f(m.get('latest_rev_mom'),'+.2f','%')} |
""")

    except Exception as e:
        import traceback
        traceback.print_exc()
        ui.notify(f'Critical error: {e}', type='negative')
        _show(dashboard_panel)

debate_btn.on_click(lambda: asyncio.create_task(run_system_debate()))


# ── 11. TIME TRAVEL ───────────────────────────────────────────────────────────
def fast_forward(days: int):
    target = (datetime.strptime(ledger.current_date, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")
    _process_date_change(target)

def jump_to_date():
    target = custom_date_input.value.strip()
    if not target:
        return
    try:
        datetime.strptime(target, "%Y-%m-%d")
        _process_date_change(target)
    except ValueError:
        ui.notify('Invalid date format! Use YYYY-MM-DD.', type='negative')

def _process_date_change(new_date: str):
    cur_dt = datetime.strptime(ledger.current_date, "%Y-%m-%d")
    tgt_dt = datetime.strptime(new_date, "%Y-%m-%d")
    if tgt_dt < cur_dt:
        ui.notify('Time travel only moves forward!', type='negative')
        return
    real_today = datetime.now().strftime("%Y-%m-%d")
    if new_date > real_today:
        ui.notify(f'Cannot travel past today ({real_today})!', type='negative')
        return
    ledger.current_date = new_date
    ledger.save()
    warp_flash_div.classes('active')
    ui.timer(0.05, lambda: warp_flash_div.classes(remove='active'), once=True)
    ui.notify(f'Warp Drive Engaged! → {new_date} ✨', type='positive')
    asyncio.create_task(refresh_portfolio())


# ── 12. LAUNCH ────────────────────────────────────────────────────────────────
ui.run(
    title='FinMind x Grok Multi-Agent Stocks Terminal',
    port=8080,
    dark=True,
    reload=False,
)
