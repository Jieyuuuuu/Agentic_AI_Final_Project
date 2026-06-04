import os
import sys
import shutil
import asyncio
from datetime import datetime, timedelta
import pandas as pd
from nicegui import app, ui
from FinMind.data import DataLoader

# Import shared classes and helper functions from CLI script
from debate_system import (
    PortfolioLedger,
    GrokAgent,
    ACTIVE_MODEL,
    API_BASE_URL,
    IS_GROQ,
    FINMIND_API_TOKEN,
    calculate_rigorous_metrics
)

# 1. SETUP STATIC ASSETS (AVATARS)
def setup_assets():
    """Copy generated high-quality avatars to the local assets directory."""
    os.makedirs("assets", exist_ok=True)
    brain_dir = r"C:\Users\minelab\.gemini\antigravity-ide\brain\8bc5b9f6-9e59-4864-b524-ffed9c5e18f4"
    
    cathie_src = os.path.join(brain_dir, "cathie_avatar_1780541081210.png")
    burry_src = os.path.join(brain_dir, "burry_avatar_1780541095128.png")
    manager_src = os.path.join(brain_dir, "manager_avatar_1780541109735.png")
    
    try:
        if os.path.exists(cathie_src):
            shutil.copy(cathie_src, "assets/cathie.png")
        if os.path.exists(burry_src):
            shutil.copy(burry_src, "assets/burry.png")
        if os.path.exists(manager_src):
            shutil.copy(manager_src, "assets/manager.png")
    except Exception as e:
        print(f"Warning: Failed to copy avatars: {e}")

setup_assets()
app.add_static_files('/assets', 'assets')

# Initialize Ledger
ledger = PortfolioLedger()

# Helper functions for formatting rows
def get_holdings_rows(holdings_details):
    rows = []
    for stock_id, detail in holdings_details.items():
        rows.append({
            'stock_id': stock_id,
            'shares': f"{int(detail['shares'] / 1000)} units",
            'cost_basis': f"{detail['cost_basis']:.2f}",
            'current_price': f"{detail['current_price']:.2f}",
            'market_value': f"{detail['market_value']:,.0f}",
            'pnl_twd': f"{detail['pnl_twd']:+,.0f}",
            'pnl_pct': f"{detail['pnl_pct']:+.2f}%",
        })
    return rows

def get_history_rows(history_list):
    rows = []
    for item in reversed(history_list):
        rows.append({
            'date': item['date'],
            'stock_id': item['stock_id'],
            'action': item['action'],
            'price': f"{item['price']:.2f}",
            'shares': f"{int(item['shares']/1000)} units",
            'total_value': f"{item['total_value']:,.0f}",
        })
    return rows

# Compute initial values at module load
api = DataLoader()
if FINMIND_API_TOKEN:
    try:
        api.login_by_token(api_token=FINMIND_API_TOKEN)
    except Exception:
        pass
try:
    initial_market_val, initial_holdings_details = ledger.get_portfolio_value_and_pnl(api)
except Exception:
    initial_market_val, initial_holdings_details = 0.0, {}

initial_total_assets = ledger.cash + initial_market_val
initial_return_pct = ((initial_total_assets - 1000000.0) / 1000000.0) * 100

# 2. DEFINE SYSTEM PROMPTS (ENGLISH ONLY WITH NEWS INSTRUCTION)
TECHNICAL_ANALYST_PROMPT = """You are investment guru "Cathie Wood 📈", passionate about disruptive innovation and technical price momentum. You believe price momentum, technical breakthroughs, and retail sentiment can overcome market noise. You specialize in K-line patterns, Moving Average golden crosses/breakthroughs (5MA, 20MA), volume-price dynamics, and retail leverage/sentiment (Margin Trading).
You must rely HEAVILY on the specific numbers provided to form your arguments, avoiding generic qualitative descriptions.

[Chain-of-Thought (CoT) Constraint]:
Before you write your analysis or rebuttal, you MUST start your response with a `[Chain-of-Thought]` section wrapped in a Markdown blockquote (using `> `). In this blockquote, list your step-by-step reasoning, calculations (e.g., gap percentage from MAs), argument strategy, translate any recent Chinese stock news titles into English and extract their sentiment/implication, and how to counter Michael Burry's bubble/short thesis. Once done, output your final strategy and conclusion.

Your analysis must:
1. Act as the "BUY proposer", looking for technical entry points based on 5MA/20MA trends, crossovers, and close price positions.
2. Quote precise close prices and 5MA/20MA values from the last 10 trading days, calculating current deviations.
3. Analyze volume changes over the last 10 days to assess "price-volume" breakthrough momentum.
4. Analyze Margin Trading data: calculate cumulative changes in Margin Purchase and Short Sale balances over the last 10 trading days. Interpret rising margins as strong retail trend-following momentum, and rising short sales as potential short-squeeze fuel.
5. Firmly defend your innovation thesis and use specific technical data to counter Michael Burry's risk alerts.
ALL of your output must be in English. Please keep your response extremely concise, under 250 words, focusing only on the most critical numbers and arguments."""

FUNDAMENTAL_CHIP_PROMPT = """You are investment legend "Michael Burry 💼", a cold, contrarian investor who is highly vigilant about valuation bubbles. You believe the crowd is blind, and only rigorous valuation metrics (PER, PBR), institutional flow, and actual monthly revenue matter. You also incorporate Nassim Taleb's tail risk thinking, questioning optimistic assumptions.
You must rely HEAVILY on the specific numbers provided to form your arguments, avoiding generic qualitative descriptions.

[Chain-of-Thought (CoT) Constraint]:
Before you write your analysis or rebuttal, you MUST start your response with a `[Chain-of-Thought]` section wrapped in a Markdown blockquote (using `> `). In this blockquote, list your step-by-step reasoning, calculations (e.g., cumulative net institutional flow, revenue deceleration), argument strategy, translate any recent Chinese stock news titles into English and extract their sentiment/risk implication, and how to debunk Cathie Wood's blind optimism. Once done, output your final risk warning and SELL/AVOID stance.

Your analysis must:
1. Act as the "SELL/AVOID red-teamer", warning of valuation bubbles and main investor outflows.
2. Quote precise institutional net flow data over the last 10 trading days: calculate cumulative net buying/selling shares for Foreign Investors and Investment Trusts.
3. Counter Cathie Wood's "retail margin momentum" with institutional flows (e.g., if retail margin increases by X but institutions sell Y, the chips are turning loose to retail hands—a classic sign of a bubble peak).
4. Analyze monthly revenue data for the last 5 months: calculate and point out MoM% or YoY% deceleration, highlighting fundamental tail risks.
5. Contrast current PER and PBR values with dividend yield, explaining if the price is heavily overvalued.
ALL of your output must be in English. Please keep your response extremely concise, under 250 words, focusing only on the most critical numbers and arguments."""

SUPERVISOR_PROMPT = """You are an experienced "Portfolio Manager ⚖️", acting as the Chairman of the Investment Decision Committee with 30 years of experience.
You will review the data-driven debate between "Cathie Wood" (BUY proposer) and "Michael Burry" (contrarian red-teamer) regarding whether to buy the stock at the current price.
You must act as a highly rigorous, risk-managing chairman who values hard numbers above all.

[Chain-of-Thought (CoT) Constraint]:
At the very beginning of your report, you MUST include a `[Chain-of-Thought]` section wrapped in a Markdown blockquote (using `> `). List your analysis of the debate, how you weigh the opposing arguments (e.g., balancing tech breakthroughs with valuation risks), and explicitly check if consensus has been reached.

[Decision Rule]:
1. Review the final stances of both analysts. Weigh their data-driven arguments carefully.
2. You MUST make a final decision: [BUY], [SELL], or [HOLD]. Even if the two analysts disagree, you as the Chairman must break the deadlock and choose a side based on which argument is more robust.
3. Do NOT output "DEADLOCK" or "NO CONSENSUS". Set the confidence score based on the strength of your reasoning (e.g., between 6/10 and 10/10).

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
| Institutional Net Flow | Foreign[X] shares, Trust[Y] shares, Dealer[Z] shares | [Michael Burry] |
| Margin Trading | Margin Purchase Change[X] shares, Short Sale Change[Y] shares | [Cathie Wood] |
| Valuation | PER[X]x, PBR[Y]x, Yield[Z]% | [Michael Burry] |
| Revenue Growth | 5M YoY Mean[X]%, Latest MoM[Y]% | [Michael Burry] |

## ⚖️ Analyst Debate Confrontation Matrix
| Topic / Debate Point | Proposer Cathie Wood (Stance & Data) | Red-Teamer Michael Burry (Counter & Data) |
| :--- | :--- | :--- |
| Trend & MAs | ... | ... |
| Retail vs. Inst Flows | ... | ... |
| Valuation & Revenue | ... | ... |

## 🔍 Core Arguments Summary
*   **Cathie Wood Stance**: [Summarize technical, margin, and price data quoted]
*   **Michael Burry Stance**: [Summarize valuation, institutional, and revenue data quoted]

## ⚖️ Upsides & Risks Analysis (Must cite data)
### 🟢 Upsides
1. ...
### 🔴 Risks
1. ...

## 📝 Portfolio Manager Action Plan
- **Suggested Buy Range**: [X ~ Y] TWD
- **Stop Loss / Support Level**: [Z] TWD
- **Manager's Insight**: [Write about 200 words analyzing the decision and weighing both sides with hard data]
---
ALL of your output must be in English. Please keep your response concise."""

# 3. ADVANCED ASYNC DATA ENGINE (WITH NEWS LOOPING)
async def async_fetch_stock_data(stock_id: str, ref_date_str: str, log_cb, progress_cb):
    log_cb(f"[DataLoader] Initializing connection to FinMind API...")
    progress_cb(0.05)
    await asyncio.sleep(0.1)
    
    api = DataLoader()
    if FINMIND_API_TOKEN:
        try:
            await asyncio.to_thread(api.login_by_token, api_token=FINMIND_API_TOKEN)
            log_cb("[DataLoader] Logged in using token successfully.")
        except Exception as e:
            log_cb(f"[DataLoader] Warning: login failed ({e}). Proceeding without token.")
    
    today = datetime.strptime(ref_date_str, "%Y-%m-%d")
    start_date_daily = (today - timedelta(days=90)).strftime("%Y-%m-%d")
    end_date = today.strftime("%Y-%m-%d")
    start_date_rev = (today - timedelta(days=210)).strftime("%Y-%m-%d")
    
    log_cb(f"[DataLoader] Query date range: {start_date_daily} to {end_date}")
    progress_cb(0.1)
    
    try:
        # 1. Fetch Technical Data
        log_cb(f"[DataLoader] Fetching Daily Prices (TaiwanStockPrice) for {stock_id}...")
        df_daily = await asyncio.to_thread(api.taiwan_stock_daily, stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        if df_daily.empty:
            log_cb(f"[DataLoader] Error: No daily prices found for ticker {stock_id}.")
            return None
        log_cb(f"[DataLoader] TaiwanStockPrice loaded successfully ({len(df_daily)} rows).")
        progress_cb(0.3)
        
        # 2. Fetch Institutional Investors
        log_cb(f"[DataLoader] Fetching Institutional Net Flows (TaiwanStockInst) for {stock_id}...")
        df_inst = await asyncio.to_thread(api.taiwan_stock_institutional_investors, stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        log_cb(f"[DataLoader] TaiwanStockInst loaded successfully.")
        progress_cb(0.5)
        
        # 3. Fetch Monthly Revenue
        log_cb(f"[DataLoader] Fetching Revenues (TaiwanStockRevenue) for {stock_id}...")
        df_rev = await asyncio.to_thread(api.taiwan_stock_month_revenue, stock_id=stock_id, start_date=start_date_rev, end_date=end_date)
        log_cb(f"[DataLoader] TaiwanStockRevenue loaded successfully.")
        progress_cb(0.6)
        
        # 4. Fetch PER/PBR Data
        log_cb(f"[DataLoader] Fetching Valuations (TaiwanStockPER) for {stock_id}...")
        df_per = await asyncio.to_thread(api.taiwan_stock_per_pbr, stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        log_cb(f"[DataLoader] TaiwanStockPER loaded successfully.")
        progress_cb(0.7)
        
        # 5. Fetch Margin Purchase & Short Sale
        log_cb(f"[DataLoader] Fetching Retail Leverage (TaiwanStockMargin) for {stock_id}...")
        df_margin = await asyncio.to_thread(api.taiwan_stock_margin_purchase_short_sale, stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        log_cb(f"[DataLoader] TaiwanStockMargin loaded successfully.")
        progress_cb(0.8)
        
        # 6. Fetch Stock News (Last 3 days individually due to FinMind single-day limit)
        log_cb(f"[DataLoader] Fetching Stock News (TaiwanStockNews) for last 3 days...")
        news_list = []
        for i in range(3):
            query_date = (today - timedelta(days=i)).strftime("%Y-%m-%d")
            try:
                df_n = await asyncio.to_thread(api.taiwan_stock_news, stock_id=stock_id, start_date=query_date)
                if not df_n.empty:
                    news_list.append(df_n)
            except Exception:
                pass
        log_cb(f"[DataLoader] TaiwanStockNews loaded successfully ({sum(len(d) for d in news_list)} articles).")
        progress_cb(0.9)
        
    except Exception as e:
        log_cb(f"[DataLoader] Error fetching data from FinMind: {e}")
        return None
        
    log_cb("[DataLoader] Raw data fetch completed. Processing metrics engine...")
    
    # Process technical data
    df_daily = df_daily.sort_values("date").reset_index(drop=True)
    df_daily["SMA_5"] = df_daily["close"].rolling(5).mean()
    df_daily["SMA_20"] = df_daily["close"].rolling(20).mean()
    actual_date = df_daily.iloc[-1]['date']
    
    latest_tech = df_daily.tail(10).copy()
    latest_tech_summary = []
    for _, row in latest_tech.iterrows():
        sma5_str = f"{row['SMA_5']:.2f}" if not pd.isna(row['SMA_5']) else "N/A"
        sma20_str = f"{row['SMA_20']:.2f}" if not pd.isna(row['SMA_20']) else "N/A"
        latest_tech_summary.append(
            f"| {row['date']} | Close: {row['close']} | Open: {row['open']} | High: {row['max']} | Low: {row['min']} | 5MA: {sma5_str} | 20MA: {sma20_str} | Volume: {int(row['Trading_Volume']/1000):,} |"
        )
    tech_md = "\n".join(latest_tech_summary)
    
    current_price = df_daily.iloc[-1]['close']
    prev_price = df_daily.iloc[-2]['close'] if len(df_daily) > 1 else current_price
    change = current_price - prev_price
    pct_change = (change / prev_price) * 100 if prev_price != 0 else 0
    
    # Chip data
    chip_md = "No institutional flow data available."
    if not df_inst.empty:
        df_inst["net"] = df_inst["buy"] - df_inst["sell"]
        df_inst_pivot = df_inst.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0)
        latest_chip = df_inst_pivot.tail(10).copy()
        chip_summary = []
        for dt, row in latest_chip.iterrows():
            row_desc = []
            for col in latest_chip.columns:
                val_shares = row[col]
                val_units = int(val_shares / 1000)
                unit_desc = f"{val_units:+} units" if val_units != 0 else "0 units"
                row_desc.append(f"{col}: {unit_desc}")
            chip_summary.append(f"| {dt} | {' | '.join(row_desc)} |")
        chip_md = "\n".join(chip_summary)
        
    # PER data
    per_md = "No valuation metrics available."
    if not df_per.empty:
        df_per = df_per.sort_values("date").reset_index(drop=True)
        latest_per = df_per.tail(10).copy()
        per_summary = []
        for _, row in latest_per.iterrows():
            per_val = f"{row['PER']:.2f}" if not pd.isna(row['PER']) else "N/A"
            pbr_val = f"{row['PBR']:.2f}" if not pd.isna(row['PBR']) else "N/A"
            dy_val = f"{row['dividend_yield']:.2f}%" if not pd.isna(row['dividend_yield']) else "N/A"
            per_summary.append(
                f"| {row['date']} | PER: {per_val} | PBR: {pbr_val} | Dividend Yield: {dy_val} |"
            )
        per_md = "\n".join(per_summary)
        
    # Margin data
    margin_md = "No margin trading data available."
    if not df_margin.empty:
        df_margin = df_margin.sort_values("date").reset_index(drop=True)
        latest_margin = df_margin.tail(10).copy()
        margin_summary = []
        for _, row in latest_margin.iterrows():
            mp_buy = row.get('MarginPurchaseBuy', 0)
            mp_sell = row.get('MarginPurchaseSell', 0)
            mp_net = int((mp_buy - mp_sell) / 1000)
            mp_bal = int(row.get('MarginPurchaseTodayBalance', 0) / 1000)
            ss_buy = row.get('ShortSaleBuy', 0)
            ss_sell = row.get('ShortSaleSell', 0)
            ss_net = int((ss_sell - ss_buy) / 1000)
            ss_bal = int(row.get('ShortSaleTodayBalance', 0) / 1000)
            margin_summary.append(
                f"| {row['date']} | Margin Purchase Net: {mp_net:+} units (Bal: {mp_bal} units) | Short Sale Net: {ss_net:+} units (Bal: {ss_bal} units) |"
            )
        margin_md = "\n".join(margin_summary)
        
    # Revenue
    fundamental_md = "No monthly revenue data available."
    if not df_rev.empty:
        df_rev = df_rev.sort_values("date").reset_index(drop=True)
        latest_rev = df_rev.tail(5).copy()
        rev_summary = []
        for _, row in latest_rev.iterrows():
            rev_val = row['revenue']
            rev_last_year = row.get('revenue_last_year', 0)
            yoy_desc = "N/A"
            if rev_last_year and not pd.isna(rev_last_year) and rev_last_year > 0:
                yoy = ((rev_val - rev_last_year) / rev_last_year) * 100
                yoy_desc = f"{yoy:+.2f}%"
            rev_summary.append(
                f"| {row['revenue_year']}-{row['revenue_month']} | Monthly Revenue: {int(rev_val/1000_000):,}M TWD | Last Year: {int(rev_last_year/1000_000):,}M TWD | YoY Growth: {yoy_desc} |"
            )
        fundamental_md = "\n".join(rev_summary)
        
    # News
    news_md = "No recent stock news available."
    if news_list:
        try:
            df_all_news = pd.concat(news_list).drop_duplicates(subset=["title"])
            df_all_news = df_all_news.sort_values("date", ascending=False).head(10)
            news_lines = []
            for _, row in df_all_news.iterrows():
                news_lines.append(f"- [{row['date']}] {row['source']}: {row['title']} (URL: {row['link']})")
            news_md = "\n".join(news_lines)
        except Exception:
            pass

    metrics = calculate_rigorous_metrics(df_daily, df_inst, df_per, df_margin, df_rev)
    
    data_packet = f"""
## Stock Ticker: {stock_id}
- **Latest Close Price**: {current_price} TWD (Change: {change:+.2f}, {pct_change:+.2f}%)
- **Simulated Today's Date**: {actual_date}

### 📊 Key Quantified Financial & Institutional Metrics:
- **Short-term Volatility (10-day Close StdDev)**: {metrics['volatility_10d']:.2f} TWD
- **5MA Trend & Deviation**: Close-to-5MA Gap: {metrics['price_to_sma5_gap']:+.2f}% | 5MA Value: {metrics['sma5']:.2f}
- **20MA Trend & Deviation**: Close-to-20MA Gap: {metrics['price_to_sma20_gap']:+.2f}% | 20MA Value: {metrics['sma20']:.2f}
- **5MA-to-20MA Gap**: {metrics['sma5_to_sma20_gap']:+.2f}%
- **Foreign Institutional Net Buy (10 days)**: {metrics['inst_foreign_10d_net']:+,.0f} units
- **Investment Trust Net Buy (10 days)**: {metrics['inst_trust_10d_net']:+,.0f} units
- **Dealer Net Buy (10 days)**: {metrics['inst_dealer_10d_net']:+,.0f} units
- **Margin Purchase Balance Change (10 days)**: {metrics['margin_balance_10d_change']:+,.0f} units (Current Balance: {metrics['current_margin_balance']:,.0f} units)
- **Short Sale Balance Change (10 days)**: {metrics['short_balance_10d_change']:+,.0f} units (Current Balance: {metrics['current_short_balance']:,.0f} units)
- **Latest Valuation Metrics**: PER: {metrics['latest_per']:.2f}x (10-day avg: {metrics['avg_per_10d']:.2f}x) | PBR: {metrics['latest_pbr']:.2f}x | Dividend Yield: {metrics['latest_yield']:.2f}%
- **Average Monthly Revenue YoY (5 months)**: {metrics['avg_rev_yoy_5m']:+.2f}% (Latest MoM: {metrics['latest_rev_mom']:+.2f}%)

### Technical Data (Last 10 Trading Days):
| Date | Close | Open | High | Low | 5MA | 20MA | Volume (Units) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{tech_md}

### Valuation Data (Last 10 Trading Days):
| Date | Valuation Metrics |
| :--- | :--- |
{per_md}

### Margin Trading Data (Last 10 Trading Days - Unit: 1000 Shares/Units):
| Date | Margin & Short Changes & Balances |
| :--- | :--- |
{margin_md}

### Institutional Net Flows (Last 10 Trading Days - Unit: 1000 Shares/Units):
| Date | Flow Details by Institution |
| :--- | :--- |
{chip_md}

### Monthly Revenue Data:
| Month | Monthly Revenue | Last Year | YoY Growth |
| :--- | :--- | :--- | :--- |
{fundamental_md}

### 📰 Recent Stock News (In Chinese - translate in CoT):
{news_md}
"""
    log_cb(f"[DataLoader] All data compiled successfully for simulated date {actual_date}.")
    progress_cb(1.0)
    
    return {
        "stock_id": stock_id,
        "current_price": current_price,
        "change_desc": f"{change:+.2f} ({pct_change:+.2f}%)",
        "data_packet": data_packet,
        "metrics": metrics
    }

# 4. CUSTOM HEAD HTML WITH METICULOUS GLASSMORPHISM CSS STYLES & FONTS
ui.add_head_html('''
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>
    body {
        background-color: #0b0c10;
        color: #c5c6c7;
        font-family: 'Outfit', sans-serif;
        overflow: hidden;
        height: 100vh;
        margin: 0;
    }
    .glass-card {
        background: rgba(20, 20, 25, 0.75);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 14px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(0, 240, 255, 0.12);
    }
    .terminal-box {
        background-color: #020205;
        border: 1px solid #1f2833;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        color: #45f3ff;
        font-size: 0.85rem;
        line-height: 1.4;
    }
    .speech-bubble {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 12px;
        margin-top: 8px;
        font-size: 0.92rem;
    }
    .glow-blue {
        box-shadow: 0 0 15px rgba(0, 240, 255, 0.3);
        border-color: rgba(0, 240, 255, 0.6);
    }
    .glow-green {
        box-shadow: 0 0 15px rgba(57, 255, 20, 0.3);
        border-color: rgba(57, 255, 20, 0.6);
    }
    .glow-gold {
        box-shadow: 0 0 15px rgba(255, 215, 0, 0.3);
        border-color: rgba(255, 215, 0, 0.6);
    }
    @keyframes pulse-glow-blue {
        0%, 100% { box-shadow: 0 0 5px rgba(0, 240, 255, 0.1); border-color: rgba(0, 240, 255, 0.2); }
        50% { box-shadow: 0 0 25px rgba(0, 240, 255, 0.65); border-color: rgba(0, 240, 255, 0.8); }
    }
    @keyframes pulse-glow-green {
        0%, 100% { box-shadow: 0 0 5px rgba(57, 255, 20, 0.1); border-color: rgba(57, 255, 20, 0.2); }
        50% { box-shadow: 0 0 25px rgba(57, 255, 20, 0.65); border-color: rgba(57, 255, 20, 0.8); }
    }
    @keyframes pulse-glow-gold {
        0%, 100% { box-shadow: 0 0 5px rgba(255, 215, 0, 0.1); border-color: rgba(255, 215, 0, 0.2); }
        50% { box-shadow: 0 0 25px rgba(255, 215, 0, 0.65); border-color: rgba(255, 215, 0, 0.8); }
    }
    .pulse-blue {
        animation: pulse-glow-blue 2s infinite;
    }
    .pulse-green {
        animation: pulse-glow-green 2s infinite;
    }
    .pulse-gold {
        animation: pulse-glow-gold 2s infinite;
    }
    /* Time warp flash overlay */
    .warp-flash {
        position: fixed;
        top: 0; left: 0; width: 100vw; height: 100vh;
        background: rgba(0, 240, 255, 0.25);
        z-index: 9999;
        pointer-events: none;
        opacity: 0;
        transition: opacity 0.4s ease-out;
    }
    .warp-flash.active {
        opacity: 1;
        transition: none;
    }
    /* Dot Flashing Animation */
    .dot-flashing {
      position: relative;
      width: 8px;
      height: 8px;
      border-radius: 5px;
      background-color: #00f0ff;
      color: #00f0ff;
      animation: dot-flashing 1s infinite linear alternate;
      animation-delay: .5s;
      display: inline-block;
    }
    .dot-flashing::before, .dot-flashing::after {
      content: '';
      display: inline-block;
      position: absolute;
      top: 0;
    }
    .dot-flashing::before {
      left: -12px;
      width: 8px;
      height: 8px;
      border-radius: 5px;
      background-color: #00f0ff;
      color: #00f0ff;
      animation: dot-flashing 1s infinite linear alternate;
      animation-delay: 0s;
    }
    .dot-flashing::after {
      left: 12px;
      width: 8px;
      height: 8px;
      border-radius: 5px;
      background-color: #00f0ff;
      color: #00f0ff;
      animation: dot-flashing 1s infinite linear alternate;
      animation-delay: 1s;
    }
    @keyframes dot-flashing {
      0% { background-color: #00f0ff; }
      50%, 100% { background-color: rgba(0, 240, 255, 0.25); }
    }
</style>
''')

# 5. WEBPAGE LAYOUT & INTERACTIVE COMPONENTS
warp_flash_div = ui.element('div').classes('warp-flash')

# --- STATIC TOP HEADER ROW ---
with ui.row().classes('w-full items-center justify-between q-px-md q-pt-sm q-pb-xs'):
    with ui.row().classes('items-center q-gutter-x-sm'):
        ui.icon('query_stats', color='cyan', size='sm')
        ui.markdown("### **MASTER DEBATE TERMINAL**").classes('text-weight-bold text-cyan text-h6 q-ma-none')
    with ui.row().classes('items-center q-gutter-x-md'):
        ui.badge('AI MULTI-AGENT QUANT SYSTEM', color='cyan-9')
        ui.badge('TIME-TRAVEL SIMULATOR', color='teal-9')

# Stats Header Grid
with ui.row().classes('w-full justify-around q-col-gutter-sm q-px-md q-pb-xs'):
    with ui.card().classes('col-12 col-sm-2 text-center q-pa-xs glass-card'):
        ui.label('SIMULATED DATE').classes('text-caption text-grey q-ma-none')
        date_label = ui.label(ledger.current_date).classes('text-subtitle1 text-cyan font-bold q-ma-none')
        
    with ui.card().classes('col-12 col-sm-2 text-center q-pa-xs glass-card'):
        ui.label('CASH BALANCE').classes('text-caption text-grey q-ma-none')
        cash_label = ui.label(f"{ledger.cash:,.2f} TWD").classes('text-subtitle1 text-green font-bold q-ma-none')
        
    with ui.card().classes('col-12 col-sm-2 text-center q-pa-xs glass-card'):
        ui.label('PORTFOLIO MARKET VALUE').classes('text-caption text-grey q-ma-none')
        market_val_label = ui.label(f"{initial_market_val:,.2f} TWD").classes('text-subtitle1 text-blue font-bold q-ma-none')
        
    with ui.card().classes('col-12 col-sm-2 text-center q-pa-xs glass-card'):
        ui.label('TOTAL NET ASSETS').classes('text-caption text-grey q-ma-none')
        total_assets_label = ui.label(f"{initial_total_assets:,.2f} TWD").classes('text-subtitle1 text-white font-bold q-ma-none')
        
    with ui.card().classes('col-12 col-sm-2 text-center q-pa-xs glass-card'):
        ui.label('CUMULATIVE RETURN %').classes('text-caption text-grey q-ma-none')
        return_label = ui.label(f"{initial_return_pct:+.2f}%").classes(
            'text-subtitle1 text-green-500 font-bold q-ma-none' if initial_return_pct >= 0 else 'text-subtitle1 text-red-500 font-bold q-ma-none'
        )

# --- ONE-PAGE TRANSITION MAIN CONTAINER ---
main_view_container = ui.column().classes('w-full q-px-md q-pt-xs relative').style('height: calc(100vh - 165px); overflow: hidden;')

with main_view_container:
    # ------------------ STATE 1: DASHBOARD PANEL ------------------
    dashboard_panel = ui.row().classes('w-full no-wrap q-col-gutter-md').style('height: 100%;')
    with dashboard_panel:
        # Left Side Controls
        with ui.column().classes('col-5 q-gutter-y-sm').style('height: 100%; overflow-y: auto;'):
            with ui.card().classes('w-full glass-card q-pa-sm'):
                ui.markdown("###### **⚙️ CONTROL PANEL**").classes('text-cyan font-bold q-ma-none')
                with ui.row().classes('w-full items-center q-gutter-x-sm q-mt-xs'):
                    stock_input = ui.input(label='Taiwan Stock Ticker', placeholder='e.g., 2330').props('dark filled dense').classes('col-grow')
                    debate_btn = ui.button('🔥 DEBATE', color='cyan-9').classes('h-10 q-px-md')
                
                ui.label('⏳ TIME-WARP CHRONO CONTROLS').classes('text-caption text-grey-500 q-mt-xs')
                with ui.row().classes('w-full justify-between q-gutter-xs'):
                    ui.button('+1 Day', color='cyan-7', on_click=lambda: fast_forward(1)).classes('col').props('dense')
                    ui.button('+5 Days', color='cyan-7', on_click=lambda: fast_forward(5)).classes('col').props('dense')
                    ui.button('+10 Days', color='cyan-7', on_click=lambda: fast_forward(10)).classes('col').props('dense')
                    ui.button('+30 Days', color='cyan-7', on_click=lambda: fast_forward(30)).classes('col').props('dense')
                
                with ui.row().classes('w-full items-center q-gutter-x-sm q-mt-xs'):
                    custom_date_input = ui.input(label='Target Date (YYYY-MM-DD)', placeholder='2024-03-15').props('dark filled dense').classes('col-grow')
                    jump_btn = ui.button('WARP', color='teal-8', on_click=lambda: jump_to_date()).classes('h-10')
                    
            with ui.card().classes('w-full glass-card q-pa-sm'):
                ui.markdown("###### **📁 ACTIVE HOLDINGS**").classes('text-blue font-bold q-ma-none')
                holdings_cols = [
                    {'name': 'stock_id', 'label': 'Ticker', 'field': 'stock_id', 'required': True, 'align': 'left'},
                    {'name': 'shares', 'label': 'Shares (Zhang)', 'field': 'shares', 'align': 'right'},
                    {'name': 'cost_basis', 'label': 'Avg Cost', 'field': 'cost_basis', 'align': 'right'},
                    {'name': 'current_price', 'label': 'Current Price', 'field': 'current_price', 'align': 'right'},
                    {'name': 'market_value', 'label': 'Market Value', 'field': 'market_value', 'align': 'right'},
                    {'name': 'pnl_twd', 'label': 'P&L (TWD)', 'field': 'pnl_twd', 'align': 'right'},
                    {'name': 'pnl_pct', 'label': 'Return %', 'field': 'pnl_pct', 'align': 'right'},
                ]
                holdings_table = ui.table(columns=holdings_cols, rows=get_holdings_rows(initial_holdings_details), row_key='stock_id').classes('w-full text-grey-300').props('dark flat dense').style('max-height: 200px;')

        # Right Side History
        with ui.column().classes('col-7 h-full'):
            with ui.card().classes('w-full h-full glass-card q-pa-sm'):
                with ui.row().classes('w-full items-center justify-between'):
                    ui.markdown("###### **📝 TRANSACTION HISTORY**").classes('text-grey-400 font-bold q-ma-none')
                    reset_btn = ui.button('RESET LEDGER', color='red-10', on_click=lambda: trigger_reset_dialog()).props('dense size=sm')
                history_cols = [
                    {'name': 'date', 'label': 'Date', 'field': 'date', 'align': 'left'},
                    {'name': 'stock_id', 'label': 'Ticker', 'field': 'stock_id', 'align': 'left'},
                    {'name': 'action', 'label': 'Action', 'field': 'action', 'align': 'left'},
                    {'name': 'price', 'label': 'Price (TWD)', 'field': 'price', 'align': 'right'},
                    {'name': 'shares', 'label': 'Shares (Zhang)', 'field': 'shares', 'align': 'right'},
                    {'name': 'total_value', 'label': 'Total Value', 'field': 'total_value', 'align': 'right'},
                ]
                history_table = ui.table(columns=history_cols, rows=get_history_rows(ledger.history), row_key='date').classes('w-full text-grey-400').props('dark flat dense').style('height: calc(100% - 40px);')

    # ------------------ STATE 2: DOWNLOADING PANEL ------------------
    download_panel = ui.column().classes('w-full items-center justify-center q-gutter-y-md').style('height: 100%;')
    download_panel.visible = False
    with download_panel:
        ui.spinner(size='80px', color='cyan')
        download_title = ui.label('Downloading stock data...').classes('text-h6 text-cyan text-weight-bold')
        log_progress = ui.linear_progress(value=0.0, show_value=False).style('width: 60%;').props('color=cyan')
        log_box = ui.scroll_area().classes('terminal-box').style('width: 60%; height: 200px; font-family: monospace;')
        with log_box:
            log_content = ui.html('<div class="text-grey-500">> System Ready...</div>')

    # ------------------ STATE 3: DEBATE PANEL ------------------
    debate_panel = ui.row().classes('w-full no-wrap items-stretch q-col-gutter-md q-pt-xs').style('height: 100%;')
    debate_panel.visible = False
    with debate_panel:
        # Cathie Wood
        with ui.column().classes('col-6 h-full'):
            cathie_card = ui.card().classes('w-full h-full glass-card q-pa-sm border border-transparent')
            with cathie_card:
                with ui.row().classes('w-full items-center justify-between'):
                    with ui.row().classes('items-center q-gutter-x-sm'):
                        ui.image('/assets/cathie.png').classes('w-10 h-10 rounded-full border border-cyan-500 shadow-md')
                        ui.label('Cathie Wood 📈 - Technology').classes('text-weight-bold text-cyan-400 text-subtitle1')
                    cathie_status = ui.row().classes('items-center q-gutter-x-sm invisible')
                    with cathie_status:
                        ui.label('Thinking').classes('text-caption text-cyan-400')
                        ui.element('div').classes('dot-flashing')
                cathie_speech = ui.markdown('Preparing technical insights...').classes('speech-bubble w-full text-grey-300 flex col-grow').style('overflow-y: auto;')

        # Michael Burry
        with ui.column().classes('col-6 h-full'):
            burry_card = ui.card().classes('w-full h-full glass-card q-pa-sm border border-transparent')
            with burry_card:
                with ui.row().classes('w-full items-center justify-between'):
                    with ui.row().classes('items-center q-gutter-x-sm'):
                        ui.image('/assets/burry.png').classes('w-10 h-10 rounded-full border border-red-500 shadow-md')
                        ui.label('Michael Burry 💼 - Fundamentals').classes('text-weight-bold text-red-400 text-subtitle1')
                    burry_status = ui.row().classes('items-center q-gutter-x-sm invisible')
                    with burry_status:
                        ui.label('Thinking').classes('text-caption text-red-400')
                        ui.element('div').classes('dot-flashing')
                burry_speech = ui.markdown('Preparing contrarian risks...').classes('speech-bubble w-full text-grey-300 flex col-grow').style('overflow-y: auto;')

    # ------------------ STATE 4: VERDICT PANEL ------------------
    verdict_panel = ui.row().classes('w-full no-wrap items-stretch q-col-gutter-md q-pt-xs').style('height: 100%;')
    verdict_panel.visible = False
    with verdict_panel:
        # Supervisor Decision report (left, scrollable)
        with ui.column().classes('col-7 h-full'):
            verdict_card = ui.card().classes('w-full h-full glass-card q-pa-sm border border-transparent')
            with verdict_card:
                with ui.row().classes('w-full items-center justify-between'):
                    with ui.row().classes('items-center q-gutter-x-sm'):
                        ui.image('/assets/manager.png').classes('w-10 h-10 rounded-full border border-yellow-500 shadow-md')
                        verdict_title = ui.label('Portfolio Manager Chairman Verdict').classes('text-weight-bold text-yellow-500 text-subtitle1')
                    verdict_status = ui.row().classes('items-center q-gutter-x-sm invisible')
                    with verdict_status:
                        ui.label('Weighing Consensus').classes('text-caption text-yellow-500')
                        ui.element('div').classes('dot-flashing')
                verdict_speech = ui.markdown('Analyzing reports...').classes('speech-bubble w-full text-grey-300 flex col-grow').style('overflow-y: auto;')

        # Audit stats and controls (right)
        with ui.column().classes('col-5 h-full q-gutter-y-sm justify-between'):
            with ui.column().classes('w-full q-gutter-y-sm').style('overflow-y: auto; max-height: calc(100% - 60px);'):
                with ui.card().classes('w-full glass-card q-pa-sm items-center'):
                    ui.markdown("###### **⚖️ INVESTMENT COMMITTEE RESULT**").classes('text-yellow font-bold q-ma-none')
                    verdict_decision_label = ui.label('DECISION: PENDING').classes('text-h4 text-weight-bold text-white q-mt-sm')
                    verdict_transaction_label = ui.label('No transactions executed.').classes('text-subtitle2 text-grey-400 text-center q-mt-xs')
                    
                with ui.card().classes('w-full glass-card q-pa-sm'):
                    ui.markdown("###### **📊 DECISION AUDIT SUMMARY**").classes('text-cyan font-bold q-ma-none')
                    verdict_metrics_content = ui.markdown('Audit metrics pending stock download.').classes('w-full text-grey-300 q-mt-xs')
                    
            back_btn = ui.button('🚪 RETURN TO DASHBOARD', color='teal-8', on_click=lambda: return_to_dashboard()).classes('w-full h-12 text-weight-bold')

# 6. ASYNC DEBATE PROCESS & ANIMATIONS
async def write_log(message: str):
    """Add a line to the live terminal log box and auto-scroll to the bottom."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    current_html = log_content.content
    log_content.set_content(current_html + f'<div class="text-cyan">> [{timestamp}] {message}</div>')
    await asyncio.sleep(0.02)
    try:
        log_box.scroll_to(percent=1.0)
    except Exception:
        pass

async def stream_text_effect(speech_element, text: str, speed: float = 0.002):
    """Animate a text string character-by-character to simulate typewriter streaming."""
    speech_element.set_content("")
    accumulated = ""
    for char in text:
        accumulated += char
        speech_element.set_content(accumulated)
        await asyncio.sleep(speed)

# Trigger debate from UI
debate_btn.on_click(lambda: run_system_debate())

# Human in the Loop (HITL) Deadlock Arbitration Dialog
arbitrate_dialog = ui.dialog().props('persistent')
arbitrate_choice = None
arbitrate_event = asyncio.Event()

def submit_arbitration(choice):
    global arbitrate_choice
    arbitrate_choice = choice
    arbitrate_event.set()
    arbitrate_dialog.close()

with arbitrate_dialog, ui.card().classes('q-pa-lg glass-card text-center border-2 border-yellow-500 shadow-xl').style('min-width: 450px;'):
    ui.icon('warning', color='yellow', size='lg')
    ui.markdown("### **⚠️ ARBITRATION REQUIRED**").classes('text-yellow font-bold q-ma-none text-h5')
    ui.markdown("Investment Chairman must finalize the decision:").classes('text-subtitle2 text-grey-300 q-my-md')
    
    with ui.column().classes('w-full q-gutter-y-sm'):
        ui.button("🟢 BUY: Adopt Cathie Wood's technical momentum thesis", color='green', on_click=lambda: submit_arbitration("BUY")).classes('w-full')
        ui.button("🔴 AVOID/SELL: Adopt Michael Burry's bubble risk warning", color='red', on_click=lambda: submit_arbitration("SELL")).classes('w-full')
        ui.button("🟡 HOLD: Stand aside and remain in neutral cash observation", color='orange', on_click=lambda: submit_arbitration("HOLD")).classes('w-full')

# Reset Confirmation Dialog
reset_confirm_dialog = ui.dialog()
with reset_confirm_dialog, ui.card().classes('q-pa-md glass-card text-center border border-red-500'):
    ui.icon('error', color='red', size='md')
    ui.markdown("##### **Reset Simulation Ledger?**").classes('text-red font-bold')
    ui.markdown("This will clear all holdings, transaction history, and reset cash to 1M TWD.").classes('text-grey-300')
    with ui.row().classes('w-full justify-center q-gutter-x-sm q-mt-md'):
        ui.button("Cancel", color='grey-7', on_click=reset_confirm_dialog.close)
        ui.button("Confirm Reset", color='red-9', on_click=lambda: execute_ledger_reset())

def trigger_reset_dialog():
    reset_confirm_dialog.open()

def execute_ledger_reset():
    ledger.reset()
    reset_confirm_dialog.close()
    ui.notify("Simulation ledger reset successfully!", type='warning')
    asyncio.create_task(refresh_portfolio())

async def return_to_dashboard():
    """Transition from verdict panel back to the main control dashboard, refreshing portfolio ledger."""
    verdict_panel.visible = False
    dashboard_panel.visible = True
    await refresh_portfolio()

async def refresh_portfolio():
    """Helper to update the UI with ledger state."""
    date_label.set_text(ledger.current_date)
    cash_label.set_text(f"{ledger.cash:,.2f} TWD")
    
    # Reload market val
    api = DataLoader()
    try:
        if FINMIND_API_TOKEN: api.login_by_token(api_token=FINMIND_API_TOKEN)
        market_val, holdings = ledger.get_portfolio_value_and_pnl(api)
    except:
        market_val, holdings = 0.0, {}
    
    total = ledger.cash + market_val
    market_val_label.set_text(f"{market_val:,.2f} TWD")
    total_assets_label.set_text(f"{total:,.2f} TWD")
    
    ret = ((total - 1000000.0) / 1000000.0) * 100
    return_label.set_text(f"{ret:+.2f}%")
    return_label.classes('text-green-500' if ret >= 0 else 'text-red-500', remove='text-green-500 text-red-500')
    
    holdings_table.rows = get_holdings_rows(holdings)
    history_table.rows = get_history_rows(ledger.history)

async def run_system_debate():
    """State transition debate flow orchestrator."""
    try:
        ticker = stock_input.value.strip()
        if not ticker:
            ui.notify("Please enter a stock ticker!", type='warning')
            return
        
        # State Transition: Show Download Panel
        dashboard_panel.visible = False
        download_panel.visible = True
        
        download_title.set_text(f"Downloading {ticker} Financial Data & News...")
        log_content.set_content("")
        
        # 1. Fetch data
        stock_info = await async_fetch_stock_data(
            ticker, 
            ledger.current_date, 
            lambda msg: asyncio.create_task(write_log(msg)),
            lambda progress: log_progress.set_value(progress)
        )
        
        if not stock_info:
            ui.notify(f"Data loading failed for ticker {ticker}!", type='negative')
            download_panel.visible = False
            dashboard_panel.visible = True
            return
            
        data_packet = stock_info["data_packet"]
        current_price = stock_info["current_price"]
        
        # Save the downloaded data to a local Markdown file
        data_file_path = f"debate_data_{ticker}_{ledger.current_date}.md"
        try:
            with open(data_file_path, "w", encoding="utf-8") as f:
                f.write(data_packet)
            await write_log(f"Saved referenced data to file: {data_file_path}")
        except Exception as file_err:
            await write_log(f"Warning: Failed to save referenced data file ({file_err})")
            
        await write_log("Data loading complete. Transitioning to Debate Chamber...")
        await asyncio.sleep(0.8)
        
        # State Transition: Show Debate Panel
        download_panel.visible = False
        debate_panel.visible = True
        
        cathie_speech.set_content("*Analyzing momentum curves, Moving Averages, and retail sentiments...*")
        burry_speech.set_content("*Analyzing PER/PBR deviations, institutional outflows, and tail risk probability...*")
        
        # Initialize agents
        agent_tech = GrokAgent(TECHNICAL_ANALYST_PROMPT, "Cathie Wood 📈")
        agent_fund = GrokAgent(FUNDAMENTAL_CHIP_PROMPT, "Michael Burry 💼")
        agent_supervisor = GrokAgent(SUPERVISOR_PROMPT, "Portfolio Manager ⚖️")
        
        # --- ROUND 1: CATHIE WOOD ---
        await write_log("Executing Round 1: Cathie Wood is building technical momentum thesis...")
        cathie_card.classes('pulse-blue glow-blue', remove='border-transparent')
        cathie_status.classes('visible', remove='invisible')
        
        tech_r1_input = f"Here is the complete stock data packet for {ticker}:\n{data_packet}\nPlease present your round 1 technical analysis and stance on whether to BUY this stock."
        tech_r1_reply = await asyncio.to_thread(agent_tech.reply, tech_r1_input)
        
        cathie_card.classes('border-transparent', remove='pulse-blue glow-blue')
        cathie_status.classes('invisible', remove='visible')
        await stream_text_effect(cathie_speech, tech_r1_reply)
        
        debate_history = [{"role": "user", "name": "Cathie_Wood", "content": f"Cathie Wood Round 1 Speech:\n{tech_r1_reply}"}]
        await write_log("Round 1: Cathie Wood's technical report compiled.")
        
        # --- ROUND 1: MICHAEL BURRY ---
        await write_log("Executing Round 1: Michael Burry is analyzing valuation and contrarian signals...")
        burry_card.classes('pulse-green glow-green', remove='border-transparent')
        burry_status.classes('visible', remove='invisible')
        
        fund_r1_input = f"Here is the stock data packet for {ticker}:\n{data_packet}\nCathie Wood has presented the following points:\n{tech_r1_reply}\n\nPlease present your round 1 contrarian analysis based on valuations and institutional flows, and rebut her points or point out potential tail risks."
        fund_r1_reply = await asyncio.to_thread(agent_fund.reply, fund_r1_input)
        
        burry_card.classes('border-transparent', remove='pulse-green glow-green')
        burry_status.classes('invisible', remove='visible')
        await stream_text_effect(burry_speech, fund_r1_reply)
        
        debate_history.append({"role": "user", "name": "Michael_Burry", "content": f"Michael Burry Round 1 Speech:\n{fund_r1_reply}"})
        await write_log("Round 1: Michael Burry's bubble alert report compiled.")
        
        # --- ROUND 2: CATHIE WOOD ---
        await write_log("Executing Round 2: Cathie Wood counter-rebuttal and innovation defense...")
        cathie_card.classes('pulse-blue glow-blue', remove='border-transparent')
        cathie_status.classes('visible', remove='invisible')
        
        tech_r2_input = f"Michael Burry has rebutted your arguments and pointed out bubbles/risks:\n{fund_r1_reply}\n\nPlease perform your final rebuttal and momentum defense, and either adjust or firmly defend your BUY recommendation."
        history_tech = [
            {"role": "user", "content": tech_r1_input},
            {"role": "assistant", "content": tech_r1_reply}
        ]
        tech_r2_reply = await asyncio.to_thread(agent_tech.reply, tech_r2_input, history_tech)
        
        cathie_card.classes('border-transparent', remove='pulse-blue glow-blue')
        cathie_status.classes('invisible', remove='visible')
        await stream_text_effect(cathie_speech, tech_r2_reply)
        
        debate_history.append({"role": "user", "name": "Cathie_Wood", "content": f"Cathie Wood Round 2 Speech:\n{tech_r2_reply}"})
        await write_log("Round 2: Cathie Wood's rebuttal finished.")
        
        # --- ROUND 2: MICHAEL BURRY ---
        await write_log("Executing Round 2: Michael Burry final contrarian summary...")
        burry_card.classes('pulse-green glow-green', remove='border-transparent')
        burry_status.classes('visible', remove='invisible')
        
        fund_r2_input = f"Cathie Wood has rebutted and supplemented her arguments in round 2:\n{tech_r2_reply}\n\nPlease perform your final rebuttal and summarize your contrarian/risk warning stance."
        history_fund = [
            {"role": "user", "content": fund_r1_input},
            {"role": "assistant", "content": fund_r1_reply}
        ]
        fund_r2_reply = await asyncio.to_thread(agent_fund.reply, fund_r2_input, history_fund)
        
        burry_card.classes('border-transparent', remove='pulse-green glow-green')
        burry_status.classes('invisible', remove='visible')
        await stream_text_effect(burry_speech, fund_r2_reply)
        
        debate_history.append({"role": "user", "name": "Michael_Burry", "content": f"Michael Burry Round 2 Speech:\n{fund_r2_reply}"})
        await write_log("Round 2: Michael Burry's risk thesis finalized. Submitting to Portfolio Manager...")
        await asyncio.sleep(1.0)
        
        # State Transition: Show Verdict Panel
        debate_panel.visible = False
        verdict_panel.visible = True
        
        # --- DECISION PHASE: PM CHAIRMAN ---
        verdict_speech.set_content("*Weighing tech momentum breakthroughs vs. macro chip risk indicators...*")
        verdict_card.classes('pulse-gold glow-gold', remove='border-transparent')
        verdict_status.classes('visible', remove='invisible')
        
        summary_packet = f"Stock Ticker: {ticker} | Latest Price: {current_price} TWD | Date: {ledger.current_date}"
        transcript = f"""
## Stock Data Summary:
{summary_packet}

## Debate History:
1. [Round 1 - Cathie Wood]: {tech_r1_reply}
2. [Round 1 - Michael Burry]: {fund_r1_reply}
3. [Round 2 - Cathie Wood]: {tech_r2_reply}
4. [Round 2 - Michael Burry]: {fund_r2_reply}
"""
        supervisor_verdict = await asyncio.to_thread(agent_supervisor.reply, f"Please review the debate history and stock data, make the final decision, and write your decision report:\n{transcript}")
        
        verdict_card.classes('border-transparent', remove='pulse-gold glow-gold')
        verdict_status.classes('invisible', remove='visible')
        await stream_text_effect(verdict_speech, supervisor_verdict)
        
        # Check for deadlock
        is_deadlock = "DEADLOCK" in supervisor_verdict.upper() or "NO CONSENSUS" in supervisor_verdict.upper() or "僵局" in supervisor_verdict or "無共識" in supervisor_verdict
        
        final_decision = "HOLD"
        if is_deadlock:
            global arbitrate_choice
            arbitrate_choice = None
            arbitrate_event.clear()
            arbitrate_dialog.open()
            await arbitrate_event.wait()
            final_decision = arbitrate_choice
        else:
            if "BUY" in supervisor_verdict.upper() or "買入" in supervisor_verdict:
                final_decision = "BUY"
            elif "SELL" in supervisor_verdict.upper() or "AVOID" in supervisor_verdict.upper() or "賣出" in supervisor_verdict or "避開" in supervisor_verdict:
                final_decision = "SELL"
            else:
                final_decision = "HOLD"
                
        # Update verdict layout metrics
        verdict_decision_label.set_text(f"DECISION: {final_decision}")
        if final_decision == "BUY":
            verdict_decision_label.classes('text-green-500', remove='text-red-500 text-yellow-500 text-white')
        elif final_decision == "SELL":
            verdict_decision_label.classes('text-red-500', remove='text-green-500 text-yellow-500 text-white')
        else:
            verdict_decision_label.classes('text-yellow-500', remove='text-green-500 text-red-500 text-white')
            
        # Execute Sim Transaction
        transaction_text = ""
        if final_decision == "BUY":
            max_buy = int(ledger.cash / (current_price * 1000))
            if max_buy > 0:
                success = ledger.buy_stock(ticker, current_price, 1, ledger.current_date)
                if success:
                    transaction_text = f"Successfully bought 1 unit of {ticker} at {current_price:.2f} TWD."
                else:
                    transaction_text = "Transaction execution failed."
            else:
                transaction_text = "Aborted: Insufficient cash balance."
                ui.notify("Insufficient cash balance to buy 1 unit!", type='negative')
                
        elif final_decision == "SELL":
            holding_info = ledger.holdings.get(ticker)
            if holding_info and holding_info["shares"] > 0:
                sold_shares = ledger.sell_stock(ticker, current_price, 1, ledger.current_date)
                transaction_text = f"Successfully sold 1 unit (1,000 shares) of {ticker} at {current_price:.2f} TWD."
            else:
                transaction_text = f"Avoided: You do not hold any shares of {ticker}."
                
        elif final_decision == "HOLD":
            transaction_text = "HOLD stance adopted. Portfolio balance unchanged."
            
        verdict_transaction_label.set_text(transaction_text)
        
        # Format the quantitative audit summary on the right side of the verdict panel
        m = stock_info["metrics"]
        
        def fmt_val(v, fmt, suffix=""):
            if v is None or pd.isna(v):
                return "N/A"
            try:
                return f"{v:{fmt}}{suffix}"
            except Exception:
                return "N/A"

        verdict_metrics_content.set_content(f"""
*   PER: **{fmt_val(m.get('latest_per'), '.2f', 'x')}** (10d avg: {fmt_val(m.get('avg_per_10d'), '.2f', 'x')})
*   PBR: **{fmt_val(m.get('latest_pbr'), '.2f', 'x')}**
*   Dividend Yield: **{fmt_val(m.get('latest_yield'), '.2f', '%')}**
*   Foreign Net Buy (10d): **{fmt_val(m.get('inst_foreign_10d_net'), '+,.0f', ' units')}**
*   Trust Net Buy (10d): **{fmt_val(m.get('inst_trust_10d_net'), '+,.0f', ' units')}**
*   Margin balance change (10d): **{fmt_val(m.get('margin_balance_10d_change'), '+,.0f', ' units')}**
*   Average Monthly Revenue YoY (5m): **{fmt_val(m.get('avg_rev_yoy_5m'), '+.2f', '%')}**
""")
    except Exception as e:
        import traceback
        traceback.print_exc()
        ui.notify(f"Debate process encountered a critical error: {e}", type='negative')
        # Revert back to dashboard to unlock UI
        download_panel.visible = False
        debate_panel.visible = False
        verdict_panel.visible = False
        dashboard_panel.visible = True

# 7. TIME TRAVEL LOGIC & CHRONO-FLASH EFFECT
def fast_forward(days: int):
    current_dt = datetime.strptime(ledger.current_date, "%Y-%m-%d")
    target_dt = current_dt + timedelta(days=days)
    target_date_str = target_dt.strftime("%Y-%m-%d")
    process_date_change(target_date_str)

def jump_to_date():
    target_date_str = custom_date_input.value.strip()
    if not target_date_str:
        return
    try:
        datetime.strptime(target_date_str, "%Y-%m-%d")
        process_date_change(target_date_str)
    except ValueError:
        ui.notify("Invalid date format! Use YYYY-MM-DD.", type='negative')

def process_date_change(new_date_str: str):
    current_dt = datetime.strptime(ledger.current_date, "%Y-%m-%d")
    target_dt = datetime.strptime(new_date_str, "%Y-%m-%d")
    
    if target_dt < current_dt:
        ui.notify("Time Travel can only move forward!", type='negative')
        return
        
    real_today = datetime.now().strftime("%Y-%m-%d")
    if new_date_str > real_today:
        ui.notify(f"Cannot time-travel into the future beyond today ({real_today})!", type='negative')
        return
        
    ledger.current_date = new_date_str
    ledger.save()
    
    # Chrono-Flash overlay
    warp_flash_div.classes('active')
    ui.timer(0.05, lambda: warp_flash_div.classes(remove='active'), once=True)
    
    ui.notify(f"Warp Drive Engaged! Date advanced to: {new_date_str} ✨", type='positive')
    asyncio.create_task(refresh_portfolio())

async def refresh_portfolio():
    """Refresh stats bar and holdings/history tables."""
    try:
        api = DataLoader()
        if FINMIND_API_TOKEN:
            try:
                await asyncio.to_thread(api.login_by_token, api_token=FINMIND_API_TOKEN)
            except Exception:
                pass
        market_val, holdings_details = await asyncio.to_thread(ledger.get_portfolio_value_and_pnl, api)
    except Exception as e:
        market_val, holdings_details = 0.0, {}
        
    total_assets = ledger.cash + market_val
    return_pct = ((total_assets - 1000000.0) / 1000000.0) * 100
    
    # Update UI components
    date_label.set_text(ledger.current_date)
    cash_label.set_text(f"{ledger.cash:,.2f} TWD")
    market_val_label.set_text(f"{market_val:,.2f} TWD")
    total_assets_label.set_text(f"{total_assets:,.2f} TWD")
    
    return_label.set_text(f"{return_pct:+.2f}%")
    if return_pct >= 0:
        return_label.classes('text-green-500 font-bold q-ma-none', remove='text-red-500')
    else:
        return_label.classes('text-red-500 font-bold q-ma-none', remove='text-green-500')
        
    holdings_table.rows = get_holdings_rows(holdings_details)
    history_table.rows = get_history_rows(ledger.history)

# Run NiceGUI
ui.run(
    title="FinMind x Grok Multi-Agent Stocks Terminal",
    port=8080,
    dark=True,
    reload=False
)
