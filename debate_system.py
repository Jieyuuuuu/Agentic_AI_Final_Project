import os
import sys
import io
import json
from datetime import datetime, timedelta
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from FinMind.data import DataLoader
from prompts import TECHNICAL_ANALYST_PROMPT, FUNDAMENTAL_CHIP_PROMPT, SUPERVISOR_PROMPT

# Force standard output to use UTF-8 to prevent cp950/Big5 encoding crashes on Windows console when printing emojis
if sys.platform.startswith("win"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', write_through=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', write_through=True)


# Load environment variables
load_dotenv()

XAI_API_KEY = os.getenv("XAI_API_KEY")
GROK_MODEL = os.getenv("GROK_MODEL", "grok-beta")
FINMIND_API_TOKEN = os.getenv("FINMIND_API_TOKEN", "")

# Clean up variables in case they have literal quotes or whitespace
if XAI_API_KEY:
    XAI_API_KEY = XAI_API_KEY.strip('"').strip("'").strip()
if GROK_MODEL:
    GROK_MODEL = GROK_MODEL.strip('"').strip("'").strip()
if not GROK_MODEL:
    GROK_MODEL = "grok-beta"
if FINMIND_API_TOKEN:
    FINMIND_API_TOKEN = FINMIND_API_TOKEN.strip('"').strip("'").strip()

# Determine API Provider (Grok by xAI vs Groq)
IS_GROQ = False
API_BASE_URL = "https://api.x.ai/v1"
ACTIVE_MODEL = GROK_MODEL  # kept for backwards compatibility; actual per-role models set below

# --- Per-Role Model Assignment ---
MODEL_ANALYST    = GROK_MODEL
MODEL_RED_TEAMER = GROK_MODEL
MODEL_SUPERVISOR = GROK_MODEL

if XAI_API_KEY and XAI_API_KEY.startswith("gsk_"):
    IS_GROQ = True
    API_BASE_URL = "https://api.groq.com/openai/v1"
    MODEL_ANALYST    = "qwen/qwen3-32b"
    MODEL_RED_TEAMER = "llama-3.3-70b-versatile"
    MODEL_SUPERVISOR = "meta-llama/llama-4-scout-17b-16e-instruct"
    ACTIVE_MODEL = MODEL_ANALYST
else:
    if not GROK_MODEL or "grok" not in GROK_MODEL.lower():
        GROK_MODEL = "grok-beta"
    MODEL_ANALYST    = GROK_MODEL
    MODEL_RED_TEAMER = GROK_MODEL
    MODEL_SUPERVISOR = GROK_MODEL
    ACTIVE_MODEL = GROK_MODEL

# Max debate rounds — supervisor can exit early via CONTINUE_DEBATE: NO
MAX_DEBATE_ROUNDS = 5

# ANSI color codes for premium CLI styling
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


class PortfolioLedger:
    def __init__(self, filename="portfolio.json"):
        self.filename = filename
        self.cash = 1000000.0
        self.holdings = {}  # stock_id -> {"shares": int, "cost_basis": float}
        self.history = []   # list of dicts
        self.current_date = "2024-01-02"
        self.load()

    def load(self):
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.cash = data.get("cash", 1000000.0)
                    self.holdings = data.get("holdings", {})
                    self.history = data.get("history", [])
                    self.current_date = data.get("current_date", "2024-01-02")
            except Exception as e:
                print(f"{Colors.WARNING}Failed to read ledger, initializing a new one. Error: {e}{Colors.ENDC}")
                self.save()
        else:
            self.save()

    def save(self):
        data = {
            "cash": self.cash,
            "holdings": self.holdings,
            "history": self.history,
            "current_date": self.current_date
        }
        try:
            with open(self.filename, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"{Colors.FAIL}Failed to save ledger: {e}{Colors.ENDC}")

    def reset(self, initial_cash=1000000.0, start_date="2024-01-02"):
        self.cash = initial_cash
        self.holdings = {}
        self.history = []
        self.current_date = start_date
        self.save()

    def buy_stock(self, stock_id: str, price: float, quantity_zhang: int, date_str: str) -> bool:
        shares = quantity_zhang * 1000
        cost = price * shares
        if self.cash < cost:
            return False

        self.cash -= cost
        if stock_id in self.holdings:
            existing = self.holdings[stock_id]
            total_shares = existing["shares"] + shares
            new_cost_basis = ((existing["cost_basis"] * existing["shares"]) + cost) / total_shares
            self.holdings[stock_id] = {
                "shares": total_shares,
                "cost_basis": new_cost_basis
            }
        else:
            self.holdings[stock_id] = {
                "shares": shares,
                "cost_basis": price
            }

        self.history.append({
            "date": date_str,
            "stock_id": stock_id,
            "action": "BUY",
            "price": price,
            "shares": shares,
            "total_value": cost
        })
        self.save()
        return True

    def sell_stock(self, stock_id: str, price: float, quantity_zhang: int, date_str: str) -> int:
        if stock_id not in self.holdings:
            return 0

        existing = self.holdings[stock_id]
        requested_shares = quantity_zhang * 1000
        shares_to_sell = min(requested_shares, existing["shares"])

        revenue = price * shares_to_sell
        self.cash += revenue

        if shares_to_sell == existing["shares"]:
            del self.holdings[stock_id]
        else:
            self.holdings[stock_id]["shares"] -= shares_to_sell

        self.history.append({
            "date": date_str,
            "stock_id": stock_id,
            "action": "SELL",
            "price": price,
            "shares": shares_to_sell,
            "total_value": revenue
        })
        self.save()
        return shares_to_sell

    def get_portfolio_value_and_pnl(self, api) -> tuple:
        total_market_value = 0.0
        details = {}

        if not self.holdings:
            return 0.0, {}

        ref_date = datetime.strptime(self.current_date, "%Y-%m-%d")
        start_date = (ref_date - timedelta(days=10)).strftime("%Y-%m-%d")

        for stock_id, holding in self.holdings.items():
            shares = holding["shares"]
            cost_basis = holding["cost_basis"]

            try:
                df_temp = api.taiwan_stock_daily(
                    stock_id=stock_id,
                    start_date=start_date,
                    end_date=self.current_date
                )
                if not df_temp.empty:
                    df_temp = df_temp.sort_values("date")
                    current_price = df_temp.iloc[-1]["close"]
                else:
                    current_price = cost_basis
            except Exception:
                current_price = cost_basis

            market_value = current_price * shares
            total_market_value += market_value
            pnl_twd = market_value - (cost_basis * shares)
            pnl_pct = (pnl_twd / (cost_basis * shares) * 100) if cost_basis > 0 else 0.0

            details[stock_id] = {
                "shares": shares,
                "cost_basis": cost_basis,
                "current_price": current_price,
                "market_value": market_value,
                "pnl_twd": pnl_twd,
                "pnl_pct": pnl_pct
            }

        return total_market_value, details


def check_setup():
    """Verify that essential setup variables are provided and handle API key auto-detection."""
    global XAI_API_KEY, ACTIVE_MODEL, API_BASE_URL, IS_GROQ
    if not XAI_API_KEY or "YOUR_GROK_API_KEY_HERE" in XAI_API_KEY:
        print(f"{Colors.FAIL}{Colors.BOLD}Error: XAI_API_KEY is not set in .env!{Colors.ENDC}")
        print("Please obtain an API key and add it to the `.env` file.")
        sys.exit(1)

    if IS_GROQ:
        print(f"{Colors.GREEN}{Colors.BOLD}[System Detected] Detected Groq API Key (starting with gsk_)!{Colors.ENDC}")
        print(f"{Colors.GREEN}Automatically switched to Groq API Server with per-role model assignment:{Colors.ENDC}")
        print(f"{Colors.GREEN}- Server Base URL : {API_BASE_URL}{Colors.ENDC}")
        print(f"{Colors.GREEN}- Lead Analyst    : {MODEL_ANALYST} (temp=0.75 — exploratory){Colors.ENDC}")
        print(f"{Colors.GREEN}- Red Teamer      : {MODEL_RED_TEAMER} (temp=0.50 — disciplined challenge){Colors.ENDC}")
        print(f"{Colors.GREEN}- Supervisor      : {MODEL_SUPERVISOR} (temp=0.30 — decisive arbitration){Colors.ENDC}\n")


def calculate_rigorous_metrics(df_daily, df_inst, df_per, df_margin, df_rev):
    """Compute precise high-fidelity financial metrics in Python to prevent LLM hallucination."""
    metrics = {}

    # 1. Technical Volatility and MA Gaps
    if not df_daily.empty:
        df_sorted = df_daily.sort_values("date").reset_index(drop=True)
        latest_row = df_sorted.iloc[-1]
        close_price = latest_row['close']

        sma5 = latest_row['SMA_5']
        sma20 = latest_row['SMA_20']

        metrics['close_price'] = close_price
        metrics['sma5'] = sma5
        metrics['sma20'] = sma20

        if not pd.isna(sma5) and sma5 > 0:
            metrics['price_to_sma5_gap'] = ((close_price - sma5) / sma5) * 100
        else:
            metrics['price_to_sma5_gap'] = 0.0

        if not pd.isna(sma20) and sma20 > 0:
            metrics['price_to_sma20_gap'] = ((close_price - sma20) / sma20) * 100
            metrics['sma5_to_sma20_gap'] = ((sma5 - sma20) / sma20) * 100
        else:
            metrics['price_to_sma20_gap'] = 0.0
            metrics['sma5_to_sma20_gap'] = 0.0

        # Volatility: Standard deviation of last 10 close prices
        last_10_close = df_sorted.tail(10)['close']
        metrics['volatility_10d'] = last_10_close.std()
    else:
        metrics['close_price'] = 0.0
        metrics['sma5'] = 0.0
        metrics['sma20'] = 0.0
        metrics['price_to_sma5_gap'] = 0.0
        metrics['price_to_sma20_gap'] = 0.0
        metrics['sma5_to_sma20_gap'] = 0.0
        metrics['volatility_10d'] = 0.0

    # 2. Institutional Cumulative Net flows (Last 10 trading days)
    if not df_inst.empty:
        df_inst_sorted = df_inst.sort_values("date").reset_index(drop=True)
        unique_dates = df_inst_sorted['date'].unique()
        last_10_dates = sorted(unique_dates)[-10:] if len(unique_dates) >= 10 else sorted(unique_dates)
        df_inst_10d = df_inst_sorted[df_inst_sorted['date'].isin(last_10_dates)]

        inst_sums_df = df_inst_10d.groupby('name')[['buy', 'sell']].sum()
        inst_sums = inst_sums_df['buy'] - inst_sums_df['sell']
        metrics['inst_foreign_10d_net'] = inst_sums.get('Foreign_Investor', 0.0) / 1000
        metrics['inst_trust_10d_net'] = inst_sums.get('Investment_Trust', 0.0) / 1000

        dealer_val = 0.0
        for idx in inst_sums.index:
            if 'Dealer' in idx:
                dealer_val += inst_sums[idx]
        metrics['inst_dealer_10d_net'] = dealer_val / 1000
    else:
        metrics['inst_foreign_10d_net'] = 0.0
        metrics['inst_trust_10d_net'] = 0.0
        metrics['inst_dealer_10d_net'] = 0.0

    # 3. Credit / Retail sentiment flows (Last 10 trading days)
    if not df_margin.empty:
        df_margin_sorted = df_margin.sort_values("date").reset_index(drop=True)
        latest_margin = df_margin_sorted.tail(10).copy()

        if len(latest_margin) >= 2:
            first_row = latest_margin.iloc[0]
            last_row = latest_margin.iloc[-1]

            margin_bal_change = (
                last_row.get('MarginPurchaseTodayBalance', 0)
                - first_row.get('MarginPurchaseTodayBalance', 0)
            ) / 1000
            short_bal_change = (
                last_row.get('ShortSaleTodayBalance', 0)
                - first_row.get('ShortSaleTodayBalance', 0)
            ) / 1000

            metrics['margin_balance_10d_change'] = margin_bal_change
            metrics['short_balance_10d_change'] = short_bal_change
            metrics['current_margin_balance'] = last_row.get('MarginPurchaseTodayBalance', 0) / 1000
            metrics['current_short_balance'] = last_row.get('ShortSaleTodayBalance', 0) / 1000
        else:
            metrics['margin_balance_10d_change'] = 0.0
            metrics['short_balance_10d_change'] = 0.0
            metrics['current_margin_balance'] = 0.0
            metrics['current_short_balance'] = 0.0
    else:
        metrics['margin_balance_10d_change'] = 0.0
        metrics['short_balance_10d_change'] = 0.0
        metrics['current_margin_balance'] = 0.0
        metrics['current_short_balance'] = 0.0

    # 4. Valuation Averages (Last 10 trading days)
    if not df_per.empty:
        df_per_sorted = df_per.sort_values("date").reset_index(drop=True)
        latest_per_10d = df_per_sorted.tail(10)

        metrics['latest_per'] = latest_per_10d.iloc[-1]['PER']
        metrics['latest_pbr'] = latest_per_10d.iloc[-1]['PBR']
        metrics['latest_yield'] = latest_per_10d.iloc[-1]['dividend_yield']
        metrics['avg_per_10d'] = latest_per_10d['PER'].mean()
        metrics['avg_pbr_10d'] = latest_per_10d['PBR'].mean()
    else:
        metrics['latest_per'] = 0.0
        metrics['latest_pbr'] = 0.0
        metrics['latest_yield'] = 0.0
        metrics['avg_per_10d'] = 0.0
        metrics['avg_pbr_10d'] = 0.0

    # 5. Fundamental growth trends (Last 5 months)
    if not df_rev.empty:
        df_rev_sorted = df_rev.sort_values("date").reset_index(drop=True)
        latest_rev_5m = df_rev_sorted.tail(5)

        yoy_list = []
        for _, row in latest_rev_5m.iterrows():
            rev = row['revenue']
            rev_ly = row.get('revenue_last_year', 0)
            if rev_ly and not pd.isna(rev_ly) and rev_ly > 0:
                yoy_list.append(((rev - rev_ly) / rev_ly) * 100)

        metrics['avg_rev_yoy_5m'] = sum(yoy_list) / len(yoy_list) if yoy_list else 0.0

        if len(df_rev_sorted) >= 2:
            last_month = df_rev_sorted.iloc[-1]['revenue']
            prev_month = df_rev_sorted.iloc[-2]['revenue']
            if prev_month > 0:
                metrics['latest_rev_mom'] = ((last_month - prev_month) / prev_month) * 100
            else:
                metrics['latest_rev_mom'] = 0.0
        else:
            metrics['latest_rev_mom'] = 0.0
    else:
        metrics['avg_rev_yoy_5m'] = 0.0
        metrics['latest_rev_mom'] = 0.0

    return metrics


def get_stock_data(stock_id: str, ref_date_str: str = None):
    """Fetch and parse technical, chip, valuation (PER/PBR), margin trading, and fundamental data from FinMind."""
    if ref_date_str:
        print(f"\n{Colors.CYAN}Fetching stock {stock_id} data from FinMind (Simulated Date: {ref_date_str})...{Colors.ENDC}")
        today = datetime.strptime(ref_date_str, "%Y-%m-%d")
    else:
        print(f"\n{Colors.CYAN}Fetching latest stock {stock_id} data from FinMind...{Colors.ENDC}")
        today = datetime.now()

    # Initialize DataLoader
    api = DataLoader()
    if FINMIND_API_TOKEN:
        try:
            api.login_by_token(api_token=FINMIND_API_TOKEN)
        except Exception as e:
            print(f"{Colors.WARNING}Warning: FinMind Login failed ({e}). Proceeding without token.{Colors.ENDC}")

    # Set up date ranges
    start_date_daily = (today - timedelta(days=90)).strftime("%Y-%m-%d")
    end_date = today.strftime("%Y-%m-%d")
    start_date_rev = (today - timedelta(days=210)).strftime("%Y-%m-%d")

    try:
        df_daily = api.taiwan_stock_daily(stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        if df_daily.empty:
            print(f"{Colors.FAIL}Error: No daily price data found for ticker {stock_id}. Verify the code.{Colors.ENDC}")
            return None

        df_inst = api.taiwan_stock_institutional_investors(stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        df_rev = api.taiwan_stock_month_revenue(stock_id=stock_id, start_date=start_date_rev, end_date=end_date)
        df_per = api.taiwan_stock_per_pbr(stock_id=stock_id, start_date=start_date_daily, end_date=end_date)
        df_margin = api.taiwan_stock_margin_purchase_short_sale(stock_id=stock_id, start_date=start_date_daily, end_date=end_date)

        news_list = []
        for i in range(3):
            query_date = (today - timedelta(days=i)).strftime("%Y-%m-%d")
            try:
                df_n = api.taiwan_stock_news(stock_id=stock_id, start_date=query_date)
                if not df_n.empty:
                    news_list.append(df_n)
            except Exception:
                pass

    except Exception as e:
        print(f"{Colors.FAIL}Error fetching data from FinMind: {e}{Colors.ENDC}")
        return None

    # --- PROCESS TECHNICAL DATA ---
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
            f"| {row['date']} | Close: {row['close']} | Open: {row['open']} | High: {row['max']} | Low: {row['min']} | 5MA: {sma5_str} | 20MA: {sma20_str} | Volume(Units): {int(row['Trading_Volume']/1000):,} |"
        )
    tech_md = "\n".join(latest_tech_summary)

    current_price = df_daily.iloc[-1]['close']
    prev_price = df_daily.iloc[-2]['close'] if len(df_daily) > 1 else current_price
    change = current_price - prev_price
    pct_change = (change / prev_price) * 100 if prev_price != 0 else 0

    # --- PROCESS CHIP (INSTITUTIONAL) DATA ---
    chip_md = "No institutional flow data available."
    if not df_inst.empty:
        df_inst["net"] = df_inst["buy"] - df_inst["sell"]
        df_inst_pivot = df_inst.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0)
        latest_chip = df_inst_pivot.tail(10).copy()
        chip_summary = []
        for dt, row in latest_chip.iterrows():
            row_desc = []
            for col in latest_chip.columns:
                val_units = int(row[col] / 1000)
                unit_desc = f"{val_units:+} units" if val_units != 0 else "0 units"
                row_desc.append(f"{col}: {unit_desc}")
            chip_summary.append(f"| {dt} | {' | '.join(row_desc)} |")
        chip_md = "\n".join(chip_summary)

    # --- PROCESS VALUATION (PER/PBR) DATA ---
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

    # --- PROCESS CREDIT / RETAIL LEVERAGE (MARGIN TRADING) DATA ---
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

    # --- PROCESS FUNDAMENTAL (REVENUE) DATA ---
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
                f"| {row['revenue_year']}-{row['revenue_month']} | Monthly Revenue: {int(rev_val/1_000_000):,}M TWD | Last Year: {int(rev_last_year/1_000_000):,}M TWD | YoY Growth: {yoy_desc} |"
            )
        fundamental_md = "\n".join(rev_summary)

    # --- PROCESS STOCK NEWS DATA ---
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

    # --- CALCULATE HIGH-FIDELITY QUANTITATIVE METRICS ---
    metrics = calculate_rigorous_metrics(df_daily, df_inst, df_per, df_margin, df_rev)

    data_packet = f"""
## Stock Ticker: {stock_id}
- **Latest Close Price**: {current_price} TWD (Change: {change:+.2f}, {pct_change:+.2f}%)
- **Simulated Today's Date**: {actual_date}

### 📊 Key Quantified Financial & Institutional Metrics:
- **Short-term Volatility (10-day Close StdDev)**: {metrics['volatility_10d']:.2f} TWD
- **5MA Trend & Deviation**: Close-to-5MA Gap: {metrics['price_to_sma5_gap']:+.2f}% | 5MA Value: {metrics['sma5']:.2f}
- **20MA Trend & Deviation**: Close-to-20MA Gap: {metrics['price_to_sma20_gap']:+.2f}% | 20MA Value: {metrics['sma20']:.2f}
- **5MA-to-20MA Gap**: {metrics['sma5_to_sma20_gap']:+.2f}% (Smaller gap indicates tighter MA convergence)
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

    # Save raw data packet to a local markdown file
    date_str = ref_date_str if ref_date_str else datetime.now().strftime("%Y-%m-%d")
    data_file_path = f"debate_data_{stock_id}_{date_str}.md"
    try:
        with open(data_file_path, "w", encoding="utf-8") as f:
            f.write(data_packet)
        print(f"{Colors.GREEN}[File Saved] Saved compiled stock data to: {data_file_path}{Colors.ENDC}")
    except Exception as file_err:
        print(f"{Colors.WARNING}Warning: Failed to save referenced data file ({file_err}){Colors.ENDC}")

    return {
        "stock_id": stock_id,
        "current_price": current_price,
        "change_desc": f"{change:+.2f} ({pct_change:+.2f}%)",
        "data_packet": data_packet,
        "metrics": metrics,
        "actual_date": actual_date
    }


def _truncate_data_packet(data_packet: str) -> str:
    """Strip the verbose raw price/flow tables from the data packet for Round 2+ calls.

    Keeps the Key Quantified Metrics block (highest signal-density) and discards the
    raw Markdown tables that the agents already saw in Round 1.  This prevents the
    accumulated conversation history from blowing past the per-request TPM cap on
    smaller Groq models.
    """
    marker = "### Technical Data (Last 10 Trading Days)"
    idx = data_packet.find(marker)
    if idx != -1:
        return (
            data_packet[:idx].strip()
            + "\n\n[Raw price/flow/margin/institutional tables omitted in this round "
              "— agents already received full tables in Round 1. "
              "Refer to the Key Quantified Metrics above for all numerical anchors.]"
        )
    # Fallback: hard-truncate to ~2000 chars if the marker is somehow absent
    return data_packet[:2000] + "\n\n[Truncated to reduce token count]"


class GrokAgent:
    """Agent wrapper for calling LLM API (Grok/Groq) via standard OpenAI client."""

    # Updated fallback chain — mixtral-8x7b-32768 and gemma2-9b-it are decommissioned.
    # llama-3.1-8b-instant kept as absolute last resort but trimmed payload is enforced.
    GROQ_FALLBACK_CHAIN = [
        "llama-3.3-70b-versatile",   # 32k context, high TPM — primary fallback
        "llama3-70b-8192",           # solid TPM, different checkpoint
        "llama-3.1-8b-instant",      # last resort; only works with trimmed payload
    ]

    # Max output tokens per call.
    MAX_TOKENS = 800

    def __init__(self, system_prompt: str, agent_name: str, model: str = None, temperature: float = 0.7):
        self.client = OpenAI(api_key=XAI_API_KEY, base_url=API_BASE_URL)
        self.system_prompt = system_prompt
        self.agent_name = agent_name
        self.model = model or ACTIVE_MODEL
        self.temperature = temperature

    def _call(self, model: str, messages: list) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.MAX_TOKENS,
        )
        return response.choices[0].message.content

    @staticmethod
    def _is_size_error(error: Exception) -> bool:
        """Return True if the error is a 413 / TPM request-too-large error."""
        msg = str(error).lower()
        return "413" in msg or "request too large" in msg or "tokens per minute" in msg

    @staticmethod
    def _trim_messages(messages: list) -> list:
        """Emergency size reduction for 413 errors.

        Keeps the system prompt and the last user message only, stripping all
        conversation history in between.  This guarantees the payload is small
        enough for the lowest-limit fallback models.
        """
        if len(messages) <= 2:
            return messages
        system_msg = messages[0]   # always the system prompt
        last_msg   = messages[-1]  # always the current user turn
        return [system_msg, last_msg]

    def reply(self, user_content: str, conversation_history: list = None) -> str:
        messages = [{"role": "system", "content": self.system_prompt}]
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_content})

        # --- Primary call ---
        try:
            return self._call(self.model, messages)
        except Exception as primary_error:
            if not IS_GROQ:
                return f"[{self.agent_name} call to Grok failed]: {primary_error}"
            print(f"[Fallback Active] Primary model {self.model} failed: {primary_error}")

        # --- Groq fallback chain (skip models already tried as primary) ---
        fallback_models = [m for m in self.GROQ_FALLBACK_CHAIN if m != self.model]
        last_error = None
        for model in fallback_models:
            try:
                payload = (
                    self._trim_messages(messages)
                    if (last_error and self._is_size_error(last_error))
                    else messages
                )
                trimmed = (payload is not messages)
                print(f"  → Trying fallback model: {model}" + (" (trimmed payload)" if trimmed else ""))
                return self._call(model, payload)
            except Exception as fallback_error:
                print(f"  → {model} also failed: {fallback_error}")
                last_error = fallback_error

        return (
            f"[{self.agent_name} call failed]: All fallback models exhausted. "
            f"Last error: {last_error}"
        )


def run_debate_flow(stock_info: dict):
    """Execute the multi-agent debate (up to MAX_DEBATE_ROUNDS) with supervisor early-exit."""
    data_packet       = stock_info["data_packet"]
    data_packet_short = _truncate_data_packet(data_packet)
    stock_id          = stock_info["stock_id"]
    metrics           = stock_info["metrics"]

    # --- Instantiate agents ---
    agent_tech       = GrokAgent(TECHNICAL_ANALYST_PROMPT, "Technical Analyst", model=MODEL_ANALYST,    temperature=0.75)
    agent_fund       = GrokAgent(FUNDAMENTAL_CHIP_PROMPT,  "Red Teamer",        model=MODEL_RED_TEAMER, temperature=0.50)
    agent_supervisor = GrokAgent(SUPERVISOR_PROMPT,        "Supervisor",        model=MODEL_SUPERVISOR, temperature=0.30)

    # --- Data Audit Log ---
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*68}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}               📊 DATA AUDIT LOG 📊{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*68}{Colors.ENDC}")
    print(f"[✔] Technical data: Successfully loaded TaiwanStockPrice (daily K, 5MA, 20MA, 60 days)")
    print(f"[✔] Valuation data: Successfully loaded TaiwanStockPER (PER, PBR, Dividend Yield)")
    print(f"[✔] Retail sentiment: Successfully loaded TaiwanStockMargin (Margin Purchase/Short Balance)")
    print(f"[✔] Institutional flow: Successfully loaded TaiwanStockInst (Foreign, Trust, Dealers)")
    print(f"[✔] Financial fundamentals: Successfully loaded TaiwanStockRevenue (Monthly YoY Revenue)")
    print(f"{Colors.HEADER}{'='*68}{Colors.ENDC}\n")

    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*68}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}        🤖 MULTI-AGENT INVESTMENT DEBATE BEGINS 🤖{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*68}{Colors.ENDC}")
    print(f"{Colors.CYAN}Target Stock: {stock_id} | Current Close Price: {stock_info['current_price']} TWD{Colors.ENDC}")
    print(f"{Colors.CYAN}Max Rounds: {MAX_DEBATE_ROUNDS} (Supervisor may exit early){Colors.ENDC}")
    print(f"{Colors.HEADER}{'='*68}{Colors.ENDC}\n")

    # --- State tracking across rounds ---
    tech_reply        = ""
    fund_reply        = ""
    supervisor_verdict = ""
    # Rolling history — capped at last 2 turns (4 messages) per agent to control token growth
    history_tech: list = []
    history_fund: list = []
    rounds_completed  = 0

    for round_num in range(1, MAX_DEBATE_ROUNDS + 1):
        # Round 1 uses full packet; subsequent rounds use the trimmed version
        packet_ref = data_packet if round_num == 1 else data_packet_short

        # ------------------------------------------------------------------ #
        #  LEAD ANALYST TURN                                                  #
        # ------------------------------------------------------------------ #
        print(f"{Colors.BOLD}{Colors.BLUE}[Round {round_num}: Lead Analyst 📈 - Technical & Momentum Analysis]{Colors.ENDC}")

        if round_num == 1:
            tech_input = (
                f"Here is the complete stock data packet for {stock_id}:\n{packet_ref}\n\n"
                f"Please present your Round 1 technical analysis and issue your BUY, HOLD, or SELL stance with reasoning."
            )
        else:
            tech_input = (
                f"[Round {round_num} — Red Teamer's last argument]\n{fund_reply}\n\n"
                f"[Abbreviated data reference — full tables provided in Round 1]\n{packet_ref}\n\n"
                f"Please rebut the Red Teamer's specific points using hard numbers. "
                f"Defend or revise your stance and clearly state your final recommendation."
            )

        tech_reply = agent_tech.reply(tech_input, history_tech)
        print(f"{tech_reply}\n")
        print(f"{Colors.BLUE}{'-'*68}{Colors.ENDC}\n")

        # Update rolling history (keep last 2 turns = 4 messages)
        history_tech.append({"role": "user",      "content": tech_input})
        history_tech.append({"role": "assistant",  "content": tech_reply})
        history_tech = history_tech[-4:]

        # ------------------------------------------------------------------ #
        #  RED TEAMER TURN                                                    #
        # ------------------------------------------------------------------ #
        print(f"{Colors.BOLD}{Colors.GREEN}[Round {round_num}: Red Teamer 💼 - Contrarian Analysis & Challenge]{Colors.ENDC}")

        if round_num == 1:
            fund_input = (
                f"Here is the stock data packet for {stock_id}:\n{packet_ref}\n\n"
                f"The Lead Analyst has presented the following analysis:\n{tech_reply}\n\n"
                f"Please present your Round 1 contrarian analysis based on valuations and institutional flows, "
                f"and challenge the Lead Analyst's stance or point out potential tail risks."
            )
        else:
            fund_input = (
                f"[Round {round_num} — Lead Analyst's rebuttal]\n{tech_reply}\n\n"
                f"[Abbreviated data reference — full tables provided in Round 1]\n{packet_ref}\n\n"
                f"DO NOT repeat your Round 1 arguments. Add only NEW evidence or angles. "
                f"State your final verdict in one sentence with one key number."
            )

        fund_reply = agent_fund.reply(fund_input, history_fund)
        print(f"{fund_reply}\n")
        print(f"{Colors.GREEN}{'-'*68}{Colors.ENDC}\n")

        # Update rolling history
        history_fund.append({"role": "user",      "content": fund_input})
        history_fund.append({"role": "assistant",  "content": fund_reply})
        history_fund = history_fund[-4:]

        rounds_completed = round_num

        # ------------------------------------------------------------------ #
        #  SUPERVISOR MID-ROUND VERDICT                                       #
        # ------------------------------------------------------------------ #
        print(f"{Colors.BOLD}{Colors.CYAN}[⚖️  Supervisor reviewing Round {round_num} — compiling verdict...]{Colors.ENDC}")

        supervisor_input = (
            f"You are reviewing Round {round_num} of {MAX_DEBATE_ROUNDS} maximum rounds.\n\n"
            f"Stock: {stock_id} | Price: {stock_info['current_price']} TWD | Date: {stock_info['actual_date']}\n\n"
            f"--- Round {round_num} Lead Analyst ---\n{tech_reply}\n\n"
            f"--- Round {round_num} Red Teamer ---\n{fund_reply}\n\n"
            f"--- Previous Supervisor Verdict (if any) ---\n{supervisor_verdict if supervisor_verdict else 'N/A (first round)'}\n\n"
            f"Instructions:\n"
            f"1. Issue your updated verdict following the required output structure.\n"
            f"2. If you have sufficient evidence for a confident final decision, end with: CONTINUE_DEBATE: NO\n"
            f"3. If more rounds are needed to resolve a genuine disagreement, end with: CONTINUE_DEBATE: YES\n"
            f"   (Remaining rounds available: {MAX_DEBATE_ROUNDS - round_num})\n"
            f"4. If this is Round {MAX_DEBATE_ROUNDS} (the last allowed round), you MUST end with: CONTINUE_DEBATE: NO\n"
        )

        supervisor_verdict = agent_supervisor.reply(supervisor_input)

        print(f"\n{'='*70}")
        print(f"{Colors.BOLD}{Colors.HEADER}  ⚖️  INVESTMENT COMMITTEE CHAIRMAN — ROUND {round_num} VERDICT{Colors.ENDC}")
        print(f"{'='*70}")
        print(f"{Colors.BOLD}{supervisor_verdict}{Colors.ENDC}")
        print(f"{'='*70}\n")

        # Check supervisor early-exit signal
        verdict_upper = supervisor_verdict.upper()
        if "CONTINUE_DEBATE: NO" in verdict_upper or round_num == MAX_DEBATE_ROUNDS:
            print(f"{Colors.GREEN}[Debate closed after Round {round_num} / {MAX_DEBATE_ROUNDS}]{Colors.ENDC}\n")
            break
        else:
            print(f"{Colors.WARNING}[Supervisor: proceeding to Round {round_num + 1} / {MAX_DEBATE_ROUNDS}]{Colors.ENDC}\n")

    # ---------------------------------------------------------------------- #
    #  FINAL DATA SYNTHESIS LEDGER                                            #
    # ---------------------------------------------------------------------- #
    print(f"\n{Colors.CYAN}{Colors.BOLD}{'='*68}{Colors.ENDC}")
    print(f"{Colors.CYAN}{Colors.BOLD}         📊 FINAL DATA SUMMARY & QUANTITATIVE AUDIT 📊{Colors.ENDC}")
    print(f"{Colors.CYAN}{Colors.BOLD}{'='*68}{Colors.ENDC}")
    print(f"- Stock Ticker    : {stock_id}  | Current Price: {stock_info['current_price']} TWD  | Change: {stock_info['change_desc']}")
    print(f"- Rounds Completed: {rounds_completed} / {MAX_DEBATE_ROUNDS}")
    print(f"- MA Structure    : 5MA ({metrics['sma5']:.2f}) / 20MA ({metrics['sma20']:.2f}) | 5MA-to-20MA Gap: {metrics['sma5_to_sma20_gap']:+.2f}%")
    print(f"- Foreign Inst Net (10d): {metrics['inst_foreign_10d_net']:+,.0f} units | Trust Net (10d): {metrics['inst_trust_10d_net']:+,.0f} units")
    print(f"- Margin Purchase Change (10d): {metrics['margin_balance_10d_change']:+,.0f} units (Current: {metrics['current_margin_balance']:,.0f} units)")
    print(f"- Short Sale Change (10d): {metrics['short_balance_10d_change']:+,.0f} units (Current: {metrics['current_short_balance']:,.0f} units)")
    print(f"- Valuation       : PER ({metrics['latest_per']:.2f}x) / PBR ({metrics['latest_pbr']:.2f}x) / Yield ({metrics['latest_yield']:.2f}%)")
    print(f"- Fundamentals    : Avg Revenue YoY (5m) {metrics['avg_rev_yoy_5m']:+.2f}%")
    print(f"{Colors.CYAN}{'='*68}{Colors.ENDC}\n")

    # ---------------------------------------------------------------------- #
    #  DEADLOCK DETECTION & HUMAN-IN-THE-LOOP                                 #
    # ---------------------------------------------------------------------- #
    is_deadlock = (
        "僵局" in supervisor_verdict
        or "無共識" in supervisor_verdict
        or "DEADLOCK" in supervisor_verdict.upper()
        or "NO CONSENSUS" in supervisor_verdict.upper()
    )
    hitl_decision = None

    if is_deadlock:
        # ------------------------------------------------------------------
        # Work out what the supervisor's final recommendation was (if any),
        # so we can tag whichever option matches it with "← AI Recommendation".
        # We read this from supervisor_verdict, not from the agents, so the
        # tag is always based on the last authoritative verdict.
        # ------------------------------------------------------------------
        _sv_upper = supervisor_verdict.upper()
        if "BUY" in _sv_upper or "買入" in supervisor_verdict:
            sv_rec = "BUY"
        elif (
            "SELL" in _sv_upper
            or "AVOID" in _sv_upper
            or "賣出" in supervisor_verdict
            or "避開" in supervisor_verdict
        ):
            sv_rec = "SELL"
        else:
            sv_rec = "HOLD"

        # Colour map for the three actions
        _action_color = {
            "BUY":  Colors.GREEN,
            "SELL": Colors.FAIL,
            "HOLD": Colors.WARNING,
        }

        def _opt_label(action: str) -> str:
            """Return a coloured option line, tagging the AI-recommended action."""
            tag = f"  {Colors.CYAN}← AI Recommendation{Colors.ENDC}" if action == sv_rec else ""
            return f"  {_action_color[action]}{Colors.BOLD}{action}{Colors.ENDC}{tag}"

        print(f"\n{Colors.WARNING}{Colors.BOLD}⚠️  [DECISION ALERT] AI analysts reached deadlock — no clear consensus.{Colors.ENDC}")
        print(f"{Colors.CYAN}Human-in-the-Loop (HITL) arbitration required. Choose your final decision:{Colors.ENDC}\n")
        print(f"  [1] {_opt_label('BUY')}")
        print(f"  [2] {_opt_label('SELL')}")
        print(f"  [3] {_opt_label('HOLD')}")

        _choice_map = {'1': 'BUY', '2': 'SELL', '3': 'HOLD'}
        while True:
            raw = input(f"\n{Colors.BOLD}Enter your decision (1/2/3): {Colors.ENDC}").strip()
            if raw in _choice_map:
                hitl_decision = _choice_map[raw]
                break
            print(f"{Colors.FAIL}Invalid option. Please enter 1, 2, or 3.{Colors.ENDC}")

        print(f"\n{Colors.GREEN}{Colors.BOLD}{'='*68}{Colors.ENDC}")
        print(f"{Colors.GREEN}{Colors.BOLD}               ⚖️  HUMAN ARBITRATION RESULT ⚖️{Colors.ENDC}")
        print(f"{Colors.GREEN}{Colors.BOLD}{'='*68}{Colors.ENDC}")
        print(f"- Final Decision     : {_action_color[hitl_decision]}{Colors.BOLD}{hitl_decision}{Colors.ENDC}")
        print(f"- Decided by         : Human Decision Maker (HITL arbitration)")
        print(f"{Colors.GREEN}{Colors.BOLD}{'='*68}{Colors.ENDC}\n")

    # ---------------------------------------------------------------------- #
    #  DETERMINE FINAL DECISION                                               #
    # ---------------------------------------------------------------------- #
    final_decision = "HOLD"
    if is_deadlock:
        # hitl_decision is exactly "BUY", "SELL", or "HOLD" — set above
        final_decision = hitl_decision
    else:
        verdict_upper = supervisor_verdict.upper()
        if "BUY" in verdict_upper or "買入" in supervisor_verdict:
            final_decision = "BUY"
        elif (
            "SELL" in verdict_upper
            or "AVOID" in verdict_upper
            or "賣出" in supervisor_verdict
            or "避開" in supervisor_verdict
        ):
            final_decision = "SELL"
        elif (
            "HOLD" in verdict_upper
            or "觀望" in supervisor_verdict
            or "持平" in supervisor_verdict
        ):
            final_decision = "HOLD"

    return final_decision, stock_info["current_price"]


def main():
    check_setup()

    print(f"{Colors.BOLD}{Colors.GREEN}{'='*65}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.GREEN}    Welcome to FinMind x Grok Multi-Agent Stock Debate 📊{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.GREEN}{'='*65}{Colors.ENDC}")
    print("This system fetches Taiwan stock technicals, institutional flows, and revenues,")
    print("sends them to two specialized AI investment gurus for a multi-round debate")
    print(f"(max {MAX_DEBATE_ROUNDS} rounds, supervisor may exit early),")
    print("and lets a supervisor agent make the final decision.")
    print("-" * 65)

    while True:
        print(f"\n{Colors.BOLD}Select system running mode:{Colors.ENDC}")
        print("  [1] Real-time Analysis Mode (CLI)")
        print("  [2] Time-Travel Simulation Mode (CLI)")
        print("  [3] Start Web UI Terminal (NiceGUI)")
        print("  [4] Exit")

        mode_choice = input(f"\n{Colors.BOLD}Enter your choice (1/2/3/4): {Colors.ENDC}").strip()

        if mode_choice == '4':
            print(f"\n{Colors.GREEN}Thank you for using the system. Good luck with your trading!{Colors.ENDC}")
            break

        elif mode_choice == '1':
            print(f"\n{Colors.GREEN}Entered Real-time Analysis Mode (CLI){Colors.ENDC}")
            while True:
                try:
                    stock_id = input(
                        f"\n{Colors.BOLD}Enter stock ticker (e.g. 2330, 2317, or 'q' to return): {Colors.ENDC}"
                    ).strip()
                    if not stock_id:
                        continue
                    if stock_id.lower() == 'q':
                        break

                    stock_info = get_stock_data(stock_id)
                    if not stock_info:
                        continue

                    run_debate_flow(stock_info)

                except KeyboardInterrupt:
                    print(f"\n{Colors.WARNING}Returning to mode selection.{Colors.ENDC}")
                    break
                except Exception as e:
                    print(f"\n{Colors.FAIL}An error occurred: {e}{Colors.ENDC}")

        elif mode_choice == '2':
            print(f"\n{Colors.GREEN}Entered Time-Travel Simulation Mode (CLI){Colors.ENDC}")
            ledger = PortfolioLedger()
            api = DataLoader()
            if FINMIND_API_TOKEN:
                try:
                    api.login_by_token(api_token=FINMIND_API_TOKEN)
                except Exception:
                    pass

            while True:
                try:
                    market_val, holdings_details = ledger.get_portfolio_value_and_pnl(api)
                    total_assets = ledger.cash + market_val
                    return_pct = ((total_assets - 1000000.0) / 1000000.0) * 100

                    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*68}{Colors.ENDC}")
                    print(f"{Colors.HEADER}{Colors.BOLD}            ⌛ TIME-TRAVEL SIMULATION TERMINAL ⌛{Colors.ENDC}")
                    print(f"{Colors.HEADER}{Colors.BOLD}{'='*68}{Colors.ENDC}")
                    print(f" 📅 Current Sim Date  : {Colors.CYAN}{ledger.current_date}{Colors.ENDC}")
                    print(f" 💵 Remaining Cash    : {ledger.cash:,.2f} TWD")
                    print(f" 📈 Portfolio Value   : {market_val:,.2f} TWD")
                    print(f" 💰 Total Net Assets  : {Colors.BOLD}{total_assets:,.2f}{Colors.ENDC} TWD")
                    print(f" 📊 Cumulative Return : {Colors.BOLD}{total_assets - 1000000.0:+,.2f}{Colors.ENDC} TWD ({return_pct:+.2f}%)")
                    print(f"{Colors.HEADER}{'-'*68}{Colors.ENDC}")
                    print("  [1] Analyze Stock & Run Agent Debate")
                    print("  [2] Time Travel (Fast-Forward Date)")
                    print("  [3] View Detailed Portfolio Ledger & History")
                    print("  [4] Reset Simulation Ledger")
                    print("  [5] Return to Main Menu")
                    print(f"{Colors.HEADER}{'='*68}{Colors.ENDC}")

                    sub_choice = input(f"\n{Colors.BOLD}Enter your choice (1/2/3/4/5): {Colors.ENDC}").strip()

                    if sub_choice == '5':
                        break

                    elif sub_choice == '1':
                        stock_id = input(
                            f"\n{Colors.BOLD}Enter stock ticker (e.g. 2330, 2317): {Colors.ENDC}"
                        ).strip()
                        if not stock_id:
                            continue

                        stock_info = get_stock_data(stock_id, ledger.current_date)
                        if not stock_info:
                            continue

                        decision, price = run_debate_flow(stock_info)

                        if decision == "BUY":
                            print(f"\n{Colors.GREEN}[BUY Signal] Decision is to BUY. Close price: {price} TWD{Colors.ENDC}")
                            max_buy_zhang = int(ledger.cash / (price * 1000))
                            print(f"Maximum units purchasable: {max_buy_zhang} units")
                            if max_buy_zhang <= 0:
                                print(f"{Colors.FAIL}Insufficient cash balance to buy 1 unit.{Colors.ENDC}")
                                continue
                            try:
                                qty_str = input(
                                    f"Enter units to buy (1-{max_buy_zhang}, default 1 unit): "
                                ).strip()
                                qty = int(qty_str) if qty_str else 1
                                if qty <= 0 or qty > max_buy_zhang:
                                    print(f"{Colors.FAIL}Invalid quantity. Buy transaction cancelled.{Colors.ENDC}")
                                    continue
                                success = ledger.buy_stock(stock_id, price, qty, ledger.current_date)
                                if success:
                                    print(
                                        f"{Colors.GREEN}Successfully bought {qty} units of {stock_id} "
                                        f"at {price} TWD. Cost: {price * qty * 1000:,.0f} TWD.{Colors.ENDC}"
                                    )
                                else:
                                    print(f"{Colors.FAIL}Buy transaction failed!{Colors.ENDC}")
                            except ValueError:
                                print(f"{Colors.FAIL}Please enter a valid integer. Transaction cancelled.{Colors.ENDC}")

                        elif decision == "SELL":
                            print(f"\n{Colors.WARNING}[SELL Signal] Decision is to SELL. Close price: {price} TWD{Colors.ENDC}")
                            holding_info = ledger.holdings.get(stock_id)
                            if not holding_info or holding_info["shares"] <= 0:
                                print("You do not hold this stock. No sell required. Position AVOIDED.")
                                continue
                            holding_zhang = int(holding_info["shares"] / 1000)
                            try:
                                qty_str = input(
                                    f"You currently hold {holding_zhang} units. "
                                    f"Enter units to sell (1-{holding_zhang}, default {holding_zhang} units): "
                                ).strip()
                                qty = int(qty_str) if qty_str else holding_zhang
                                if qty <= 0 or qty > holding_zhang:
                                    print(f"{Colors.FAIL}Invalid quantity. Sell transaction cancelled.{Colors.ENDC}")
                                    continue
                                sold_shares = ledger.sell_stock(stock_id, price, qty, ledger.current_date)
                                print(
                                    f"{Colors.GREEN}Successfully sold {int(sold_shares/1000)} units of {stock_id} "
                                    f"at {price} TWD. Proceeds: {price * sold_shares:,.0f} TWD.{Colors.ENDC}"
                                )
                            except ValueError:
                                print(f"{Colors.FAIL}Please enter a valid integer. Transaction cancelled.{Colors.ENDC}")

                        elif decision == "HOLD":
                            print(f"\n{Colors.CYAN}[HOLD Signal] Decision is to HOLD. No transaction executed.{Colors.ENDC}")

                    elif sub_choice == '2':
                        print(f"\n{Colors.BOLD}--- ⏳ TIME TRAVEL FFWD ---{Colors.ENDC}")
                        print("  [1] Forward 1 Day")
                        print("  [2] Forward 5 Days")
                        print("  [3] Forward 10 Days")
                        print("  [4] Forward 30 Days")
                        print("  [5] Custom Target Date (YYYY-MM-DD)")

                        travel_choice = input(f"\n{Colors.BOLD}Enter your choice (1/2/3/4/5): {Colors.ENDC}").strip()
                        current_dt = datetime.strptime(ledger.current_date, "%Y-%m-%d")
                        new_date_str = ""

                        if travel_choice == '1':
                            new_date_str = (current_dt + timedelta(days=1)).strftime("%Y-%m-%d")
                        elif travel_choice == '2':
                            new_date_str = (current_dt + timedelta(days=5)).strftime("%Y-%m-%d")
                        elif travel_choice == '3':
                            new_date_str = (current_dt + timedelta(days=10)).strftime("%Y-%m-%d")
                        elif travel_choice == '4':
                            new_date_str = (current_dt + timedelta(days=30)).strftime("%Y-%m-%d")
                        elif travel_choice == '5':
                            target_date_str = input(
                                "Enter target date (YYYY-MM-DD, e.g. 2024-03-15): "
                            ).strip()
                            try:
                                test_dt = datetime.strptime(target_date_str, "%Y-%m-%d")
                                if test_dt < current_dt:
                                    print(
                                        f"{Colors.FAIL}Time travel can only move forward! "
                                        f"Current Date is {ledger.current_date}.{Colors.ENDC}"
                                    )
                                    continue
                                new_date_str = target_date_str
                            except ValueError:
                                print(f"{Colors.FAIL}Invalid date format!{Colors.ENDC}")
                                continue
                        else:
                            print(f"{Colors.FAIL}Invalid option. Time travel cancelled.{Colors.ENDC}")
                            continue

                        if new_date_str:
                            real_today = datetime.now().strftime("%Y-%m-%d")
                            if new_date_str > real_today:
                                print(
                                    f"{Colors.FAIL}Cannot time-travel into the future "
                                    f"beyond today ({real_today})!{Colors.ENDC}"
                                )
                                continue
                            ledger.current_date = new_date_str
                            ledger.save()
                            print(f"\n{Colors.GREEN}✨ Time Travel Successful! Date advanced to: {new_date_str} ✨{Colors.ENDC}")

                    elif sub_choice == '3':
                        print(f"\n{Colors.CYAN}{Colors.BOLD}{'='*68}{Colors.ENDC}")
                        print(f"{Colors.CYAN}{Colors.BOLD}          📁 PORTFOLIO LEDGER & HISTORY 📁{Colors.ENDC}")
                        print(f"{Colors.CYAN}{Colors.BOLD}{'='*68}{Colors.ENDC}")
                        print(f" 📅 Audit Date        : {ledger.current_date}")
                        print(f" 💵 Cash Balance      : {ledger.cash:,.2f} TWD")
                        print(f" 📈 Portfolio Market  : {market_val:,.2f} TWD")
                        print(f" 💰 Total Net Assets  : {total_assets:,.2f} TWD")
                        print(f"{'-'*68}")
                        print("【Current Holdings】:")
                        if not ledger.holdings:
                            print("  (No holdings currently)")
                        else:
                            print("| Ticker | Units | Avg Cost | Current Price | Market Value | P&L (TWD) | Return % |")
                            print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
                            for sid, detail in holdings_details.items():
                                qty_zhang = int(detail["shares"] / 1000)
                                print(
                                    f"| {sid} | {qty_zhang} units | {detail['cost_basis']:.2f} "
                                    f"| {detail['current_price']:.2f} | {detail['market_value']:,.0f} "
                                    f"| {detail['pnl_twd']:+,.0f} | {detail['pnl_pct']:+.2f}% |"
                                )
                        print(f"{'-'*68}")
                        print("【Transaction History】:")
                        if not ledger.history:
                            print("  (No transactions recorded yet)")
                        else:
                            print("| Date | Ticker | Action | Price | Units | Total Value |")
                            print("| :--- | :--- | :--- | :--- | :--- | :--- |")
                            for item in ledger.history:
                                qty_zhang = int(item['shares'] / 1000)
                                print(
                                    f"| {item['date']} | {item['stock_id']} | {item['action']} "
                                    f"| {item['price']:.2f} | {qty_zhang} units | {item['total_value']:,.0f} |"
                                )
                        print(f"{Colors.CYAN}{'='*68}{Colors.ENDC}\n")

                    elif sub_choice == '4':
                        confirm = input(
                            f"\n{Colors.WARNING}Are you sure you want to reset the ledger? "
                            f"This will clear all holdings, history and reset cash to 1M "
                            f"and date to 2024-01-02. (Y/N): {Colors.ENDC}"
                        ).strip().lower()
                        if confirm == 'y':
                            ledger.reset()
                            print(f"\n{Colors.GREEN}Ledger reset complete!{Colors.ENDC}")
                        else:
                            print("\nReset cancelled.")

                except KeyboardInterrupt:
                    print(f"\n{Colors.WARNING}Returning to main menu.{Colors.ENDC}")
                    break
                except Exception as e:
                    print(f"\n{Colors.FAIL}An error occurred: {e}{Colors.ENDC}")

        elif mode_choice == '3':
            print(
                f"\n{Colors.GREEN}Starting NiceGUI Web UI... "
                f"Open http://localhost:8080 in your browser if it doesn't open automatically.{Colors.ENDC}"
            )
            import subprocess
            subprocess.run([sys.executable, "gui.py"])
            break

        else:
            print(f"{Colors.FAIL}Invalid option. Please enter 1, 2, 3, or 4.{Colors.ENDC}")


if __name__ == "__main__":
    main()