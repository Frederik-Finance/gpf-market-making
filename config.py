import os
from dotenv import load_dotenv
import numpy as np # Import numpy

load_dotenv()

BINANCE_API_KEY = os.getenv("BINANCE_API_KEY")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET")

MAX_ACTIVE_LEVELS = 10
ORDER_TTL_SEC     = 2

DEFAULT_SYMBOL = os.getenv("SYMBOL", "solusdt")
N_PARTICLES = int(os.getenv("N_PARTICLES", 500))
OU_KAPPA_PRICE = float(os.getenv("OU_KAPPA_PRICE", 0.20))
OU_MU_PRICE_TARGET_INITIAL = float(os.getenv("OU_MU_PRICE_TARGET_INITIAL")) if os.getenv("OU_MU_PRICE_TARGET_INITIAL") else None
OU_KAPPA_VOL = float(os.getenv("OU_KAPPA_VOL", 0.05))
# Suggestion: Consider if this baseline vol is too high for *narrow* spreads.
# To lower baseline volatility, make OU_THETA_VOL more negative.
# Example: target 40% annualized vol: np.log(0.40 / np.sqrt(365)) approx -3.87
OU_THETA_VOL = float(os.getenv("OU_THETA_VOL", np.log(0.40 / np.sqrt(365)))) # Lowered target vol
# Suggestion: Slightly reduce vol of vol if Z_t estimates seem too erratic
OU_SIGMA_VOL = float(os.getenv("OU_SIGMA_VOL", 0.20)) # Slightly reduced
OU_RHO_CORR = float(os.getenv("OU_RHO_CORR", -0.4))

# Suggestion: Reduce LAMBDA_BASE if base observation noise is too high
LAMBDA_BASE = float(os.getenv("LAMBDA_BASE", 0.005)) # Reduced
# Suggestion: Increase sensitivity so high volume leads to lower lam_t
LAMBDA_VOLUME_SENSITIVITY = float(os.getenv("LAMBDA_VOLUME_SENSITIVITY", 100.0)) # Increased
MAX_DATA_POINTS = int(os.getenv("MAX_DATA_POINTS", 300))

PF_MIXTURE_WEIGHT_NORMAL = float(os.getenv("PF_MIXTURE_WEIGHT_NORMAL", 0.85))
PF_MIXTURE_JUMP_FACTOR = float(os.getenv("PF_MIXTURE_JUMP_FACTOR", 10.0)) # Slightly reduced

INVENTORY_SKEW_SENSITIVITY = float(os.getenv("INVENTORY_SKEW_SENSITIVITY", 0.002))

# === PRIMARY CHANGE FOR NARROWER SPREADS ===
ALPHA_RISK_AVERSION = float(os.getenv("ALPHA_RISK_AVERSION", 0.015)) # Significantly reduced
OPTIMAL_SPREAD_QB_QA = float(os.getenv("OPTIMAL_SPREAD_QB_QA", 0.05))
QUANTITY_MIN = float(os.getenv("QUANTITY_MIN", 1))
QUANTITY_MAX = float(os.getenv("QUANTITY_MAX", 2))
QUANTITY_STEPS = int(os.getenv("QUANTITY_STEPS", 1))
CANDIDATE_QUANTITIES = np.linspace(QUANTITY_MIN, QUANTITY_MAX, QUANTITY_STEPS).tolist()

# OPTIMAL_SPREAD_MAX_BPS is already quite tight at 6. Leave as is or ensure it's not overly constraining.
OPTIMAL_SPREAD_MAX_BPS = int(os.getenv("OPTIMAL_SPREAD_MAX_BPS", 40))
# OPTIMAL_SPREAD_N_STEPS doesn't directly make spreads wider/narrower, but more steps give finer optimization. 2 is very few.
OPTIMAL_SPREAD_N_STEPS = int(os.getenv("OPTIMAL_SPREAD_N_STEPS", 10)) # Slightly increased for better search

TICK_SIZE_FOR_SPREAD_SEARCH = float(os.getenv("TICK_SIZE_FOR_SPREAD_SEARCH", 0.01))
PRICE_TOLERANCE_TICKS = float(os.getenv("PRICE_TOLERANCE_TICKS", 2.5))
# Suggestion: Allow for 1-tick spreads if desired and appropriate
MIN_SPREAD_ABS_TICKS = int(os.getenv("MIN_SPREAD_ABS_TICKS", 2)) # Reduced to allow 1 tick

LOGGING_DIRECTORY = "data_logs"
LOGGING_FLUSH_INTERVAL_MINUTES = int(os.getenv("LOGGING_FLUSH_INTERVAL_MINUTES", 5))
LOGGING_DEQUE_MAX_LEN = MAX_DATA_POINTS

# Intelligent Order Management Parameters
MAX_TOTAL_OPEN_ORDERS = int(os.getenv("MAX_TOTAL_OPEN_ORDERS", 12))
STALE_ORDER_FAIR_PRICE_DEVIATION_BPS = int(os.getenv("STALE_ORDER_FAIR_PRICE_DEVIATION_BPS", 10))

# STALE_ORDER_AGE_SECONDS = int(os.getenv("STALE_ORDER_AGE_SECONDS", 300))
STALE_ORDER_AGE_SECONDS = int(os.getenv("STALE_ORDER_AGE_SECONDS", 500))

SCORE_WEIGHT_TTL = float(os.getenv("SCORE_WEIGHT_TTL", 0.2))
SCORE_WEIGHT_ORPHAN = float(os.getenv("SCORE_WEIGHT_ORPHAN", 0.3)) # Orphaned orders (e.g. if pair_id tracking fails or not used)
SCORE_WEIGHT_FAIR_PRICE_DEVIATION = float(os.getenv("SCORE_WEIGHT_FAIR_PRICE_DEVIATION", 0.3))
SCORE_WEIGHT_INVENTORY_PRESSURE = float(os.getenv("SCORE_WEIGHT_INVENTORY_PRESSURE", 0.2))
HARD_CANCEL_SCORE_THRESHOLD = float(os.getenv("HARD_CANCEL_SCORE_THRESHOLD", 0.7))
INVENTORY_PRESSURE_THRESHOLD = float(os.getenv("INVENTORY_PRESSURE_THRESHOLD", 5.0)) # Absolute quantity of base asset
INVENTORY_PRESSURE_PENALTY_SCALAR = float(os.getenv("INVENTORY_PRESSURE_PENALTY_SCALAR", 0.1))

# ── Risk-manager session limits ─────────────────────────────────────────────
# All thresholds are evaluated per programme run (session).  Values are        #
# expressed in *base-currency notional* (USDT for BTC-USDT, etc.) or in        #
# contract/coin units where noted.                                             #
# ----------------------------------------------------------------------------#
RISK_MAX_NET_NOTIONAL      = 3000.0    # hard cap on |position| × mid-price
RISK_MAX_POSITION_QTY      = 50.0      # hard cap on |position| in units
RISK_MAX_DAILY_LOSS        = 200.0     # realised + unrealised PnL floor
RISK_MAX_INTRADAY_DD       = 300.0     # peak-to-trough draw-down floor
RISK_MAX_MAINT_MARGIN  = 5000.0        # USD
# Location & format for the end-of-session risk report
RISK_REPORT_DIR            = "./risk_reports"
RISK_REPORT_FMT            = "csv"      # "csv" or "json"

# ── Latency watchdog (seconds) ───────────────────────────────────────────
MAX_PING_LATENCY_SEC   = 0.25      # PING = 
MAX_FEED_INTERVAL_SEC  = 9999999         # FEED GAP = 
MAX_DEC_LATENCY_SEC  = 9999999            # DECISION = PF + quoting compute time
MAX_RTT_LATENCY_SEC  = 3            # ORDER RTT = REST order round-trip
MAX_MD_LATENCY_SEC   = 999999           # market-data arrival
# ─────────────────────────────────────────────────────────────────────────────
