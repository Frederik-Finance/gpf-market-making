# Standard Library Imports
import os
import glob
from datetime import datetime
import argparse # Added for command-line parsing
import warnings

# Third-Party Library Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # For colormaps in 3D plot
from mpl_toolkits.mplot3d import Axes3D # For 3D plotting
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Default log directory - can be overridden by args
DEFAULT_LOG_DIR = "/root/binance-market-making/Market-Making-Algo/data_logs" # Example, adjust if necessary
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'charts_consolidated')

# Suppress specific warnings for a cleaner output, as done in likelihood_analysis.py
# Consider addressing underlying causes if these hide important issues.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="seaborn")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in sqrt") # From MLE
warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero encountered in log") # From GMM likelihoods
warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero encountered in true_divide") # From utility landscape
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in true_divide") # From utility landscape
warnings.filterwarnings("ignore", category=UserWarning, message=" KMeans is known to have a memory leak on Windows with MKL") # From Kmeans


# Comprehensive list of columns that might need conversion to numeric
# This list is a superset from all analyzed scripts.
POTENTIAL_NUMERIC_COLS = [
    'last_traded_price', 'E_Xt', 'Var_Xt', 'E_Zt', 'Var_Zt',
    'last_traded_volume', 'calculated_lam_t', 'ESS',
    'current_inventory_position', 'delta_skew',
    'bid_price_l1', 'ask_price_l1', 'bid_price_l2', 'ask_price_l2',
    'optimal_bid_price', 'optimal_ask_price',
    'calculated_max_expected_utility', 'avg_likelihood_normal',
    'avg_likelihood_jump', 'avg_total_predictive_likelihoods',
    'resampled_this_step', # boolean but often read as int/str
    # Quantile columns are dynamic, e.g., Xt_p10, Zt_p90
]

def load_and_prepare_data(log_directory: str, load_latest: bool = False):
    """
    Loads and prepares data from CSV log files.

    Args:
        log_directory (str): The directory containing the CSV log files.
        load_latest (bool): If True, loads only the most recent CSV file.
                              Otherwise, loads and consolidates all CSV files.

    Returns:
        pd.DataFrame or None: A DataFrame with the prepared data, or None if loading fails.
    """
    if not os.path.isdir(log_directory):
        print(f"Error: Log directory not found at {log_directory}")
        return None

    if load_latest:
        list_of_files = glob.glob(os.path.join(log_directory, '*.csv'))
        if not list_of_files:
            print(f"No CSV files found in {log_directory}")
            return None
        latest_file = max(list_of_files, key=os.path.getctime)
        print(f"Loading latest CSV: {latest_file}")
        try:
            df = pd.read_csv(latest_file)
        except Exception as e:
            print(f"Error loading CSV {latest_file}: {e}")
            return None
        df_list = [df]
    else:
        csv_files = glob.glob(os.path.join(log_directory, '*.csv'))
        if not csv_files:
            print(f"No CSV files found in directory: {log_directory}")
            return None
        print(f"Found {len(csv_files)} CSV files to consolidate.")
        df_list = []
        for file_path in csv_files:
            try:
                df_part = pd.read_csv(file_path)
                df_list.append(df_part)
            except Exception as e:
                print(f"Warning: Could not read or process {os.path.basename(file_path)}. Error: {e}")
                continue
        if not df_list:
            print("No dataframes were successfully loaded.")
            return None

    # Consolidate if multiple dataframes were loaded
    if len(df_list) > 1:
        df = pd.concat(df_list, ignore_index=True)
        print(f"Consolidated data into a single DataFrame with {len(df)} rows.")
    elif df_list:
        df = df_list[0]
    else: # Should be caught earlier, but as a safeguard
        return None

    # --- Data Cleaning and Preparation ---
    if 'timestamp' not in df.columns:
        print("Error: 'timestamp' column not found in the data.")
        return None
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sort by timestamp, crucial if files were consolidated or if a single file isn't sorted
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Identify actual numeric columns present in the DataFrame
    # Start with the predefined list
    cols_to_convert = [col for col in POTENTIAL_NUMERIC_COLS if col in df.columns]
    # Add quantile columns dynamically
    xt_quantile_cols = [col for col in df.columns if 'Xt_p' in col]
    zt_quantile_cols = [col for col in df.columns if 'Zt_p' in col]
    cols_to_convert.extend(xt_quantile_cols)
    cols_to_convert.extend(zt_quantile_cols)
    # Ensure unique columns
    cols_to_convert = sorted(list(set(cols_to_convert)))

    for col in cols_to_convert:
        # Handle boolean-like columns that might be True/False strings or 0/1
        if col == 'resampled_this_step':
            if df[col].dtype == 'object': # if it's string e.g. "True", "False"
                 df[col] = df[col].str.lower().map({'true': True, 'false': False, '1': True, '0': False, 1:True, 0:False})
            df[col] = df[col].astype(bool) # Convert to boolean
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # --- Feature Engineering (Commonly used across scripts) ---
    # Calculate log returns
    if 'last_traded_price' in df.columns and df['last_traded_price'].nunique() > 1:
        # Ensure price is positive before taking log to avoid -inf
        positive_prices = df['last_traded_price'][df['last_traded_price'] > 0]
        if not positive_prices.empty:
            df['log_returns'] = np.log(df['last_traded_price']).diff() # This will have NaNs for non-positive prices or first row
            # Fill NaNs that arise from non-positive prices with NaN, diff() already handles first row
            df.loc[df['last_traded_price'] <= 0, 'log_returns'] = np.nan


    # Calculate dt (time difference in seconds)
    if df['timestamp'].nunique() > 1:
        df['dt'] = df['timestamp'].diff().dt.total_seconds()
        # Fill the first NaN dt with a common/median dt or 0 if only one unique timestamp
        if len(df) > 1 and pd.isna(df.loc[0, 'dt']):
             median_dt = df['dt'].median()
             df.loc[0, 'dt'] = median_dt if not pd.isna(median_dt) else 0
    else:
        df['dt'] = 0


    print(f"Data loaded and prepared. DataFrame shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    # print(f"Data types:\n{df.dtypes}") # Optional: for debugging

    return df

# --- Plotting functions from analysis_script.py ---

def plot_price_distributions(df, output_dir):
    """Plots observed prices and estimated true prices (Xt)."""
    plt.figure(figsize=(18, 8))
    plt.plot(df['timestamp'], df['last_traded_price'], label='Observed Mid-Price (Yt)', alpha=0.6, color='skyblue', linewidth=1)
    if 'E_Xt' in df.columns and df['E_Xt'].notna().any():
        plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (e^E_Xt)', color='red', linewidth=1.5)

    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col and df[col].notna().any()])
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(xt_quantile_cols)))

    for i, col in enumerate(xt_quantile_cols):
        plt.plot(df['timestamp'], np.exp(df[col]), label=f'{col} (e^{col.replace("Xt_","")})', linestyle='--', alpha=0.4, color=colors[i], linewidth=1)

    plt.title('Observed and Estimated True Prices with Uncertainty Quantiles')
    plt.xlabel('Timestamp')
    plt.ylabel('Price')
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'price_distribution_quantiles.png'))
    plt.close()
    print(f"Saved price distribution with quantiles plot to {output_dir}")


# Renamed from plot_volatility_distribution to avoid conflict and be more descriptive
def plot_volatility_distribution_quantiles(df, output_dir):
    """Plots estimated volatility (Zt) with quantiles."""
    plt.figure(figsize=(18, 8))
    if 'E_Zt' in df.columns and df['E_Zt'].notna().any():
        # This assumes E_Zt is log daily volatility. sqrt(365) annualizes it.
        # A more robust approach would use actual dt if data isn't daily.
        # Keeping original logic from analysis_script.py for this specific function.
        daily_vol = np.exp(df['E_Zt'])
        annualized_vol_pct = daily_vol * np.sqrt(365) * 100
        plt.plot(df['timestamp'], annualized_vol_pct, label='Est. Annualized Vol (e^E_Zt)', color='blue', linewidth=1.5)

    zt_quantile_cols = sorted([col for col in df.columns if 'Zt_p' in col and df[col].notna().any()])
    colors = plt.cm.viridis(np.linspace(0, 1, len(zt_quantile_cols)))

    for i, col in enumerate(zt_quantile_cols):
        daily_vol_q = np.exp(df[col])
        annualized_vol_q_pct = daily_vol_q * np.sqrt(365) * 100
        plt.plot(df['timestamp'], annualized_vol_q_pct, label=f'Ann. {col.replace("Zt_","")} (%)', linestyle='--', alpha=0.5, color=colors[i], linewidth=1)

    plt.title('Estimated Annualized Volatility with Uncertainty Quantiles')
    plt.xlabel('Timestamp')
    plt.ylabel('Annualized Volatility (%)')
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'volatility_distribution_quantiles.png'))
    plt.close()
    print(f"Saved volatility distribution with quantiles plot to {output_dir}")

def plot_trading_volume(df, output_dir):
    """Plots time series of trading volume."""
    plt.figure(figsize=(18, 8))
    if 'last_traded_volume' in df.columns and df['last_traded_volume'].notna().any():
        plt.plot(df['timestamp'], df['last_traded_volume'], label='Last Traded Volume', color='green', linewidth=1.5)
        plt.title('Trading Volume Over Time')
        plt.xlabel('Timestamp')
        plt.ylabel('Volume')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'trading_volume.png'))
        plt.close()
        print(f"Saved trading volume plot to {output_dir}")
    else:
        print("Column 'last_traded_volume' not found for plotting.")


def plot_lambda_t(df, output_dir):
    """Plots time series of lam_t."""
    plt.figure(figsize=(18, 8))
    if 'calculated_lam_t' in df.columns and df['calculated_lam_t'].notna().any():
        plt.plot(df['timestamp'], df['calculated_lam_t'], label='Lambda_t (Observation Noise Factor)', color='purple', linewidth=1.5)
        plt.title('Lambda_t (Observation Noise Factor) Over Time')
        plt.xlabel('Timestamp')
        plt.ylabel('Lambda_t (Log Scale)')
        plt.legend()
        plt.grid(True, which="both", linestyle=':', alpha=0.7)
        plt.yscale('log')
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'lambda_t.png'))
        plt.close()
        print(f"Saved lambda_t plot to {output_dir}")
    else:
        print("Column 'calculated_lam_t' not found for plotting.")

def plot_ess_and_resampling(df, output_dir):
    """Plots ESS and highlights resampling events."""
    fig, ax1 = plt.subplots(figsize=(18, 8))

    if 'ESS' in df.columns and df['ESS'].notna().any():
        color = 'steelblue'
        ax1.set_xlabel('Timestamp')
        ax1.set_ylabel('ESS', color=color)
        ax1.plot(df['timestamp'], df['ESS'], color=color, label='ESS', linewidth=1.5)
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(True, axis='y', linestyle=':', alpha=0.7)

    resample_times = pd.Series(dtype='datetime64[ns]') # Initialize empty series
    if 'resampled_this_step' in df.columns and df['resampled_this_step'].notna().any():
        ax2 = ax1.twinx()
        color = 'crimson'
        ax2.set_ylabel('Resampled (Event)', color=color)
        # Ensure 'resampled_this_step' is boolean for correct filtering
        resample_times = df[df['resampled_this_step'].astype(bool)]['timestamp']
        if not resample_times.empty:
            for rt_idx, rt in enumerate(resample_times):
                ax2.axvline(rt, color=color, linestyle='--', alpha=0.6, linewidth=1, label='Resample Event' if rt_idx == 0 else "")
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['False', 'True'])


    fig.suptitle('Effective Sample Size (ESS) and Resampling Events', fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    lines, labels = [], []
    if 'ax1' in locals() and ax1 is not None:
        l, la = ax1.get_legend_handles_labels()
        lines.extend(l)
        labels.extend(la)
    if 'ax2' in locals() and ax2 is not None and not resample_times.empty:
        l2, la2 = ax2.get_legend_handles_labels()
        unique_la2 = [lbl for lbl in la2 if lbl not in labels]
        unique_l2 = [hnd for i, hnd in enumerate(l2) if la2[i] in unique_la2]
        lines.extend(unique_l2)
        labels.extend(unique_la2)

    if lines:
        fig.legend(lines, labels, loc='upper right', bbox_to_anchor=(0.95, 0.93))

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'ess_resampling.png'))
    plt.close()
    print(f"Saved ESS and resampling plot to {output_dir}")

def plot_inventory_and_skew(df, output_dir):
    """Plots current inventory and delta_skew."""
    fig, ax1 = plt.subplots(figsize=(18, 8))

    if 'current_inventory_position' in df.columns and df['current_inventory_position'].notna().any():
        color = 'forestgreen'
        ax1.set_xlabel('Timestamp')
        ax1.set_ylabel('Inventory Position', color=color)
        ax1.plot(df['timestamp'], df['current_inventory_position'], color=color, label='Inventory', linewidth=1.5)
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(True, axis='y', linestyle=':', alpha=0.7)
        ax1.axhline(0, color='gray', linestyle='--', linewidth=0.8)


    if 'delta_skew' in df.columns and df['delta_skew'].notna().any():
        ax2 = ax1.twinx()
        color = 'darkorange'
        ax2.set_ylabel('Delta Skew', color=color)
        ax2.plot(df['timestamp'], df['delta_skew'], color=color, label='Delta Skew', linestyle=':', linewidth=1.5)
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.axhline(0, color='gray', linestyle='--', linewidth=0.8)

    fig.suptitle('Inventory Position and Quoting Skew', fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    lines, labels = [], []
    if 'ax1' in locals() and ax1 is not None:
        l, la = ax1.get_legend_handles_labels()
        lines.extend(l)
        labels.extend(la)
    if 'ax2' in locals() and ax2 is not None:
        l2, la2 = ax2.get_legend_handles_labels()
        lines.extend(l2)
        labels.extend(la2)

    if lines:
        fig.legend(lines, labels, loc='upper right', bbox_to_anchor=(0.95, 0.93))
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'inventory_skew.png'))
    plt.close()
    print(f"Saved inventory and skew plot to {output_dir}")

def plot_order_book_depth_example(df, output_dir):
    """Plots an example of order book depth over time (L1 & L2)."""
    plt.figure(figsize=(18, 8))
    plot_occurred = False
    if 'bid_price_l1' in df.columns and df['bid_price_l1'].notna().any() and \
       'ask_price_l1' in df.columns and df['ask_price_l1'].notna().any():
        plt.plot(df['timestamp'], df['bid_price_l1'], label='Best Bid (L1)', color='mediumseagreen', alpha=0.8, linewidth=1)
        plt.plot(df['timestamp'], df['ask_price_l1'], label='Best Ask (L1)', color='lightcoral', alpha=0.8, linewidth=1)
        plot_occurred = True
    if 'bid_price_l2' in df.columns and df['bid_price_l2'].notna().any() and \
       'ask_price_l2' in df.columns and df['ask_price_l2'].notna().any():
        plt.plot(df['timestamp'], df['bid_price_l2'], label='Bid L2', color='darkgreen', linestyle='--', alpha=0.6, linewidth=1)
        plt.plot(df['timestamp'], df['ask_price_l2'], label='Ask L2', color='darkred', linestyle='--', alpha=0.6, linewidth=1)
        plot_occurred = True

    if 'last_traded_price' in df.columns and df['last_traded_price'].notna().any():
        plt.plot(df['timestamp'], df['last_traded_price'], label='Mid-Price (Observed Yt)', color='black', linestyle=':', alpha=0.7, linewidth=1.5)
        plot_occurred = True

    if 'E_Xt' in df.columns and df['E_Xt'].notna().any():
        plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (e^E_Xt)', color='dodgerblue', linewidth=1.5, linestyle='-')
        plot_occurred = True


    if not plot_occurred:
        print("Skipping order book depth plot as no relevant L1/L2 or price columns were found.")
        plt.close()
        return

    plt.title('Order Book Depth, Mid-Price, and Estimated True Price')
    plt.xlabel('Timestamp')
    plt.ylabel('Price')
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'order_book_mid_true_price.png'))
    plt.close()
    print(f"Saved order book depth, mid-price, and true price plot to {output_dir}")


def plot_estimated_true_price_vs_optimal_quotes(df, output_dir):
    """Plots estimated true price, observed mid, and optimal bid/ask quotes."""
    plt.figure(figsize=(18, 8))
    plot_made = False

    if 'E_Xt' in df.columns and df['E_Xt'].notna().any():
        plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (e^E_Xt)', color='red', linewidth=2, zorder=5)
        plot_made = True

    if 'last_traded_price' in df.columns and df['last_traded_price'].notna().any():
        plt.plot(df['timestamp'], df['last_traded_price'], label='Observed Mid-Price (Yt)', color='skyblue', alpha=0.7, linewidth=1, zorder=1)
        plot_made = True

    if 'optimal_bid_price' in df.columns and df['optimal_bid_price'].notna().any():
        plt.plot(df['timestamp'], df['optimal_bid_price'], label='Optimal Bid', color='forestgreen', linestyle='--', linewidth=1.5, zorder=3)
        plot_made = True

    if 'optimal_ask_price' in df.columns and df['optimal_ask_price'].notna().any():
        plt.plot(df['timestamp'], df['optimal_ask_price'], label='Optimal Ask', color='crimson', linestyle='--', linewidth=1.5, zorder=3)
        plot_made = True

    if not plot_made:
        print("Skipping true price vs optimal quotes: Missing E_Xt, optimal_bid, or optimal_ask.")
        plt.close()
        return

    plt.title('Estimated True Price, Observed Mid, and Optimal Quotes')
    plt.xlabel('Timestamp')
    plt.ylabel('Price')
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'true_price_vs_optimal_quotes.png'))
    plt.close()
    print(f"Saved true price vs optimal quotes plot to {output_dir}")


def plot_spread_analysis(df, output_dir):
    """Plots calculated optimal spread vs. market L1 spread."""
    plt.figure(figsize=(18, 8))
    plot_made = False

    if 'optimal_bid_price' in df.columns and df['optimal_bid_price'].notna().any() and \
       'optimal_ask_price' in df.columns and df['optimal_ask_price'].notna().any():
        df['optimal_spread'] = df['optimal_ask_price'] - df['optimal_bid_price']
        plt.plot(df['timestamp'], df['optimal_spread'], label='Calculated Optimal Spread', color='purple', linewidth=1.5)
        plot_made = True

    if 'bid_price_l1' in df.columns and df['bid_price_l1'].notna().any() and \
       'ask_price_l1' in df.columns and df['ask_price_l1'].notna().any():
        df['market_l1_spread'] = df['ask_price_l1'] - df['bid_price_l1']
        plt.plot(df['timestamp'], df['market_l1_spread'], label='Market L1 Spread', color='orange', linestyle='--', alpha=0.8, linewidth=1.5)
        plot_made = True

    if not plot_made:
        print("Skipping spread analysis: Missing optimal or L1 bid/ask prices.")
        plt.close()
        return

    plt.title('Optimal Spread vs. Market L1 Spread')
    plt.xlabel('Timestamp')
    plt.ylabel('Spread Value')
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'spread_analysis.png'))
    plt.close()
    print(f"Saved spread analysis plot to {output_dir}")

def plot_innovations(df, output_dir):
    """Plots the innovation: log(observed_mid) - E_Xt."""
    plt.figure(figsize=(18, 8))
    if 'last_traded_price' in df.columns and df['last_traded_price'].notna().any() and \
       'E_Xt' in df.columns and df['E_Xt'].notna().any():
        # df_valid = df.dropna(subset=['last_traded_price', 'E_Xt']) # Already handled by .notna().any()
        df_valid = df.copy() # Work on a copy
        # Ensure last_traded_price is positive before taking log
        df_valid = df_valid[df_valid['last_traded_price'] > 0]
        if not df_valid.empty:
            df_valid['innovation'] = np.log(df_valid['last_traded_price']) - df_valid['E_Xt']
            plt.plot(df_valid['timestamp'], df_valid['innovation'], label='Innovation (log(Yt) - E_Xt)', color='teal', linewidth=1)
            plt.axhline(0, color='black', linestyle='--', linewidth=0.8)

            rolling_window = min(len(df_valid) // 10, 50)
            if rolling_window > 1: # Ensure window size is at least 2 for rolling operations
                plt.plot(df_valid['timestamp'], df_valid['innovation'].rolling(window=rolling_window, center=True).mean(),
                         label=f'Rolling Mean ({rolling_window}pts)', color='orange', linestyle='-', linewidth=1.5)
                plt.plot(df_valid['timestamp'], df_valid['innovation'].rolling(window=rolling_window, center=True).std(),
                         label=f'Rolling Std ({rolling_window}pts)', color='magenta', linestyle=':', linewidth=1.5)

            plt.title('Particle Filter Innovation (log(Observed Mid) - E_Xt)')
            plt.xlabel('Timestamp')
            plt.ylabel('Innovation Value')
            plt.legend(loc='best')
            plt.grid(True, linestyle=':', alpha=0.7)
            plt.tight_layout()
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(os.path.join(output_dir, 'innovations.png'))
            print(f"Saved innovations plot to {output_dir}")
        else:
            print("No valid data for innovations plot (e.g., non-positive prices or NaNs).")
    else:
        print("Skipping innovations plot: Missing last_traded_price or E_Xt.")
    plt.close()


def plot_gmm_likelihood_components(df, output_dir):
    """Plots the average likelihoods of GMM components if available."""
    plt.figure(figsize=(18, 8))
    plot_made = False
    if 'avg_likelihood_normal' in df.columns and df['avg_likelihood_normal'].notna().any():
        plt.plot(df['timestamp'], df['avg_likelihood_normal'], label='Avg. Likelihood (Normal Comp.)', color='dodgerblue', alpha=0.8, linewidth=1.5)
        plot_made = True
    if 'avg_likelihood_jump' in df.columns and df['avg_likelihood_jump'].notna().any():
        plt.plot(df['timestamp'], df['avg_likelihood_jump'], label='Avg. Likelihood (Jump Comp.)', color='salmon', alpha=0.8, linewidth=1.5)
        plot_made = True
    if 'avg_total_predictive_likelihoods' in df.columns and df['avg_total_predictive_likelihoods'].notna().any():
        plt.plot(df['timestamp'], df['avg_total_predictive_likelihoods'], label='Avg. Total Predictive Likelihood', color='black', linestyle=':', alpha=0.7, linewidth=1)
        plot_made = True

    if not plot_made:
        print("Skipping GMM likelihood components plot: No relevant columns found.")
        plt.close()
        return

    plt.title('Average Likelihood of GMM Components')
    plt.xlabel('Timestamp')
    plt.ylabel('Average Likelihood (Log Scale)')
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.yscale('log')
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'gmm_likelihood_components.png'))
    plt.close()
    print(f"Saved GMM likelihood components plot to {output_dir}")

def plot_expected_utility(df, output_dir):
    """Plots the calculated maximum expected utility over time."""
    plt.figure(figsize=(18, 8))
    if 'calculated_max_expected_utility' in df.columns and df['calculated_max_expected_utility'].notna().any():
        plt.plot(df['timestamp'], df['calculated_max_expected_utility'], label='Max Expected Utility', color='darkviolet', linewidth=1.5)
        plt.title('Calculated Maximum Expected Utility Over Time')
        plt.xlabel('Timestamp')
        plt.ylabel('Expected Utility')
        plt.legend(loc='best')
        plt.grid(True, linestyle=':', alpha=0.7)

        min_util = df['calculated_max_expected_utility'].min()
        max_util = df['calculated_max_expected_utility'].max()
        if pd.notna(min_util) and pd.notna(max_util) and \
           min_util < 0 and max_util > 0 and \
           (abs(min_util) > 1e-5 or abs(max_util) > 1e-5):
            plt.yscale('symlog', linthresh=1e-5)
            plt.ylabel('Expected Utility (Symlog Scale)')

        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'max_expected_utility.png'))
        plt.close()
        print(f"Saved max expected utility plot to {output_dir}")
    else:
        print("Skipping max expected utility plot: Column not found.")

# --- End of plotting functions from analysis_script.py ---

# --- Functions from calculate_mse.py ---
from scipy import stats # For stats.norm.fit

def calculate_one_step_ahead_mse(df: pd.DataFrame):
    """
    Calculates the one-step-ahead Mean Squared Error (MSE) of the particle
    filter's price estimate.
    Prints MSE and RMSE.
    """
    if not all(col in df.columns for col in ['E_Xt', 'last_traded_price']):
        print("Missing 'E_Xt' or 'last_traded_price' columns for MSE calculation.")
        return None, None

    print("\n" + "="*50)
    print("Calculating One-Step-Ahead Particle Filter MSE...")
    print("="*50)

    df_mse = df.copy()
    df_mse['E_Xt_previous_step'] = df_mse['E_Xt'].shift(1)

    # Filter for active steps (where price actually changed) and drop NaNs from shift or missing data
    # Ensure 'last_traded_price' has a diff method (i.e., it's numeric)
    if pd.api.types.is_numeric_dtype(df_mse['last_traded_price']):
        price_changes = df_mse['last_traded_price'].diff()
        df_active = df_mse[(price_changes != 0)].copy()
    else: # If not numeric, cannot calculate diff reliably, use all data
        print("Warning: 'last_traded_price' is not numeric, cannot filter by price changes for MSE.")
        df_active = df_mse.copy()

    df_active.dropna(subset=['last_traded_price', 'E_Xt_previous_step'], inplace=True)

    if df_active.empty:
        print("Not enough data for MSE calculation after filtering and NaN removal.")
        return None, None

    actual_price = df_active['last_traded_price']
    # Ensure E_Xt_previous_step is numeric before exponentiating
    if not pd.api.types.is_numeric_dtype(df_active['E_Xt_previous_step']):
        print("Error: 'E_Xt_previous_step' is not numeric. Cannot calculate predicted price.")
        return None, None

    predicted_price = np.exp(df_active['E_Xt_previous_step'])

    # Ensure actual_price and predicted_price are numeric before subtraction
    if not (pd.api.types.is_numeric_dtype(actual_price) and pd.api.types.is_numeric_dtype(predicted_price)):
        print("Error: Actual or predicted prices are not numeric. Cannot calculate squared errors.")
        return None, None

    squared_errors = (actual_price - predicted_price)**2

    mean_squared_error = squared_errors.mean()
    root_mean_squared_error = np.sqrt(mean_squared_error)

    print(f"Total data points considered (original df): {len(df)}")
    print(f"Data points used for MSE after filtering: {len(df_active)}")
    print("\n--- Results (One-Step-Ahead MSE) ---")
    print(f"Mean Squared Error (MSE): {mean_squared_error:.6f}")
    print(f"Root Mean Squared Error (RMSE): {root_mean_squared_error:.6f}")
    return mean_squared_error, root_mean_squared_error

def plot_estimated_price_with_credible_interval(df, output_dir):
    """
    Plots the observed mid-price vs the filter's estimated true price,
    with a shaded credible interval. (From calculate_mse.py)
    """
    print("Generating plot: Estimated Price with Credible Interval...")
    required_cols = ['timestamp', 'last_traded_price', 'E_Xt']
    if not all(col in df.columns and df[col].notna().any() for col in required_cols):
        print(f"Skipping plot: Missing or all-NaN data in one of {required_cols}.")
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(18, 9))

    plt.plot(df['timestamp'], df['last_traded_price'], label='Observed Mid-Price', color='dodgerblue', linewidth=1.5)
    plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (E[exp(Xt)|Gt])', color='darkorange', linestyle='--', linewidth=1.7)

    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col and df[col].notna().any()])
    if len(xt_quantile_cols) >= 2:
        lower_bound_col = xt_quantile_cols[0]
        upper_bound_col = xt_quantile_cols[-1]
        try:
            lower_percent = int(lower_bound_col.split('p')[-1])
            upper_percent = int(upper_bound_col.split('p')[-1])
            interval_percent = upper_percent - lower_percent
            print(f"Using {interval_percent}% credible interval ({lower_bound_col}, {upper_bound_col})")
            plt.fill_between(df['timestamp'],
                             np.exp(df[lower_bound_col]),
                             np.exp(df[upper_bound_col]),
                             color='grey', alpha=0.3, label=f'{interval_percent}% Credible Interval')
        except ValueError:
            print(f"Warning: Could not parse percentage from quantile column names: {lower_bound_col}, {upper_bound_col}")
    else:
        print("Skipping credible interval: Not enough quantile columns ('Xt_p...').")

    plt.title('Observed Mid-Price vs. Estimated True Price (MSE version)', fontsize=20, pad=20)
    plt.xlabel('Timestamp', fontsize=14)
    plt.ylabel('Asset Price', fontsize=14)
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'mse_estimated_price_credible_interval.png'))
    plt.close()
    print(f"Saved mse_estimated_price_credible_interval.png to {output_dir}")


def plot_quoting_strategy_mse(df, output_dir): # Renamed to avoid conflict if a similar general one exists
    """
    Plots the optimal bid and ask prices against the credible interval
    of the estimated true price. (From calculate_mse.py)
    """
    print("Generating plot: Optimal Quoting Strategy (MSE version)...")
    required_cols = ['timestamp', 'optimal_bid_price', 'optimal_ask_price']
    if not all(col in df.columns and df[col].notna().any() for col in required_cols):
        print(f"Skipping plot: Missing or all-NaN data in one of {required_cols}.")
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(18, 9))

    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col and df[col].notna().any()])
    if len(xt_quantile_cols) >= 2:
        lower_bound_col = xt_quantile_cols[0]
        upper_bound_col = xt_quantile_cols[-1]
        try:
            lower_percent_str = lower_bound_col.split('p')[-1]
            upper_percent_str = upper_bound_col.split('p')[-1]
            interval_percent = int(upper_percent_str) - int(lower_percent_str)
            print(f"Using {interval_percent}% credible interval for quoting strategy plot.")
            plt.fill_between(df['timestamp'],
                             np.exp(df[lower_bound_col]),
                             np.exp(df[upper_bound_col]),
                             color='grey', alpha=0.3, label=f'{interval_percent}% Credible Interval')
        except ValueError:
            print(f"Warning: Could not parse percentage from quantile column names for quoting strategy: {lower_bound_col}, {upper_bound_col}")

    plt.plot(df['timestamp'], df['optimal_bid_price'], label='Optimal Bid Price', color='green', linewidth=1.5)
    plt.plot(df['timestamp'], df['optimal_ask_price'], label='Optimal Ask Price', color='red', linewidth=1.5)

    plt.title('Optimal Quoting Strategy (MSE version)', fontsize=20, pad=20)
    plt.xlabel('Timestamp', fontsize=14)
    plt.ylabel('Asset Price', fontsize=14)
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'mse_quoting_strategy.png'))
    plt.close()
    print(f"Saved mse_quoting_strategy.png to {output_dir}")


def plot_log_return_distribution_mse(df, output_dir): # Renamed
    """ Plots log return distribution with normal fit. (From calculate_mse.py)"""
    if 'log_returns' not in df.columns or df['log_returns'].isna().all():
        print("Skipping log return distribution (MSE): 'log_returns' column missing or all NaN.")
        return

    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 50: # Arbitrary threshold for meaningful plot
        print(f"Skipping log return distribution (MSE): Not enough data points ({len(log_returns)}).")
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.histplot(log_returns, kde=True, stat="density", label='Empirical Distribution', color='dodgerblue', bins=250, ax=ax)

    try:
        mu, std = stats.norm.fit(log_returns)
        x = np.linspace(log_returns.min(), log_returns.max(), 500)
        p = stats.norm.pdf(x, mu, std)
        ax.plot(x, p, 'r--', linewidth=2, label=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})')
    except Exception as e:
        print(f"Could not fit or plot normal distribution for log returns (MSE): {e}")

    ax.set_yscale('log')
    ax.set_title('Distribution of Market Log Returns vs. Normal Distribution (Log Scale, MSE version)', fontsize=16)
    ax.set_xlabel('Log Return', fontsize=12)
    ax.set_ylabel('Density (Log Scale)', fontsize=12)
    ax.legend()
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'mse_empirical_returns_distribution.png'))
    plt.close()
    print(f"Saved mse_empirical_returns_distribution.png to {output_dir}")

def plot_volatility_timeseries_mse(df, output_dir): # Renamed
    """ Plots estimated annualized volatility over time. (From calculate_mse.py)"""
    if 'E_Zt' not in df.columns or df['E_Zt'].isna().all():
        print("Skipping volatility timeseries (MSE): 'E_Zt' column missing or all NaN.")
        return

    plt.figure(figsize=(18, 8))
    plt.style.use('seaborn-v0_8-whitegrid')

    # Use 'dt' from load_and_prepare_data if available, otherwise default
    if 'dt' in df.columns and df['dt'].notna().any() and df['dt'].median() > 0 :
        dt_seconds = df['dt'].median()
    else:
        print("Warning: 'dt' column not available or invalid for volatility annualization. Defaulting to 1 second.")
        dt_seconds = 1

    # Ensure dt_seconds is positive to avoid division by zero or sqrt of negative
    if dt_seconds <= 0:
        print(f"Warning: Calculated dt_seconds is {dt_seconds}. Defaulting to 1 second for annualization.")
        dt_seconds = 1

    annualization_factor = np.sqrt((365 * 24 * 60 * 60) / dt_seconds) if dt_seconds > 0 else np.sqrt(365 * 24 * 60 * 60)


    annualized_vol_pct = np.exp(df['E_Zt']) * annualization_factor * 100
    plt.plot(df['timestamp'], annualized_vol_pct, label='Est. Annualized Volatility (%)', color='blue', linewidth=1.5)

    zt_quantile_cols = sorted([col for col in df.columns if 'Zt_p' in col and df[col].notna().any()])
    colors = plt.cm.viridis(np.linspace(0, 1, len(zt_quantile_cols)))
    for i, col in enumerate(zt_quantile_cols):
        annualized_vol_q_pct = np.exp(df[col]) * annualization_factor * 100
        plt.plot(df['timestamp'], annualized_vol_q_pct, label=f'p{col.split("p")[-1]}', linestyle='--', alpha=0.5, color=colors[i], linewidth=1)

    plt.title('Time Series: Estimated Annualized Volatility (MSE version)', fontsize=16)
    plt.xlabel('Timestamp', fontsize=12)
    plt.ylabel('Annualized Volatility (%)', fontsize=12)
    plt.legend(loc='upper left', fontsize='small')
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'mse_timeseries_volatility_state.png'))
    plt.close()
    print(f"Saved mse_timeseries_volatility_state.png to {output_dir}")

# --- End of functions from calculate_mse.py ---

# --- Functions from empirical_analysis.py ---
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def plot_log_return_distribution_plotly(df, output_dir):
    """
    Plots the distribution of log returns using Plotly, with subplots for full distribution and tails.
    (From empirical_analysis.py)
    """
    if 'log_returns' not in df.columns or df['log_returns'].isna().all():
        print("Skipping Plotly log return distribution: 'log_returns' column missing or all NaN.")
        return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 50:
        print(f"Skipping Plotly log return distribution: Not enough data points ({len(log_returns)}).")
        return

    print("Generating Plotly log return distribution plot...")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.1,
                        subplot_titles=('Full Distribution (Log Scale on Y-Axis)', 'Zoom on Tails'))

    fig.add_trace(go.Histogram(x=log_returns, name='Empirical Distribution',
                               histnorm='probability density', nbinsx=250,
                               marker_color='dodgerblue', opacity=0.7),
                  row=1, col=1)

    try:
        mu, std = stats.norm.fit(log_returns)
        x_fit = np.linspace(log_returns.min(), log_returns.max(), 500)
        p_fit = stats.norm.pdf(x_fit, mu, std)
        fig.add_trace(go.Scatter(x=x_fit, y=p_fit, mode='lines',
                                 name=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})',
                                 line=dict(color='red', dash='dash')),
                      row=1, col=1)

        tail_threshold = 4 * std # Define tail_threshold here after std is calculated
        tails_data = log_returns[np.abs(log_returns) > tail_threshold]
        fig.add_trace(go.Histogram(x=tails_data, name=f'Empirical Tails (> {tail_threshold:.2e})',
                                   histnorm='probability density', nbinsx=50,
                                   marker_color='orangered'),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=x_fit, y=p_fit, mode='lines',
                                 name=f'Normal Fit (Tails)', showlegend=False, # Avoid duplicate legend
                                 line=dict(color='red', dash='dash')),
                      row=2, col=1)
    except Exception as e:
        print(f"Could not fit or plot normal distribution for Plotly log returns: {e}")
        # If fit fails, still plot histogram for tails if data exists
        if 'tails_data' not in locals() and 'std' in locals() : # std might not be defined if fit fails early
             tail_threshold_default = log_returns.std() * 4
             tails_data = log_returns[np.abs(log_returns) > tail_threshold_default]
        if 'tails_data' in locals() and not tails_data.empty:
            fig.add_trace(go.Histogram(x=tails_data, name=f'Empirical Tails (Fit Failed)',
                                   histnorm='probability density', nbinsx=50,
                                   marker_color='orangered'),
                      row=2, col=1)


    fig.update_yaxes(title_text='Density (Log Scale)', type="log", row=1, col=1)
    fig.update_yaxes(title_text='Density', row=2, col=1)
    fig.update_xaxes(title_text='Log Return', row=2, col=1)

    fig.update_layout(title_text='Distribution of Market Log Returns vs. Normal Distribution (Plotly)',
                      title_x=0.5, height=800, bargap=0.1)

    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'plotly_empirical_returns_distribution.html')
    fig.write_html(file_path)
    print(f"Saved Plotly log return distribution to {file_path}")

def plot_price_filter_state_plotly_zoomed(df, output_dir, start_date_str=None, end_date_str=None):
    """
    Plots a zoomed-in view of the observed price and estimated true price using Plotly.
    (From empirical_analysis.py)
    Allows specifying date range for zoom. If not provided, attempts to plot full range or a sample.
    """
    print("Generating Plotly zoomed price and filter state plot...")
    if 'timestamp' not in df.columns:
        print("Skipping Plotly zoomed price plot: 'timestamp' column missing.")
        return

    df_plot = df.copy()
    if 'timestamp' in df_plot.columns:
        df_plot = df_plot.set_index('timestamp')
    else:
        print("Timestamp column not found for indexing.")
        return

    if start_date_str and end_date_str:
        try:
            df_plot = df_plot.loc[start_date_str:end_date_str]
            print(f"Plotting zoomed price view for date range: {start_date_str} to {end_date_str}")
            if df_plot.empty:
                print(f"No data found for the specified date range: {start_date_str} to {end_date_str}. Plotting full range instead if available.")
                df_plot = df.set_index('timestamp') # Reset to full data
        except Exception as e:
            print(f"Error slicing data for date range {start_date_str}-{end_date_str}: {e}. Plotting full range.")
            df_plot = df.set_index('timestamp') # Reset to full data
    elif df_plot.empty:
         print("DataFrame is empty before date range selection.")
         return

    if df_plot.empty:
        print("No data to plot for Plotly zoomed price/filter state.")
        return

    fig = go.Figure()

    # Credible Interval
    xt_quantile_cols = sorted([col for col in df_plot.columns if 'Xt_p' in col and df_plot[col].notna().any()])
    if len(xt_quantile_cols) >= 2:
        lower_bound_col = xt_quantile_cols[0]
        upper_bound_col = xt_quantile_cols[-1]
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[lower_bound_col]),
                                 mode='lines', line=dict(width=0), showlegend=False, name=f'{lower_bound_col}_fill'))
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[upper_bound_col]),
                                 mode='lines', line=dict(width=0), fill='tonexty',
                                 fillcolor='rgba(211,211,211,0.5)', name='Credible Interval'))

    # Main price traces
    if 'last_traded_price' in df_plot.columns and df_plot['last_traded_price'].notna().any():
        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['last_traded_price'],
                                 mode='lines', name='Observed Price (Yt)',
                                 line=dict(color='skyblue', width=2)))

    if 'E_Xt' in df_plot.columns and df_plot['E_Xt'].notna().any():
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot['E_Xt']),
                                 mode='lines', name='Estimated True Price (e^E[Xt])',
                                 line=dict(color='red', width=2.5)))

    fig.update_layout(title_text='Time Series: Observed Price and Estimated True Price (Plotly Zoomed)',
                      title_x=0.5, xaxis_title='Timestamp', yaxis_title='Price', height=600)

    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'plotly_price_filter_state_zoomed.html')
    fig.write_html(file_path)
    print(f"Saved Plotly zoomed price/filter state to {file_path}")


def plot_volatility_timeseries_plotly_zoomed(df, output_dir, start_date_str=None, end_date_str=None):
    """
    Plots a zoomed-in view of the estimated annualized volatility using Plotly.
    (From empirical_analysis.py)
    Allows specifying date range for zoom. If not provided, attempts to plot full range or a sample.
    """
    print("Generating Plotly zoomed volatility timeseries plot...")
    if 'E_Zt' not in df.columns or df['E_Zt'].isna().all():
        print("Skipping Plotly zoomed volatility: 'E_Zt' column missing or all NaN.")
        return

    df_plot = df.copy()
    if 'timestamp' in df_plot.columns:
        df_plot = df_plot.set_index('timestamp')
    else:
        print("Timestamp column not found for indexing for Plotly volatility plot.")
        return

    if start_date_str and end_date_str:
        try:
            df_plot = df_plot.loc[start_date_str:end_date_str]
            print(f"Plotting zoomed volatility view for date range: {start_date_str} to {end_date_str}")
            if df_plot.empty:
                print(f"No data found for the specified date range: {start_date_str} to {end_date_str} for volatility. Plotting full range.")
                df_plot = df.set_index('timestamp')
        except Exception as e:
            print(f"Error slicing data for volatility date range {start_date_str}-{end_date_str}: {e}. Plotting full range.")
            df_plot = df.set_index('timestamp')
    elif df_plot.empty:
        print("DataFrame is empty before date range selection for Plotly volatility plot.")
        return

    if df_plot.empty:
        print("No data to plot for Plotly zoomed volatility.")
        return

    fig = go.Figure()

    # Robust annualization factor using 'dt' if available
    if 'dt' in df_plot.columns and df_plot['dt'].notna().any() and df_plot['dt'].median() > 0:
        dt_seconds = df_plot['dt'].median()
    elif 'dt' in df.columns and df['dt'].notna().any() and df['dt'].median() > 0 : # Check original df if df_plot is sliced
        dt_seconds = df['dt'].median()
    else:
        print("Warning: 'dt' column not available or invalid for Plotly volatility annualization. Defaulting to np.sqrt(365).")
        # Fallback to simple annualization if dt is not reliable, this is less accurate
        # but matches one of the original script's behavior if dt wasn't used there.
        annualization_factor = np.sqrt(365)
        dt_seconds = None # Flag that we used a fallback

    if dt_seconds and dt_seconds > 0:
         annualization_factor = np.sqrt((365 * 24 * 60 * 60) / dt_seconds)
    elif not dt_seconds : # Already set to np.sqrt(365)
        pass # annualization_factor is already set
    else: # dt_seconds is 0 or negative
        print(f"Warning: dt_seconds is {dt_seconds}. Using simple annualization factor sqrt(365).")
        annualization_factor = np.sqrt(365)


    # Credible Interval for Volatility
    zt_quantile_cols = sorted([col for col in df_plot.columns if 'Zt_p' in col and df_plot[col].notna().any()])
    if len(zt_quantile_cols) >= 2:
        lower_bound_col = zt_quantile_cols[0]
        upper_bound_col = zt_quantile_cols[-1]
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[lower_bound_col]) * annualization_factor * 100,
                                 mode='lines', line=dict(width=0), showlegend=False, name=f'{lower_bound_col}_fill_vol'))
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[upper_bound_col]) * annualization_factor * 100,
                                 mode='lines', line=dict(width=0), fill='tonexty',
                                 fillcolor='rgba(211,211,211,0.5)', name='Credible Interval (Volatility)'))

    # Main volatility trace
    annualized_vol_pct = np.exp(df_plot['E_Zt']) * annualization_factor * 100
    fig.add_trace(go.Scatter(x=df_plot.index, y=annualized_vol_pct,
                             mode='lines', name='Est. Annualized Volatility (%)',
                             line=dict(color='blue', width=2.5)))

    fig.update_layout(title_text='Time Series: Estimated Annualized Volatility (Plotly Zoomed)',
                      title_x=0.5, xaxis_title='Timestamp', yaxis_title='Annualized Volatility (%)', height=600)

    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'plotly_volatility_timeseries_zoomed.html')
    fig.write_html(file_path)
    print(f"Saved Plotly zoomed volatility timeseries to {file_path}")

# --- End of functions from empirical_analysis.py ---

# --- Functions from likelihood_analysis.py ---
import warnings

# Suppress specific warnings for a cleaner output, as done in likelihood_analysis.py
# Consider addressing underlying causes if these hide important issues.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="seaborn") # Be specific if possible


def plot_log_return_distribution_likelihood(df, output_dir):
    """ Detailed matplotlib plot of log returns with subplots for tails. (From likelihood_analysis.py) """
    if 'log_returns' not in df.columns or df['log_returns'].isna().all():
        print("Skipping likelihood log return distribution: 'log_returns' column missing or all NaN.")
        return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 50:
        print(f"Skipping likelihood log return distribution: Not enough data points ({len(log_returns)}).")
        return

    print("Generating likelihood log return distribution plot...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Distribution of Market Log Returns vs. Normal Distribution (Likelihood Version)', fontsize=20, y=0.96)

    sns.histplot(log_returns, kde=False, stat="density", label='Empirical Distribution', color='dodgerblue', bins=250, ax=ax1, alpha=0.7)

    try:
        mu, std = stats.norm.fit(log_returns)
        x_fit = np.linspace(log_returns.min(), log_returns.max(), 500)
        p_fit = stats.norm.pdf(x_fit, mu, std)
        ax1.plot(x_fit, p_fit, 'r--', linewidth=2, label=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})')
        ax1.text(0.05, 0.95, 'Log scale reveals the "fat tails" that are\nmuch larger than the normal fit predicts.',
                 transform=ax1.transAxes, fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round,pad=0.5', fc='ivory', alpha=0.8))

        tail_threshold = 4 * std
        tails_data = log_returns[np.abs(log_returns) > tail_threshold]
        sns.histplot(tails_data, kde=False, stat="density", color='orangered', bins=50, ax=ax2, label=f'Empirical Tails (> {tail_threshold:.2e})')
        ax2.plot(x_fit, p_fit, 'r--', linewidth=2) # Plot normal fit line on tail plot as well
        ax2.set_title(f'Zoom on Tails (Events Beyond 4 Std Dev)', fontsize=14)
        ax2.legend()

    except Exception as e:
        print(f"Could not fit or plot normal distribution for likelihood log returns: {e}")

    ax1.set_yscale('log')
    ax1.set_title('Full Distribution (Log Scale on Y-Axis)', fontsize=14)
    ax1.set_ylabel('Density (Log Scale)')
    ax1.legend()

    ax2.set_xlabel('Log Return', fontsize=12)
    ax2.set_ylabel('Density')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'likelihood_log_returns_dist.png')
    plt.savefig(file_path)
    plt.close()
    print(f"Saved likelihood log return distribution to {file_path}")

def plot_log_return_qq_likelihood(df, output_dir):
    """ Q-Q plot of log returns vs Normal. (From likelihood_analysis.py) """
    if 'log_returns' not in df.columns or df['log_returns'].isna().all():
        print("Skipping likelihood Q-Q plot: 'log_returns' column missing or all NaN.")
        return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 20:
        print(f"Skipping likelihood Q-Q plot: Not enough data points ({len(log_returns)}).")
        return

    print("Generating likelihood Q-Q plot for log returns...")
    # Filter outliers for better visualization of the main distribution body in Q-Q plot
    lower_bound = log_returns.quantile(0.005)
    upper_bound = log_returns.quantile(0.995)
    log_returns_filtered = log_returns[(log_returns >= lower_bound) & (log_returns <= upper_bound)]
    if len(log_returns_filtered) < 20 :
        print(f"Skipping likelihood Q-Q plot: Not enough data points after filtering ({len(log_returns_filtered)}).")
        return


    plt.style.use('seaborn-v0_8-whitegrid')
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)

    try:
        stats.probplot(log_returns_filtered, dist=stats.norm, plot=ax)
        ax.get_lines()[0].set_markerfacecolor('deepskyblue')
        ax.get_lines()[0].set_markeredgecolor('darkblue')
        ax.get_lines()[0].set_markersize(4.0)
        ax.get_lines()[0].set_alpha(0.5)
        ax.get_lines()[1].set_linewidth(3.0)
        ax.get_lines()[1].set_color('red')
        ax.text(0.95, 0.05, 'S-shaped curve shows data has "fat tails"\nand is more peaked than a normal distribution.',
            transform=ax.transAxes, fontsize=12, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', fc='ivory', alpha=0.7))

    except Exception as e:
        print(f"Error during Q-Q plot generation: {e}")

    ax.set_title('Q-Q Plot of Log Returns vs. Normal (Likelihood Version)', fontsize=20)
    ax.set_xlabel('Theoretical Quantiles (Normal)', fontsize=14)
    ax.set_ylabel('Sample Quantiles (Log Returns)', fontsize=14)

    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'likelihood_log_returns_qq.png')
    plt.savefig(file_path)
    plt.close()
    print(f"Saved likelihood Q-Q plot to {file_path}")

def plot_standardized_innovations_dist_likelihood(df, output_dir):
    """ Distribution of standardized filter innovations. (From likelihood_analysis.py) """
    required_cols = ['last_traded_price', 'E_Xt', 'E_Zt']
    if not all(col in df.columns and df[col].notna().any() for col in required_cols):
        print(f"Skipping standardized innovations plot: Missing or all-NaN data in {required_cols}.")
        return

    print("Generating standardized innovations distribution plot...")
    df_valid = df.dropna(subset=required_cols).copy()
    df_valid = df_valid[df_valid['last_traded_price'] > 0] # Ensure positive prices for log

    if df_valid.empty:
        print("No valid data for standardized innovations after filtering.")
        return

    df_valid['innovation'] = np.log(df_valid['last_traded_price']) - df_valid['E_Xt']
    # Ensure E_Zt is not such that exp(E_Zt) is zero or very small, leading to division by zero
    df_valid['exp_E_Zt'] = np.exp(df_valid['E_Zt'])
    df_valid = df_valid[df_valid['exp_E_Zt'] > 1e-9] # Avoid division by zero or extremely small numbers

    if df_valid.empty or 'exp_E_Zt' not in df_valid.columns:
        print("No valid data for standardized innovations after E_Zt filtering.")
        return

    df_valid['std_innovation'] = df_valid['innovation'] / df_valid['exp_E_Zt']
    std_innovations = df_valid['std_innovation'].dropna()

    if len(std_innovations) < 50:
        print(f"Skipping standardized innovations plot: Not enough data points ({len(std_innovations)}).")
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Distribution of Standardized Filter Innovations (Likelihood Version)', fontsize=20, y=0.96)

    sns.histplot(std_innovations, kde=False, stat="density", label='Standardized Innovations', color='mediumseagreen', bins=250, ax=ax1, alpha=0.7)

    try:
        mu_norm, std_norm = 0, 1 # Standard normal
        x_fit = np.linspace(min(std_innovations.min(), -8), max(std_innovations.max(), 8), 500) # Ensure range covers standard normal tails
        p_norm = stats.norm.pdf(x_fit, mu_norm, std_norm)
        ax1.plot(x_fit, p_norm, 'k--', linewidth=2, label='Standard Normal N(0,1)')

        fit_mu, fit_std = stats.norm.fit(std_innovations)
        ax1.axvline(fit_mu, color='red', linestyle=':', label=f'Innovations Mean = {fit_mu:.3f}')

        tail_threshold = 4
        tails_data = std_innovations[np.abs(std_innovations) > tail_threshold]
        if not tails_data.empty:
            sns.histplot(tails_data, kde=False, stat="density", color='tomato', bins=50, ax=ax2, label=f'Empirical Tails (> {tail_threshold} Std Dev)')
            ax2.legend()
        ax2.plot(x_fit, p_norm, 'k--', linewidth=2) # Plot normal fit line on tail plot
        ax2.set_title(f'Zoom on Tails (Events Beyond {tail_threshold} Std Dev)', fontsize=14)

    except Exception as e:
        print(f"Could not fit or plot normal distribution for standardized innovations: {e}")

    ax1.set_yscale('log')
    ax1.set_title('Full Distribution (Log Scale on Y-Axis)', fontsize=14)
    ax1.set_ylabel('Density (Log Scale)')
    ax1.legend()
    ax1.set_xlim(min(std_innovations.min(), -8)-1, max(std_innovations.max(), 8)+1) # Dynamic xlim based on data

    ax2.set_xlabel('Standardized Innovation: (log(Yt) - E[Xt]) / exp(E[Zt])', fontsize=12)
    ax2.set_ylabel('Density')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'likelihood_std_innovations_dist.png')
    plt.savefig(file_path)
    plt.close()
    print(f"Saved standardized innovations distribution to {file_path}")


def plot_volatility_dist_hist_likelihood(df, output_dir):
    """ Plots KDE and rug plot of annualized volatility. (From likelihood_analysis.py) """
    if 'E_Zt' not in df.columns or df['E_Zt'].isna().all():
        print("Skipping likelihood volatility histogram: 'E_Zt' column missing or all NaN.")
        return

    # Uses simple sqrt(365) annualization as per original script
    annualized_vol_pct = (np.exp(df['E_Zt']) * np.sqrt(365) * 100).dropna()
    if len(annualized_vol_pct) < 50:
        print(f"Skipping likelihood volatility histogram: Not enough data points ({len(annualized_vol_pct)}).")
        return

    print("Generating likelihood volatility distribution histogram...")
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(14, 8))
    ax = sns.kdeplot(annualized_vol_pct, color='darkcyan', fill=True, linewidth=2, label='KDE of Volatility')
    sns.rugplot(annualized_vol_pct, color='black', alpha=0.2, height=0.05, label='Volatility Levels')
    plt.title('Distribution of Estimated Annualized Volatility (Likelihood Version)', fontsize=20)
    plt.xlabel('Annualized Volatility (%)', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.text(0.95, 0.95, 'KDE shows the smoothed distribution of the\nmodel\'s volatility estimates. The rug plot at\nthe bottom shows the discrete levels produced.',
             transform=ax.transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', fc='ivory', alpha=0.8))
    plt.legend()
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'likelihood_volatility_hist.png')
    plt.savefig(file_path)
    plt.close()
    print(f"Saved likelihood volatility distribution histogram to {file_path}")


def perform_gmm_sensitivity_analysis_likelihood(df, output_dir_for_plot): # Added output_dir for consistency
    """
    Performs GMM sensitivity analysis. (From likelihood_analysis.py)
    Calls plot_gmm_analysis_results_likelihood.
    """
    required_cols = ['last_traded_price', 'log_returns', 'E_Xt', 'E_Zt', 'calculated_lam_t']
    if not all(col in df.columns and df[col].notna().any() for col in required_cols):
        print(f"Skipping GMM analysis: Missing or all-NaN data in one of {required_cols}.")
        return None # Return None if analysis cannot be performed

    print("Performing GMM sensitivity analysis...")
    # Ensure last_traded_price > 0 for log
    analysis_df = df[df['last_traded_price'] > 0][required_cols].dropna().copy()

    if len(analysis_df) < 100: # Arbitrary threshold
        print("Not enough valid data points for GMM sensitivity analysis after filtering.")
        return None

    models = {
        'Normal': {'type': 'normal', 'jump_factor': 1.0, 'w1': 1.0, 'k': 2}, # k=params (mu, sigma)
        'GMM (Jump x2)': {'type': 'gmm', 'jump_factor': 2.0, 'w1': 0.8, 'k': 5}, # k=params (mu1,sig1, mu2,sig2, w1) - assuming means are same
        'GMM (Jump x3)': {'type': 'gmm', 'jump_factor': 3.0, 'w1': 0.8, 'k': 5}, # If means differ, k=6
        'GMM (Jump x5)': {'type': 'gmm', 'jump_factor': 5.0, 'w1': 0.8, 'k': 5},
        'GMM (Jump x10)': {'type': 'gmm', 'jump_factor': 10.0, 'w1': 0.8, 'k': 5},
    }
    # Note: Original script had k=3 for GMM. If GMM has 2 components, each with mean and std, plus weight for one comp,
    # and means are assumed equal (loc=expected_mean for both), then k = 1 (mean) + 2 (stds) + 1 (weight) = 4.
    # If means can differ, k = 2 (means) + 2 (stds) + 1 (weight) = 5.
    # The original script used k=3 for GMM. This might imply a very simplified GMM or a miscalculation of k.
    # For a GMM with shared mean: mu, sigma1, sigma2, w1. So k=4.
    # For GMM with different means: mu1, sigma1, mu2, sigma2, w1. So k=5.
    # Let's use k=4 for shared mean for now, closer to original k=3 if one param was fixed.
    # Re-evaluating based on original script's k=3: this might imply E_Xt is fixed, and fitting (sigma_normal, sigma_jump, w1).
    # Let's stick to the original script's k values for direct porting, but note this.
    # Original script used: Normal k=2, GMM k=3.
    # This implies for GMM, it's fitting only 1 additional parameter beyond Normal.
    # e.g. Normal (E_Xt, sigma_obs_base). GMM (E_Xt, sigma_obs_base, sigma_jump_factor, w1) -> 2 extra params.
    # Let's assume the original `k` values were specific to their model parameterization.
    # I will use the k values from the original script.

    logY_obs = np.log(analysis_df['last_traded_price'])
    expected_mean = analysis_df['E_Xt'].shift(1).bfill() # Use previous E_Xt as prediction for current Y_obs

    lam_t = analysis_df['calculated_lam_t']
    E_Zt_prev = analysis_df['E_Zt'].shift(1).bfill() # Use previous E_Zt

    sigma_obs_base = lam_t * np.exp(E_Zt_prev)
    sigma_obs_base = np.maximum(sigma_obs_base, 1e-9) # Avoid division by zero

    results = []
    n_samples = len(analysis_df)

    for name, params_model in models.items(): # Renamed params to params_model to avoid conflict
        print(f"Analyzing GMM model: {name}...")

        sigma_normal_comp = sigma_obs_base # Standard deviation for the normal component

        if params_model['type'] == 'gmm':
            sigma_jump_comp = sigma_obs_base * params_model['jump_factor'] # Std dev for jump component
            w1 = params_model['w1']
            w2 = 1.0 - w1

            # Calculate PDF values, ensuring no zeros before log
            pdf_normal_comp = stats.norm.pdf(logY_obs, loc=expected_mean, scale=sigma_normal_comp)
            pdf_jump_comp = stats.norm.pdf(logY_obs, loc=expected_mean, scale=sigma_jump_comp)
            likelihoods = w1 * pdf_normal_comp + w2 * pdf_jump_comp
        else: # Normal model
            likelihoods = stats.norm.pdf(logY_obs, loc=expected_mean, scale=sigma_normal_comp)

        # Add a small epsilon to likelihoods before taking log to prevent log(0)
        likelihoods = np.maximum(likelihoods, 1e-300)
        total_log_likelihood = np.sum(np.log(likelihoods))

        if not np.isfinite(total_log_likelihood):
            print(f"Warning: Non-finite log-likelihood for model {name}. Skipping.")
            continue

        k = params_model['k'] # Number of estimated parameters
        aic = 2 * k - 2 * total_log_likelihood
        bic = k * np.log(n_samples) - 2 * total_log_likelihood

        results.append({
            'Model': name,
            'Log-Likelihood': total_log_likelihood,
            'AIC': aic,
            'BIC': bic,
            'k': k
        })

    if not results:
        print("GMM sensitivity analysis did not yield any results.")
        return None

    results_df = pd.DataFrame(results)
    print("\n--- GMM Sensitivity Analysis Results (Likelihood Version) ---")
    print(results_df)

    plot_gmm_analysis_results_likelihood(results_df, output_dir_for_plot) # Pass output_dir
    return results_df

def plot_gmm_analysis_results_likelihood(results_df, output_dir):
    """Plots the results of the GMM sensitivity analysis. (From likelihood_analysis.py)"""
    if results_df is None or results_df.empty:
        print("No GMM analysis results to plot.")
        return

    print("Generating GMM sensitivity analysis results plot...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
    fig.suptitle('GMM Likelihood Model Comparison (Likelihood Version)', fontsize=20, y=0.97)

    metrics = ['Log-Likelihood', 'AIC', 'BIC']
    # For Log-Likelihood, higher is better. For AIC/BIC, lower is better.
    best_is_max = [True, False, False]

    for i, metric in enumerate(metrics):
        if metric not in results_df.columns:
            print(f"Metric {metric} not found in GMM results. Skipping this subplot.")
            continue

        # Ensure data is numeric and not all NaN for plotting
        metric_data = pd.to_numeric(results_df[metric], errors='coerce')
        if metric_data.isna().all():
            print(f"All values for metric {metric} are NaN. Skipping this subplot.")
            continue

        sns.barplot(x='Model', y=metric, data=results_df, ax=axes[i], palette='viridis', hue='Model', legend=False) # Added hue for consistency
        axes[i].set_title(f'{metric} Comparison', fontsize=14)
        axes[i].set_ylabel(metric, fontsize=12)
        axes[i].tick_params(axis='x', rotation=15) # Changed rotation to 15 for better readability

        # Highlight best value
        valid_metric_data = metric_data.dropna()
        if not valid_metric_data.empty:
            if best_is_max[i]:
                best_val = valid_metric_data.max()
            else:
                best_val = valid_metric_data.min()

            for bar_idx, bar in enumerate(axes[i].patches):
                # Compare with original (non-coerced) data to match index if NaNs were present
                current_bar_value = results_df[metric].iloc[bar_idx % len(results_df['Model'].unique())]
                if pd.notna(current_bar_value) and np.isclose(current_bar_value, best_val):
                    bar.set_color('gold')
                    bar.set_edgecolor('black')

    axes[len(metrics)-1].set_xlabel('Model Configuration', fontsize=12) # Ensure xlabel is on the last actual plot
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'likelihood_gmm_sensitivity_analysis.png')
    plt.savefig(file_path)
    plt.close()
    print(f"Saved GMM sensitivity analysis results to {file_path}")

# --- End of functions from likelihood_analysis.py ---

# --- Functions from optimal_quoting.py ---
from mpl_toolkits.mplot3d import Axes3D # For 3D plotting
from matplotlib import cm # For colormaps

def calculate_utility_landscape_optimal_quoting( # Renamed for clarity
    estimated_true_log_price: float,
    particles_xt: np.ndarray,
    particles_zt: np.ndarray,
    particle_weights: np.ndarray,
    lambda_t: float,
    alpha_risk: float,
    quantity: float,
    spread_range_bps: int,
    n_grid_steps: int):
    """
    Calculates the expected utility over a grid of possible bid/ask spreads.
    (From optimal_quoting.py)
    """
    print("Calculating utility landscape for optimal quoting analysis...")
    estimated_true_price = np.exp(estimated_true_log_price)

    max_spread = (spread_range_bps / 10000.0) * estimated_true_price
    spread_values = np.linspace(0, max_spread, n_grid_steps) # Grid for total spread

    # Deltas are half the spread, symmetric around estimated_true_price
    delta_b_vals = spread_values / 2
    delta_a_vals = spread_values / 2

    utility_grid = np.full((n_grid_steps, n_grid_steps), -np.inf) # Initialize with -inf for invalid pairs

    true_price_particles = np.exp(particles_xt)
    observation_noise_std = lambda_t * np.exp(particles_zt)
    observation_noise_std = np.maximum(observation_noise_std, 1e-9) # Avoid division by zero

    # Define utility function (e.g., CARA utility)
    utility_func = lambda w: (1.0 - np.exp(-alpha_risk * w)) / alpha_risk if abs(alpha_risk) > 1e-9 else w

    for i, db in enumerate(delta_b_vals):
        for j, da in enumerate(delta_a_vals):
            pb = estimated_true_price - db  # Proposed bid price
            pa = estimated_true_price + da  # Proposed ask price

            if pb >= pa: # Invalid: bid is not less than ask
                continue # utility_grid remains -np.inf for this cell

            # Ensure pb, pa are positive before log
            if pb <= 0 or pa <=0:
                continue

            log_pb = np.log(pb)
            log_pa = np.log(pa)

            # Probabilities of hit/lift per particle
            z_scores_b = (log_pb - particles_xt) / observation_noise_std
            z_scores_a = (log_pa - particles_xt) / observation_noise_std

            prob_bid_hit = stats.norm.cdf(z_scores_b)
            prob_ask_lifted = 1.0 - stats.norm.cdf(z_scores_a)
            # Ensure prob_no_trade is non-negative
            prob_no_trade = np.maximum(0.0, stats.norm.cdf(z_scores_a) - stats.norm.cdf(z_scores_b))

            # Normalize probabilities if their sum > 1 due to numerical precision with particles
            # This is a simple normalization, more complex approaches might be needed if issues persist
            total_prob = prob_bid_hit + prob_ask_lifted + prob_no_trade
            # Avoid division by zero if total_prob is zero for some particles
            prob_bid_hit = np.divide(prob_bid_hit, total_prob, out=np.zeros_like(prob_bid_hit), where=total_prob!=0)
            prob_ask_lifted = np.divide(prob_ask_lifted, total_prob, out=np.zeros_like(prob_ask_lifted), where=total_prob!=0)
            prob_no_trade = np.divide(prob_no_trade, total_prob, out=np.zeros_like(prob_no_trade), where=total_prob!=0)

            # PnL scenarios
            pnl_bid_hit = quantity * (true_price_particles - pb)
            pnl_ask_lifted = quantity * (pa - true_price_particles)

            # Utility for each scenario
            utility_bid_hit = utility_func(pnl_bid_hit)
            utility_ask_lifted = utility_func(pnl_ask_lifted)
            utility_no_trade = utility_func(0.0) # Utility of no trade is typically U(0) = 0

            # Expected utility per particle
            expected_utility_per_particle = (
                prob_bid_hit * utility_bid_hit +
                prob_ask_lifted * utility_ask_lifted +
                prob_no_trade * utility_no_trade
            )

            # Total expected utility, weighted over all particles
            total_expected_utility = np.sum(expected_utility_per_particle * particle_weights)
            utility_grid[i, j] = total_expected_utility

    return utility_grid, delta_b_vals, delta_a_vals


def plot_3d_utility_surface_optimal_quoting(utility_grid, delta_b, delta_a, snapshot_data_row, output_dir): # Renamed
    """
    Creates a 3D surface plot of the utility landscape. (From optimal_quoting.py)
    `snapshot_data_row` is expected to be a pandas Series or dict-like for the specific timestamp.
    """
    if utility_grid is None or np.all(~np.isfinite(utility_grid)):
        print("Utility grid is empty or contains no finite values. Skipping 3D plot.")
        return

    print("Generating 3D utility surface plot for optimal quoting...")
    fig = plt.figure(figsize=(18, 12))
    ax = fig.add_subplot(111, projection='3d')

    B, A = np.meshgrid(delta_b, delta_a) # Meshgrid for bid and ask deltas

    # Plot the surface, transposing utility_grid because of how meshgrid and plot_surface work
    surf = ax.plot_surface(B, A, utility_grid.T, cmap=cm.viridis, linewidth=0, antialiased=False, alpha=0.9)

    # Find and highlight the maximum utility point from valid (non-inf) utilities
    valid_utility_grid = np.where(np.isinf(utility_grid), -np.inf, utility_grid) # Replace inf with a very small number for argmax
    if np.any(np.isfinite(valid_utility_grid)):
        max_utility_val = np.nanmax(valid_utility_grid)
        if np.isfinite(max_utility_val):
            idx = np.unravel_index(np.nanargmax(valid_utility_grid), valid_utility_grid.shape)
            max_b_delta_val = delta_b[idx[0]]
            max_a_delta_val = delta_a[idx[1]]
            ax.scatter(max_b_delta_val, max_a_delta_val, max_utility_val,
                       color='red', s=200,
                       label=f'Optimal Quote (Utility={max_utility_val:.4f}\nBid Delta={max_b_delta_val:.4f}, Ask Delta={max_a_delta_val:.4f})',
                       depthshade=False, edgecolor='black', linewidth=1.5, zorder=10) # Ensure it's on top
    else:
        print("No finite utility values found to determine optimal quote point.")

    ax.set_title(f'Expected Utility Landscape at {snapshot_data_row["timestamp"]:%Y-%m-%d %H:%M:%S}', fontsize=20, pad=20)
    ax.set_xlabel('Bid Spread (Delta from Fair Price)', fontsize=12, labelpad=15)
    ax.set_ylabel('Ask Spread (Delta from Fair Price)', fontsize=12, labelpad=15)
    ax.set_zlabel('Expected Utility', fontsize=12, labelpad=10)

    ax.view_init(elev=30., azim=-60)
    fig.colorbar(surf, shrink=0.5, aspect=10, label='Utility Value', pad=0.1) # Adjusted aspect and pad
    plt.legend(loc='upper left')

    os.makedirs(output_dir, exist_ok=True)
    filename = f'optimal_quoting_utility_surface_{snapshot_data_row["timestamp"]:%Y%m%d_%H%M%S}.png'
    file_path = os.path.join(output_dir, filename)
    plt.savefig(file_path)
    plt.close()
    print(f"Saved 3D utility surface plot to {file_path}")

def run_optimal_quoting_analysis_for_snapshot(df, output_dir, snapshot_index=None):
    """
    Selects a snapshot, simulates particle data, calculates utility landscape, and plots it.
    """
    if df is None or df.empty:
        print("DataFrame is empty. Skipping optimal quoting analysis.")
        return

    required_cols = ['timestamp', 'E_Xt', 'Var_Xt', 'E_Zt', 'Var_Zt', 'calculated_lam_t']
    if not all(col in df.columns for col in required_cols):
        print(f"Missing one or more required columns for optimal quoting analysis: {required_cols}")
        return

    df_analysis = df[required_cols].dropna()
    if df_analysis.empty:
        print("No valid data after dropping NaNs for optimal quoting analysis.")
        return

    if snapshot_index is None:
        snapshot_index = len(df_analysis) // 2 # Default to middle snapshot

    if not (0 <= snapshot_index < len(df_analysis)):
        print(f"Snapshot index {snapshot_index} is out of bounds for available data (len: {len(df_analysis)}).")
        snapshot_index = len(df_analysis) // 2 # Fallback
        print(f"Using fallback snapshot index: {snapshot_index}")

    snapshot_data = df_analysis.iloc[snapshot_index]
    # Also need the original timestamp from the main df for correct datetime object
    original_timestamp = df.iloc[df_analysis.index[snapshot_index]]['timestamp']
    snapshot_data_dict = snapshot_data.to_dict()
    snapshot_data_dict['timestamp'] = original_timestamp # ensure it's a datetime object

    print(f"\nAnalyzing optimal quoting for snapshot at timestamp: {snapshot_data_dict['timestamp']}")

    # Simulate Particle Data for the Snapshot
    n_particles = 1000 # As per original script
    # Ensure Var_Xt and Var_Zt are non-negative before sqrt
    var_xt_val = snapshot_data_dict['Var_Xt'] if snapshot_data_dict['Var_Xt'] > 0 else 1e-9
    var_zt_val = snapshot_data_dict['Var_Zt'] if snapshot_data_dict['Var_Zt'] > 0 else 1e-9

    particles_xt = np.random.normal(snapshot_data_dict['E_Xt'], np.sqrt(var_xt_val), n_particles)
    particles_zt = np.random.normal(snapshot_data_dict['E_Zt'], np.sqrt(var_zt_val), n_particles)
    particle_weights = np.ones(n_particles) / n_particles

    # Calculate the Utility Landscape
    utility_grid, delta_b, delta_a = calculate_utility_landscape_optimal_quoting(
        estimated_true_log_price=snapshot_data_dict['E_Xt'],
        particles_xt=particles_xt,
        particles_zt=particles_zt,
        particle_weights=particle_weights,
        lambda_t=snapshot_data_dict['calculated_lam_t'],
        alpha_risk=0.1,      # Example risk aversion from original script
        quantity=1.0,        # Example trade quantity from original script
        spread_range_bps=50, # Search spreads up to 50 BPS from original script
        n_grid_steps=40      # Create a 40x40 grid from original script
    )

    # Generate the 3D Plot
    if np.any(np.isfinite(utility_grid)):
        plot_3d_utility_surface_optimal_quoting(utility_grid, delta_b, delta_a, snapshot_data_dict, output_dir)
    else:
        print("Could not calculate a valid utility landscape. Skipping 3D plot generation.")

# --- End of functions from optimal_quoting.py ---

# --- Functions from return_distribution.py ---

def analyze_and_plot_resampled_return_distribution(df_full, freq_options, output_dir):
    """
    Resamples price data to given frequencies, calculates log returns,
    and plots their distributions. (Adapted from return_distribution.py)

    Args:
        df_full (pd.DataFrame): The input dataframe, must contain 'timestamp' and 'last_traded_price'.
                                'timestamp' will be set as index for resampling.
        freq_options (list of tuples): List of (frequency_str, frequency_label)
                                       e.g., [('30s', '30-Second'), ('1min', '1-Minute')]
        output_dir (str): The directory to save the plots in.
    """
    if 'timestamp' not in df_full.columns or 'last_traded_price' not in df_full.columns:
        print("Skipping resampled return distribution: DataFrame missing 'timestamp' or 'last_traded_price'.")
        return

    # Work on a copy, set timestamp as index for resampling
    df = df_full[['timestamp', 'last_traded_price']].copy()
    df.set_index('timestamp', inplace=True)
    df.dropna(subset=['last_traded_price'], inplace=True) # Ensure no NaNs in price before resampling

    if df.empty:
        print("DataFrame is empty after selecting necessary columns and dropping NaNs. Skipping resampled return analysis.")
        return

    for freq, freq_label in freq_options:
        print(f"\nAnalyzing returns for {freq_label} intervals...")

        if df.empty: # Should not happen if initial df was not empty, but good check
            print(f"Input dataframe became empty before processing {freq_label}. Skipping.")
            continue

        # 1. Resample the price data to get the last price in each interval
        try:
            price_resampled = df['last_traded_price'].resample(freq).last().dropna()
        except Exception as e:
            print(f"Error during resampling for frequency {freq_label}: {e}. Skipping this frequency.")
            continue

        if price_resampled.empty or len(price_resampled) < 2:
            print(f"Not enough data points after resampling to {freq_label} to calculate returns. Skipping.")
            continue

        # 2. Calculate logarithmic returns
        log_returns_resampled = np.log(price_resampled / price_resampled.shift(1)).dropna()

        # (Original script also calculated realized_volatility, but it wasn't used in the plot.
        #  Keeping it out for now unless specified otherwise for this consolidated script.)
        # realized_volatility = df['last_traded_price'].resample(freq).apply(
        # lambda x: np.log(x / x.shift(1)).std()
        # ).dropna()

        print(f"Descriptive Statistics for {freq_label} Log Returns:")
        print(log_returns_resampled.describe())

        if len(log_returns_resampled) < 20: # Threshold for a meaningful plot
            print(f"Not enough log return data points ({len(log_returns_resampled)}) after resampling to {freq_label} to create a plot. Skipping.")
            continue

        # 4. Generate the plot
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.figure(figsize=(12, 7))

        sns.histplot(log_returns_resampled, bins=150, stat='density',
                     label=f'Logarithmic Returns ({freq_label})',
                     color='sandybrown', alpha=0.7)

        try:
            mu, std = stats.norm.fit(log_returns_resampled) # norm is from scipy.stats (already imported)
            xmin, xmax = plt.xlim()
            x_fit = np.linspace(xmin, xmax, 200)
            p_fit = stats.norm.pdf(x_fit, mu, std)
            plt.plot(x_fit, p_fit, 'dodgerblue', linewidth=2, label=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})')
        except Exception as e:
            print(f"Could not fit or plot normal distribution for {freq_label} resampled returns: {e}")

        plt.title(f'Distribution of {freq_label} Logarithmic Returns', fontsize=18, pad=20)
        plt.xlabel('Logarithmic Return', fontsize=14)
        plt.ylabel('Density', fontsize=14)
        plt.legend(fontsize=12)

        os.makedirs(output_dir, exist_ok=True)
        filename = f'resampled_return_distribution_{freq_label.replace(" ", "_").replace("-","_")}.png'
        file_path = os.path.join(output_dir, filename)
        plt.savefig(file_path)
        plt.close()
        print(f"Saved resampled return distribution plot to {file_path}")

# --- End of functions from return_distribution.py ---

# --- Functions from state_space_mle.py ---
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE # Ensure this is imported if TSNE plots are used

# Note: 'norm' from scipy.stats is already imported earlier

def log_likelihood_heston_s_mle(params, data_segment): # Renamed
    """
    Calculates the negative log-likelihood of the Heston model parameters given the data.
    Joint likelihood for price and volatility. (From state_space_mle.py)
    """
    kappa_price, kappa_vol, theta_vol, sigma_vol = params
    local_data = data_segment.copy() # Already a segment

    # Ensure required columns are present from the pre-processing in the wrapper function
    if not all(col in local_data.columns for col in ['log_price', 'E_Xt', 'E_Zt', 'dt', 'xt_prev', 'zt_prev']):
        print("Warning: MLE segment missing required pre-calculated columns.")
        return np.inf

    # Price Likelihood
    # mu_price_target = local_data['log_price'].mean() # Target for mean reversion
    # The original 'state_space_mle.py' used the segment's log_price mean.
    # This implies the mean reversion target is recalculated for each segment.
    # If a global or rolling mean is desired, this logic would need adjustment.
    mu_price_target = local_data['log_price'].mean()

    xt_pred = local_data['xt_prev'] + kappa_price * (mu_price_target - local_data['xt_prev']) * local_data['dt']
    price_variance = np.maximum(np.exp(local_data['zt_prev'])**2 * local_data['dt'], 1e-12) # From zt_prev
    log_likelihood_price = stats.norm.logpdf(local_data['log_price'], loc=xt_pred, scale=np.sqrt(price_variance))

    # Volatility Likelihood (modeling E_Zt directly)
    zt_pred = local_data['zt_prev'] + kappa_vol * (theta_vol - local_data['zt_prev']) * local_data['dt']
    vol_variance = np.maximum(sigma_vol**2 * local_data['dt'], 1e-12)
    log_likelihood_vol = stats.norm.logpdf(local_data['E_Zt'], loc=zt_pred, scale=np.sqrt(vol_variance)) # Predicting current E_Zt

    if np.any(~np.isfinite(log_likelihood_price)) or np.any(~np.isfinite(log_likelihood_vol)):
        return np.inf

    return -(np.sum(log_likelihood_price) + np.sum(log_likelihood_vol))


def find_optimal_params_for_segment_s_mle(segment_df, default_initial_theta_vol): # Renamed
    """
    Runs the MLE optimization for a single data segment. (From state_space_mle.py)
    `segment_df` should have 'dt', 'E_Xt', 'E_Zt', 'log_price'.
    'xt_prev', 'zt_prev' will be added.
    """
    # Pre-calculation of lagged variables for the segment
    segment_with_lags = segment_df.copy()
    segment_with_lags['xt_prev'] = segment_with_lags['E_Xt'].shift(1)
    segment_with_lags['zt_prev'] = segment_with_lags['E_Zt'].shift(1)

    # Filter out rows where dt is zero or non-positive, or where lags are NaN
    segment_processed = segment_with_lags[(segment_with_lags['dt'] > 1e-9)].dropna(subset=['xt_prev', 'zt_prev'])

    if len(segment_processed) < 50: # Threshold for sufficient data
        # print(f"Segment too short ({len(segment_processed)} points) after processing for MLE. Skipping.")
        return None

    # Use mean of E_Zt from the *current valid segment* for initial theta_vol
    initial_theta_vol_segment = segment_processed['E_Zt'].mean()
    if pd.isna(initial_theta_vol_segment): # Fallback if mean is NaN (e.g. all E_Zt were NaN)
        initial_theta_vol_segment = default_initial_theta_vol

    # Parameters: kappa_price, kappa_vol, theta_vol (mean-reversion level for log-vol), sigma_vol (vol of vol)
    initial_params = [0.5, 0.1, initial_theta_vol_segment, 0.2]
    bounds = [(1e-3, 10), (1e-3, 10), (-10, -1), (1e-3, 5)] # Bounds from original script

    try:
        result = minimize(log_likelihood_heston_s_mle,
                          initial_params,
                          args=(segment_processed,),
                          method='L-BFGS-B',
                          bounds=bounds,
                          options={'disp': False, 'maxiter': 200, 'ftol': 1e-7, 'gtol': 1e-6}) # Added ftol, gtol

        if result.success:
            return result.x
        else:
            # Only print abnormal termination, not all failures, to reduce noise
            if result.message and "ABNORMAL_TERMINATION" in str(result.message).upper():
                 print(f"Warning: MLE optimization failed for segment. Status: {result.status}, Msg: {result.message}")
            return None
    except Exception as e:
        print(f"Exception during MLE optimization: {e}")
        return None

def plot_tsne_clusters_s_mle(params_df, output_dir): # Renamed
    """
    Performs K-Means clustering on MLE parameters and visualizes with t-SNE.
    (From state_space_mle.py)
    `params_df` is expected to have columns like 'kappa_price', 'kappa_vol', etc., and 'cluster'.
    """
    if params_df is None or params_df.empty or 'cluster' not in params_df.columns:
        print("Parameter DataFrame is empty or missing 'cluster' column. Skipping t-SNE plot.")
        return
    if len(params_df) < 2: # TSNE needs at least 2 samples
        print("Not enough data points in params_df to generate a t-SNE plot.")
        return

    print("\nVisualizing MLE parameter regimes with t-SNE...")

    numeric_cols = ['kappa_price', 'kappa_vol', 'theta_vol', 'sigma_vol']
    # Ensure all numeric_cols are actually in params_df
    valid_numeric_cols = [col for col in numeric_cols if col in params_df.columns]
    if len(valid_numeric_cols) < 1:
        print("No valid numeric columns for t-SNE. Skipping plot.")
        return

    params_for_tsne = params_df[valid_numeric_cols].copy().dropna()
    if len(params_for_tsne) < 2:
        print("Not enough non-NaN data points for t-SNE after dropping NaNs. Skipping plot.")
        return

    # Perplexity should be less than the number of samples
    perplexity_value = min(25, len(params_for_tsne) - 1)
    if perplexity_value <=0:
        print(f"Perplexity value ({perplexity_value}) is too low for TSNE. Skipping plot.")
        return

    try:
        tsne = TSNE(n_components=2, perplexity=perplexity_value, random_state=42, n_iter=300) # Reduced n_iter for speed
        params_2d = tsne.fit_transform(params_for_tsne)

        # Add t-SNE results back to a copy of the original params_df for plotting with clusters
        # This requires careful index alignment if params_for_tsne was filtered
        plot_df = params_df.loc[params_for_tsne.index].copy()
        plot_df['tsne-2d-one'] = params_2d[:,0]
        plot_df['tsne-2d-two'] = params_2d[:,1]

        plt.figure(figsize=(16, 10))
        n_clusters_plot = plot_df['cluster'].nunique()
        palette = sns.color_palette("hsv", n_colors=n_clusters_plot) if n_clusters_plot > 0 else "hsv"

        sns.scatterplot(
            x="tsne-2d-one", y="tsne-2d-two",
            hue="cluster",
            palette=palette,
            data=plot_df, legend="full", alpha=0.8, s=150
        )
        plt.title('t-SNE Projection of Optimal MLE Parameter Clusters (State Space Model)', fontsize=20, pad=20)
        plt.xlabel('t-SNE Dimension 1', fontsize=14)
        plt.ylabel('t-SNE Dimension 2', fontsize=14)
        plt.legend(title='Parameter Regime')
        plt.grid(True)
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, 's_mle_parameter_clusters_tsne.png')
        plt.savefig(file_path)
        plt.close()
        print(f"Saved t-SNE cluster plot for State Space MLE to {file_path}")
    except Exception as e:
        print(f"Error during t-SNE plotting: {e}")


def plot_timeseries_regimes_mse_s_mle_zoomed(df_full, params_df_with_clusters, output_dir,
                                             time_segment_hours,
                                             zoom_start_date_str=None, zoom_end_date_str=None): # Renamed
    """
    Plots price time series with shaded backgrounds for each MLE parameter cluster/regime,
    and a subplot with rolling MSE. Zoomed view. (From state_space_mle.py)
    """
    if df_full is None or df_full.empty:
        print("Main DataFrame is empty. Skipping MLE timeseries regimes plot.")
        return
    if params_df_with_clusters is None or params_df_with_clusters.empty or 'cluster' not in params_df_with_clusters.columns:
        print("Parameters DataFrame is empty or missing clusters. Skipping MLE timeseries regimes plot.")
        return

    print("\nGenerating State Space MLE timeseries plot with regimes and rolling MSE (zoomed)...")

    # 1. Prepare data: Merge cluster assignments back to the main dataframe
    # Ensure 'timestamp' is the index for both for merge_asof
    df_indexed = df_full.set_index('timestamp') if 'timestamp' in df_full.columns and not isinstance(df_full.index, pd.DatetimeIndex) else df_full.copy()

    # Ensure params_df_with_clusters has 'timestamp' as index if it's a column
    if 'timestamp' in params_df_with_clusters.columns and not isinstance(params_df_with_clusters.index, pd.DatetimeIndex):
        params_df_indexed = params_df_with_clusters.set_index('timestamp')
    else:
        params_df_indexed = params_df_with_clusters.copy()

    # Ensure indices are sorted for merge_asof
    df_indexed.sort_index(inplace=True)
    params_df_indexed.sort_index(inplace=True)

    df_merged = pd.merge_asof(df_indexed, params_df_indexed[['cluster']],
                              left_index=True, right_index=True,
                              direction='backward') # Propagate last known cluster forward
    df_merged.reset_index(inplace=True) # Bring timestamp back to column for plotting

    # 2. Calculate rolling MSE
    if 'E_Xt' in df_merged.columns and 'last_traded_price' in df_merged.columns:
        df_merged['E_Xt_previous_step'] = df_merged['E_Xt'].shift(1)
        df_merged['squared_error'] = (df_merged['last_traded_price'] - np.exp(df_merged['E_Xt_previous_step']))**2

        # Rolling window based on time_segment_hours. Need to convert to a format pandas rolling understands.
        # E.g., if data has ~1 point/sec, 1 hour = 3600 points.
        # A more robust way is to use a time-based window string if the index is Datetime.
        # Since we reset_index, we'll use a window of points assuming data is somewhat regular.
        # For time-based rolling, df_merged would need 'timestamp' as index.
        # Let's try time-based rolling first for robustness.
        df_merged_for_mse = df_merged.set_index('timestamp')
        time_window_str = f'{int(time_segment_hours * 60)}min' # e.g., '60min'
        try:
            df_merged_for_mse['rolling_mse'] = df_merged_for_mse['squared_error'].rolling(window=time_window_str, min_periods=10).mean()
            df_merged = df_merged.merge(df_merged_for_mse[['rolling_mse']], left_on='timestamp', right_index=True, how='left')
        except Exception as e:
            print(f"Could not calculate time-based rolling MSE ({time_window_str}): {e}. Attempting fixed window.")
            # Fallback to a fixed number of points (approx)
            approx_points_in_window = int(time_segment_hours * 3600 / (df_merged['dt'].median() if 'dt' in df_merged and df_merged['dt'].median() > 0 else 1))
            approx_points_in_window = max(10, approx_points_in_window) # Ensure min_periods
            df_merged['rolling_mse'] = df_merged['squared_error'].rolling(window=approx_points_in_window, min_periods=10).mean()

    else:
        print("Cannot calculate MSE: 'E_Xt' or 'last_traded_price' missing.")
        df_merged['rolling_mse'] = np.nan


    # 3. Zooming Logic
    plot_data = df_merged.copy()
    title_suffix = "(Full)"
    if zoom_start_date_str and zoom_end_date_str:
        try:
            plot_data = plot_data[
                (plot_data['timestamp'] >= pd.to_datetime(zoom_start_date_str)) &
                (plot_data['timestamp'] <= pd.to_datetime(zoom_end_date_str))
            ]
            if not plot_data.empty:
                print(f"Plotting State Space MLE zoomed view for date range: {zoom_start_date_str} to {zoom_end_date_str}")
                title_suffix = f"(Zoomed: {zoom_start_date_str} to {zoom_end_date_str})"
            else:
                print(f"No data for State Space MLE in specified zoom range: {zoom_start_date_str} to {zoom_end_date_str}. Plotting full range.")
                plot_data = df_merged.copy() # Revert to full if zoom is empty
                title_suffix = "(Full - Zoom Failed)"
        except Exception as e:
            print(f"Error applying zoom for State Space MLE plot: {e}. Plotting full range.")
            plot_data = df_merged.copy() # Revert
            title_suffix = "(Full - Zoom Error)"

    if plot_data.empty:
        print("No data to plot for State Space MLE timeseries/regimes.")
        return

    # 4. Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle(f'Market Regimes (State Space MLE) and Model Performance {title_suffix}', fontsize=22, y=0.95)

    # Top plot: Price and shaded regimes
    if 'last_traded_price' in plot_data.columns:
        ax1.plot(plot_data['timestamp'], plot_data['last_traded_price'], label='Observed Mid-Price', color='black', linewidth=0.9)

    if 'cluster' in plot_data.columns and plot_data['cluster'].notna().any():
        unique_clusters_all = sorted(df_merged['cluster'].dropna().unique()) # Use all original clusters for consistent palette
        palette = sns.color_palette("Set2", n_colors=len(unique_clusters_all))
        color_map = {cluster_id: color for cluster_id, color in zip(unique_clusters_all, palette)}

        unique_clusters_in_view = sorted(plot_data['cluster'].dropna().unique())
        for cluster_id_val in unique_clusters_in_view:
            # Ensure cluster_id_val is a primitive type for matching if it comes from float column
            cluster_id_val_primitive = int(cluster_id_val) if pd.notna(cluster_id_val) else -1
            is_cluster = plot_data['cluster'] == cluster_id_val
            if cluster_id_val_primitive in color_map: # Check if cluster ID is in map
                ax1.fill_between(plot_data['timestamp'], ax1.get_ylim()[0], ax1.get_ylim()[1],
                                 where=is_cluster, color=color_map[cluster_id_val_primitive],
                                 alpha=0.3, label=f'Regime {cluster_id_val_primitive}')
            else: # Fallback color if somehow not in map (should not happen with unique_clusters_all)
                 ax1.fill_between(plot_data['timestamp'], ax1.get_ylim()[0], ax1.get_ylim()[1],
                                 where=is_cluster, alpha=0.3, label=f'Regime {cluster_id_val_primitive} (unknown color)')


    ax1.set_ylabel('Asset Price', fontsize=14)
    ax1.set_title('Price Time Series by Detected Market Regime (State Space MLE)', fontsize=16)
    handles, labels = ax1.get_legend_handles_labels()
    if handles: # Only show legend if there's something to show
        by_label = dict(zip(labels, handles))
        ax1.legend(by_label.values(), by_label.keys(), loc='upper left')
    ax1.grid(True, which='major', linestyle='--', linewidth=0.5)

    # Bottom plot: Rolling MSE
    if 'rolling_mse' in plot_data.columns and plot_data['rolling_mse'].notna().any():
        ax2.plot(plot_data['timestamp'], plot_data['rolling_mse'], label='Rolling MSE', color='crimson')
        ax2.set_yscale('log') # MSE often varies over orders of magnitude
    ax2.set_xlabel('Timestamp', fontsize=14)
    ax2.set_ylabel('Rolling MSE (log scale)', fontsize=14)
    ax2.set_title("Model's One-Step-Ahead Prediction Error (State Space MLE)", fontsize=16)
    if 'rolling_mse' in plot_data.columns and plot_data['rolling_mse'].notna().any() : ax2.legend()
    ax2.grid(True, which='major', linestyle='--', linewidth=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(output_dir, exist_ok=True)
    filename_suffix = "_zoomed" if zoom_start_date_str and zoom_end_date_str and not plot_data.equals(df_merged) else ""
    file_path = os.path.join(output_dir, f's_mle_timeseries_regimes_mse{filename_suffix}.png')
    plt.savefig(file_path)
    plt.close()
    print(f"Saved State Space MLE timeseries/regimes plot to {file_path}")


def run_state_space_mle_analysis(df_full, output_dir, time_segment_hours=1,
                                 n_clusters_mle=5,
                                 zoom_start_s_mle=None, zoom_end_s_mle=None):
    """
    Main orchestrator for State Space Model MLE analysis.
    Segments data, runs MLE, clusters parameters, and generates plots.
    """
    if df_full is None or df_full.empty:
        print("DataFrame is empty. Skipping State Space MLE analysis.")
        return

    print("\n" + "="*60)
    print(f"Starting State Space MLE Analysis (segment: {time_segment_hours}h, clusters: {n_clusters_mle})")
    print("="*60)

    # Ensure necessary columns are present (log_price is calculated in load_and_prepare_data)
    required_cols_mle = ['timestamp', 'log_price', 'E_Xt', 'E_Zt', 'dt']
    if not all(col in df_full.columns for col in required_cols_mle):
        print(f"Missing one or more required columns for State Space MLE: {required_cols_mle}")
        missing_cols = [col for col in required_cols_mle if col not in df_full.columns]
        print(f"Specifically missing: {missing_cols}")
        if 'dt' not in df_full.columns and 'timestamp' in df_full.columns:
            print("Attempting to calculate 'dt' on the fly for MLE...")
            df_full['dt'] = df_full['timestamp'].diff().dt.total_seconds().fillna(0)
            if pd.isna(df_full.loc[0,'dt']) and len(df_full) > 1 : df_full.loc[0,'dt'] = df_full['dt'].median()
        if 'log_price' not in df_full.columns and 'last_traded_price' in df_full.columns:
            print("Attempting to calculate 'log_price' on the fly for MLE...")
            df_full['log_price'] = np.log(df_full[df_full['last_traded_price'] > 0]['last_traded_price'])
        # Re-check
        if not all(col in df_full.columns and df_full[col].notna().any() for col in required_cols_mle):
            print("Still missing required data after on-the-fly calculation. Aborting MLE.")
            return


    # 1. Segment Data and Run MLE
    print("\nSegmenting data and running MLE on each window for State Space Model...")
    # Work with a copy for MLE processing, set timestamp as index for groupby
    df_mle_proc = df_full.copy()
    if not isinstance(df_mle_proc.index, pd.DatetimeIndex) and 'timestamp' in df_mle_proc.columns:
        df_mle_proc.set_index('timestamp', inplace=True)

    time_rule = f'{int(time_segment_hours * 60)}T' # 'T' or 'min' for minutes

    optimal_params_list = []
    segment_timestamps = [] # To store the start timestamp of each segment

    # Calculate a global default for initial_theta_vol for segments that might have all NaNs for E_Zt
    default_initial_theta_vol_global = df_mle_proc['E_Zt'].mean()
    if pd.isna(default_initial_theta_vol_global): default_initial_theta_vol_global = -4.0 # A reasonable log-volatility guess

    for segment_start_time, segment_data in df_mle_proc.groupby(pd.Grouper(freq=time_rule)):
        if segment_data.empty:
            continue
        # print(f"Processing MLE for segment starting: {segment_start_time}, length: {len(segment_data)}")
        optimal_params = find_optimal_params_for_segment_s_mle(segment_data, default_initial_theta_vol_global)
        if optimal_params is not None:
            optimal_params_list.append(optimal_params)
            segment_timestamps.append(segment_start_time)

    if not optimal_params_list:
        print("State Space MLE failed for all segments. Cannot proceed with clustering or plotting for this model.")
        return

    params_df = pd.DataFrame(optimal_params_list, columns=['kappa_price', 'kappa_vol', 'theta_vol', 'sigma_vol'])
    params_df['timestamp'] = segment_timestamps # This timestamp is the start of the segment window
    print(f"\nSuccessfully found optimal State Space MLE parameters for {len(params_df)} segments.")
    # print("Sample of found parameters (State Space MLE):\n", params_df.head())

    # 2. K-Means Clustering
    print("\nClustering State Space MLE parameters with K-Means...")
    n_valid_segments = len(params_df)
    # Adjust n_clusters if less segments than desired, but must be at least 1
    actual_n_clusters = min(n_clusters_mle, n_valid_segments) if n_valid_segments > 0 else 0

    if actual_n_clusters < 1 : # Or maybe < 2 if min clusters for KMeans is 2 by default
        print("Not enough segments with valid MLE params to form clusters. Skipping clustering and t-SNE for State Space MLE.")
        # Still, we might want to plot the timeseries without regime coloring if params_df exists.
        # For now, let's return as the subsequent plots depend on 'cluster' column.
        return
    if actual_n_clusters == 1 and n_valid_segments > 0: # If only 1 cluster possible
        print("Only one cluster possible with current segments. Assigning all to cluster 0.")
        params_df['cluster'] = 0
    elif n_valid_segments > 0 : # More than 1 cluster possible
        numeric_cols_for_clustering = ['kappa_price', 'kappa_vol', 'theta_vol', 'sigma_vol']
        cluster_data = params_df[numeric_cols_for_clustering].dropna()
        if len(cluster_data) < actual_n_clusters :
             actual_n_clusters = max(1, len(cluster_data)) # Adjust if dropna reduced samples
             print(f"Adjusted n_clusters to {actual_n_clusters} due to NaNs in parameter data.")

        if len(cluster_data) >= actual_n_clusters and actual_n_clusters > 0:
            kmeans = KMeans(n_clusters=actual_n_clusters, random_state=42, n_init='auto')
            # Assign clusters back, aligning by index if cluster_data was filtered by dropna
            params_df.loc[cluster_data.index, 'cluster'] = kmeans.fit_predict(cluster_data)
            # Fill NaN clusters if any resulted from partial clustering (should not happen if actual_n_clusters adjusted)
            if 'cluster' in params_df.columns: params_df['cluster'].fillna(-1, inplace=True) # Mark unclustered
            print(f"\nCluster centers (mean parameters for each regime) (State Space MLE):\n {params_df.groupby('cluster').mean()}")
        else:
            print("Not enough data for K-Means after NaN removal. Assigning all to cluster 0 or skipping.")
            if not cluster_data.empty: params_df['cluster'] = 0 # If some data, put in one cluster
            else: # No data at all for clustering
                 print("No data available for clustering. Skipping t-SNE and regime plot for State Space MLE.")
                 return


    # 3. t-SNE & Final Timeseries Visualization
    if 'cluster' in params_df.columns: # Check if clustering was successful
        plot_tsne_clusters_s_mle(params_df.copy(), output_dir) # Pass a copy
        # For plot_timeseries_regimes_mse_s_mle_zoomed, df_full should be the original, non-indexed df
        plot_timeseries_regimes_mse_s_mle_zoomed(df_full.copy(), params_df.copy(), output_dir,
                                                 time_segment_hours, # Pass this for rolling MSE window
                                                 zoom_start_s_mle, zoom_end_s_mle)

        # Calculate and Report Rolling Error Metrics per Cluster
        print("\nCalculating rolling error metrics per cluster (State Space MLE)...")
        df_merged_errors = pd.merge_asof(df_full.set_index('timestamp'),
                                         params_df.set_index('timestamp')[['cluster']],
                                         left_index=True, right_index=True, direction='backward')
        df_merged_errors.dropna(subset=['cluster'], inplace=True)
        if 'E_Xt' in df_merged_errors.columns and 'last_traded_price' in df_merged_errors.columns:
            df_merged_errors['squared_error'] = (df_merged_errors['last_traded_price'] - np.exp(df_merged_errors['E_Xt'].shift(1)))**2
            df_merged_errors.dropna(subset=['squared_error'], inplace=True)

            time_window_str_err = f'{int(time_segment_hours * 60)}min'
            df_merged_errors['rolling_mse'] = df_merged_errors['squared_error'].rolling(window=time_window_str_err, min_periods=10).mean()
            df_merged_errors['rolling_rmse'] = np.sqrt(df_merged_errors['rolling_mse'])
            df_merged_errors.dropna(subset=['rolling_mse', 'rolling_rmse'], inplace=True)

            if not df_merged_errors.empty and 'cluster' in df_merged_errors.columns:
                cluster_error_stats = df_merged_errors.groupby('cluster')[['rolling_mse', 'rolling_rmse']].agg(['mean', 'median', 'std', 'count'])
                print("\nRolling MSE and RMSE Statistics per Cluster (State Space MLE):\n", cluster_error_stats)
            else:
                print("\nCould not calculate error statistics per cluster for State Space MLE; no data remained or clusters missing.")
        else:
            print("Cannot calculate error metrics: 'E_Xt' or 'last_traded_price' missing in merged data for error calculation.")

    print("\n" + "="*60)
    print("State Space MLE Analysis Complete.")
    print("="*60)

# --- End of functions from state_space_mle.py ---


if __name__ == "__main__":
    # Example usage (will be replaced by argparse later)
    print("Testing data loading function...")

    # Test loading latest
    # df_latest = load_and_prepare_data(DEFAULT_LOG_DIR, load_latest=True)
    # if df_latest is not None:
    #     print(f"\nLoaded latest successfully. Shape: {df_latest.shape}")
    #     print(df_latest.head())

    # Test loading all
    df_all = load_and_prepare_data(DEFAULT_LOG_DIR, load_latest=False)
    if df_all is not None:
        print(f"\nLoaded all successfully. Shape: {df_all.shape}")
        # print(df_all.head())
        # print("\nInfo for all data:")
        # df_all.info()
        # print("\nLog returns sample:")
        # print(df_all[['timestamp', 'last_traded_price', 'log_returns']].head(10))
        # print("\ndt sample:")
        # print(df_all[['timestamp', 'dt']].head(10))


    # Placeholder for main script logic
    print("\nConsolidated Analysis Script - Main execution will be here.")
