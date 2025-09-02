import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import numpy as np
from scipy import stats # Needed for probplot and norm

# --- Configuration ---
# The script will now scan this directory for all .csv files.
LOG_DIR = '/root/binance-market-making/Market-Making-Algo/data_logs'

# Define the output directory relative to this script's location
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'charts_report_consolidated')

# --- Main Script ---

def load_and_prepare_data(log_directory):
    """
    Loads all CSV files from a directory, consolidates them, sorts by time,
    and prepares the data for analysis.
    """
    if not os.path.isdir(log_directory):
        print(f"Error: Directory not found at {log_directory}")
        return None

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
        print("No dataframes were successfully loaded. Exiting.")
        return None

    # Consolidate all dataframes into one
    df = pd.concat(df_list, ignore_index=True)
    print(f"Consolidated data into a single DataFrame with {len(df)} rows.")

    # --- Data Cleaning and Preparation on the Consolidated DataFrame ---
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # IMPORTANT: Sort by timestamp after consolidating all files
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Define all columns that are expected to be numeric
    cols_to_numeric = [
        'last_traded_price', 'E_Xt', 'Var_Xt', 'E_Zt', 'Var_Zt',
        'last_traded_volume', 'calculated_lam_t', 'ESS',
        'current_inventory_position', 'delta_skew', 'bid_price_l1',
        'ask_price_l1', 'bid_price_l2', 'ask_price_l2',
        'optimal_bid_price', 'optimal_ask_price',
        'calculated_max_expected_utility', 'avg_likelihood_normal',
        'avg_likelihood_jump', 'avg_total_predictive_likelihoods'
    ]
    xt_quantile_cols = [col for col in df.columns if 'Xt_p' in col]
    zt_quantile_cols = [col for col in df.columns if 'Zt_p' in col]
    cols_to_numeric.extend(xt_quantile_cols)
    cols_to_numeric.extend(zt_quantile_cols)

    for col in cols_to_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Calculate log returns for empirical analysis (after sorting)
    if 'last_traded_price' in df.columns and df['last_traded_price'].nunique() > 1:
        df['log_returns'] = np.log(df['last_traded_price']).diff()

    return df

# --- MSE Calculation ---
def calculate_one_step_ahead_mse(df):
    """
    Calculates the one-step-ahead Mean Squared Error (MSE) of the particle 
    filter's price estimate.
    """
    print("\n" + "="*50)
    print("Calculating One-Step-Ahead Particle Filter MSE...")
    print("="*50)

    # Create a copy to avoid SettingWithCopyWarning
    df_mse = df.copy()

    # Create a lagged prediction column for one-step-ahead comparison
    df_mse['E_Xt_previous_step'] = df_mse['E_Xt'].shift(1)

    # Filter for active steps and drop NaNs
    price_changes = df_mse['last_traded_price'].diff()
    df_active = df_mse[(price_changes != 0)].copy()
    df_active.dropna(subset=['last_traded_price', 'E_Xt_previous_step'], inplace=True)

    if df_active.empty:
        print("Not enough data for MSE calculation.")
        return

    # Calculate MSE
    actual_price = df_active['last_traded_price']
    predicted_price = np.exp(df_active['E_Xt_previous_step'])
    squared_errors = (actual_price - predicted_price)**2
    
    mean_squared_error = squared_errors.mean()
    root_mean_squared_error = np.sqrt(mean_squared_error)

    print(f"Total data points: {len(df)}")
    print(f"Filtered to {len(df_active)} steps for one-step-ahead comparison.")
    print("\n--- Results (One-Step-Ahead) ---")
    print(f"Mean Squared Error (MSE): {mean_squared_error:.6f}")
    print(f"Root Mean Squared Error (RMSE): {root_mean_squared_error:.6f}")


# --- NEW PLOTTING FUNCTIONS ---

def plot_estimated_price_with_credible_interval(df, output_dir):
    """
    Plots the observed mid-price vs the filter's estimated true price, 
    with a shaded credible interval.
    """
    print("Generating plot: Estimated Price with Credible Interval...")
    required_cols = ['timestamp', 'last_traded_price', 'E_Xt']
    if not all(col in df.columns for col in required_cols):
        print(f"Skipping plot: Missing one of {required_cols}.")
        return

    # Find available quantile columns for the credible interval
    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col])
    if len(xt_quantile_cols) < 2:
        print("Skipping credible interval: Not enough quantile columns ('Xt_p...').")
        lower_bound_col, upper_bound_col = None, None
        interval_percent = 0
    else:
        # Use the widest available interval (e.g., p10 and p90)
        lower_bound_col = xt_quantile_cols[0]
        upper_bound_col = xt_quantile_cols[-1]
        lower_percent = lower_bound_col.split('p')[-1]
        upper_percent = upper_bound_col.split('p')[-1]
        interval_percent = int(upper_percent) - int(lower_percent)
        print(f"Using {interval_percent}% credible interval ({lower_bound_col}, {upper_bound_col})")

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(18, 9))
    
    # Plot Observed Price (or "True Price" from the example)
    plt.plot(df['timestamp'], df['last_traded_price'], label='Observed Mid-Price', color='dodgerblue', linewidth=1.5)
    
    # Plot Filter's Estimated Price
    plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (E[exp(Xt)|Gt])', color='darkorange', linestyle='--', linewidth=1.7)

    # Plot Credible Interval
    if lower_bound_col and upper_bound_col:
        plt.fill_between(df['timestamp'], 
                         np.exp(df[lower_bound_col]), 
                         np.exp(df[upper_bound_col]), 
                         color='grey', alpha=0.3, label=f'{interval_percent}% Credible Interval')

    plt.title('Observed Mid-Price vs. Estimated True Price', fontsize=20, pad=20)
    plt.xlabel('Timestamp', fontsize=14)
    plt.ylabel('Asset Price', fontsize=14)
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'A_estimated_price_credible_interval.png'))
    plt.close()
    print("Saved: A_estimated_price_credible_interval.png")


def plot_quoting_strategy(df, output_dir):
    """
    Plots the optimal bid and ask prices against the credible interval
    of the estimated true price.
    """
    print("Generating plot: Optimal Quoting Strategy...")
    required_cols = ['timestamp', 'optimal_bid_price', 'optimal_ask_price']
    if not all(col in df.columns for col in required_cols):
        print(f"Skipping plot: Missing one of {required_cols}.")
        return

    # Find available quantile columns for the credible interval
    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col])
    if len(xt_quantile_cols) < 2:
        print("Skipping credible interval: Not enough quantile columns ('Xt_p...').")
        lower_bound_col, upper_bound_col = None, None
        interval_percent = 0
    else:
        lower_bound_col = xt_quantile_cols[0]
        upper_bound_col = xt_quantile_cols[-1]
        # CORRECTED LOGIC: Use the same logic as the function above
        lower_percent_str = lower_bound_col.split('p')[-1]
        upper_percent_str = upper_bound_col.split('p')[-1]
        interval_percent = int(upper_percent_str) - int(lower_percent_str)


    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(18, 9))

    # Plot Credible Interval first to have it in the background
    if lower_bound_col and upper_bound_col:
        plt.fill_between(df['timestamp'], 
                         np.exp(df[lower_bound_col]), 
                         np.exp(df[upper_bound_col]), 
                         color='grey', alpha=0.3, label=f'{interval_percent}% Credible Interval')

    # Plot Optimal Bid and Ask Prices
    plt.plot(df['timestamp'], df['optimal_bid_price'], label='Optimal Bid Price', color='green', linewidth=1.5)
    plt.plot(df['timestamp'], df['optimal_ask_price'], label='Optimal Ask Price', color='red', linewidth=1.5)

    plt.title('Optimal Quoting Strategy', fontsize=20, pad=20)
    plt.xlabel('Timestamp', fontsize=14)
    plt.ylabel('Asset Price', fontsize=14)
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'B_quoting_strategy.png'))
    plt.close()
    print("Saved: B_quoting_strategy.png")


# --- Existing Plotting Functions (can be kept or removed as needed) ---

def plot_log_return_distribution(df, output_dir):
    if 'log_returns' not in df.columns: return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 50: return

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.histplot(log_returns, kde=True, stat="density", label='Empirical Distribution', color='dodgerblue', bins=250, ax=ax)
    mu, std = stats.norm.fit(log_returns)
    x = np.linspace(log_returns.min(), log_returns.max(), 500)
    p = stats.norm.pdf(x, mu, std)
    ax.plot(x, p, 'r--', linewidth=2, label=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})')
    ax.set_yscale('log')
    ax.set_title('Distribution of Market Log Returns vs. Normal Distribution (Log Scale)', fontsize=16)
    ax.set_xlabel('Log Return', fontsize=12)
    ax.set_ylabel('Density (Log Scale)', fontsize=12)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'C_empirical_returns_distribution.png'))
    plt.close()
    print("Saved: C_empirical_returns_distribution.png")

def plot_volatility_timeseries(df, output_dir):
    if 'E_Zt' not in df.columns or not df['E_Zt'].notna().any(): return
    
    plt.figure(figsize=(18, 8))
    plt.style.use('seaborn-v0_8-whitegrid')
    # Annualize volatility based on the assumption of seconds between data points
    # This might need adjustment based on the true frequency of your data
    dt_seconds = df['timestamp'].diff().dt.total_seconds().median()
    if pd.isna(dt_seconds) or dt_seconds == 0:
        dt_seconds = 1 # Assume 1 second if it can't be calculated
    
    annualization_factor = np.sqrt((365 * 24 * 60 * 60) / dt_seconds)

    annualized_vol_pct = np.exp(df['E_Zt']) * annualization_factor * 100
    plt.plot(df['timestamp'], annualized_vol_pct, label='Est. Annualized Volatility (%)', color='blue', linewidth=1.5)
    
    zt_quantile_cols = sorted([col for col in df.columns if 'Zt_p' in col and df[col].notna().any()])
    colors = plt.cm.viridis(np.linspace(0, 1, len(zt_quantile_cols)))
    for i, col in enumerate(zt_quantile_cols):
        annualized_vol_q_pct = np.exp(df[col]) * annualization_factor * 100
        plt.plot(df['timestamp'], annualized_vol_q_pct, label=f'p{col.split("p")[-1]}', linestyle='--', alpha=0.5, color=colors[i], linewidth=1)
        
    plt.title('Time Series: Estimated Annualized Volatility', fontsize=16)
    plt.xlabel('Timestamp', fontsize=12)
    plt.ylabel('Annualized Volatility (%)', fontsize=12)
    plt.legend(loc='upper left', fontsize='small')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'D_timeseries_volatility_state.png'))
    plt.close()
    print("Saved: D_timeseries_volatility_state.png")

# --- Main Execution ---

def main():
    """Main function to load data and generate all plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_and_prepare_data(LOG_DIR)
    # df = df.head(100)
    
    if df is not None and not df.empty:
        # Perform MSE Calculation
        calculate_one_step_ahead_mse(df.copy())

        # Generate Plots
        print("\n" + "="*50)
        print("Generating Strategy and Model Performance Plots...")
        print("="*50)
        # Call the new plotting functions first
        plot_estimated_price_with_credible_interval(df.copy(), OUTPUT_DIR)
        plot_quoting_strategy(df.copy(), OUTPUT_DIR)
        
        # Call existing plotting functions
        plot_log_return_distribution(df.copy(), OUTPUT_DIR)
        plot_volatility_timeseries(df.copy(), OUTPUT_DIR)
        
        print("\n" + "="*50)
        print(f"All plots saved to directory: {os.path.abspath(OUTPUT_DIR)}")
    else:
        print("Execution finished: No data loaded or DataFrame was empty.")

if __name__ == '__main__':
    main()
