import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from datetime import datetime
import numpy as np # Ensure numpy is imported at the top

# Define the directory where CSV logs are stored
LOG_DIR = r"/root/binance-market-making/Market-Making-Algo/data_logs"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'charts_extended') # New output dir

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_latest_csv(log_dir):
    """Loads the most recent CSV file from the log directory."""
    list_of_files = glob.glob(os.path.join(log_dir, '*.csv'))
    if not list_of_files:
        print(f"No CSV files found in {log_dir}")
        return None
    latest_file = max(list_of_files, key=os.path.getctime)
    print(f"Loading latest CSV: {latest_file}")
    try:
        df = pd.read_csv(latest_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        # Convert relevant columns to numeric, coercing errors for robustness
        cols_to_numeric = ['last_traded_price', 'E_Xt', 'E_Zt', 'last_traded_volume',
                           'calculated_lam_t', 'ESS', 'current_inventory_position', 'delta_skew',
                           'bid_price_l1', 'ask_price_l1', 'bid_price_l2', 'ask_price_l2',
                           'optimal_bid_price', 'optimal_ask_price', 'calculated_max_expected_utility',
                           'avg_likelihood_normal', 'avg_likelihood_jump', 'avg_total_predictive_likelihoods']
        xt_quantile_cols = [col for col in df.columns if 'Xt_p' in col]
        zt_quantile_cols = [col for col in df.columns if 'Zt_p' in col]
        cols_to_numeric.extend(xt_quantile_cols)
        cols_to_numeric.extend(zt_quantile_cols)

        for col in cols_to_numeric:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df
    except Exception as e:
        print(f"Error loading CSV {latest_file}: {e}")
        return None

# --- Your existing plotting functions (plot_price_distributions, etc.) go here ---
# (I'll omit them for brevity but assume they are present and correct)
# Make sure they use the df directly and don't rely on np being passed if not needed.

def plot_price_distributions(df, output_dir):
    """Plots observed prices and estimated true prices (Xt)."""
    plt.figure(figsize=(18, 8)) # Slightly larger
    plt.plot(df['timestamp'], df['last_traded_price'], label='Observed Mid-Price (Yt)', alpha=0.6, color='skyblue', linewidth=1)
    if 'E_Xt' in df.columns and df['E_Xt'].notna().any():
        plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (e^E_Xt)', color='red', linewidth=1.5)

    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col and df[col].notna().any()]) # Sorted for legend order
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(xt_quantile_cols))) # Color gradient for quantiles

    for i, col in enumerate(xt_quantile_cols):
        plt.plot(df['timestamp'], np.exp(df[col]), label=f'{col} (e^{col.replace("Xt_","")})', linestyle='--', alpha=0.4, color=colors[i], linewidth=1)

    plt.title('Observed and Estimated True Prices with Uncertainty Quantiles')
    plt.xlabel('Timestamp')
    plt.ylabel('Price')
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'price_distribution_quantiles.png'))
    plt.close()
    print("Saved price distribution with quantiles plot.")


def plot_volatility_distribution(df, output_dir):
    """Plots estimated volatility (Zt)."""
    plt.figure(figsize=(18, 8))
    if 'E_Zt' in df.columns and df['E_Zt'].notna().any():
        daily_vol = np.exp(df['E_Zt'])
        annualized_vol_pct = daily_vol * np.sqrt(365) * 100 # Assuming 365 trading days for simplicity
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
    plt.savefig(os.path.join(output_dir, 'volatility_distribution_quantiles.png'))
    plt.close()
    print("Saved volatility distribution with quantiles plot.")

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
        plt.savefig(os.path.join(output_dir, 'trading_volume.png'))
        plt.close()
        print("Saved trading volume plot.")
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
        plt.grid(True, which="both", linestyle=':', alpha=0.7) # Grid for major and minor ticks on log scale
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'lambda_t.png'))
        plt.close()
        print("Saved lambda_t plot.")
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

    if 'resampled_this_step' in df.columns and df['resampled_this_step'].notna().any():
        ax2 = ax1.twinx()
        color = 'crimson'
        ax2.set_ylabel('Resampled (Event)', color=color)
        resample_times = df[df['resampled_this_step'] == True]['timestamp']
        if not resample_times.empty:
            for rt_idx, rt in enumerate(resample_times):
                ax2.axvline(rt, color=color, linestyle='--', alpha=0.6, linewidth=1, label='Resample Event' if rt_idx == 0 else "")
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['False', 'True'])

    fig.suptitle('Effective Sample Size (ESS) and Resampling Events', fontsize=16) # Main title
    fig.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make space for suptitle

    lines, labels = [], []
    if 'ax1' in locals() and ax1 is not None:
        l, la = ax1.get_legend_handles_labels()
        lines.extend(l)
        labels.extend(la)
    if 'ax2' in locals() and ax2 is not None and resample_times.notna().any() and not resample_times.empty: # Check if resample_times has data
        l2, la2 = ax2.get_legend_handles_labels()
        unique_la2 = [lbl for lbl in la2 if lbl not in labels]
        unique_l2 = [hnd for i, hnd in enumerate(l2) if la2[i] in unique_la2]
        lines.extend(unique_l2)
        labels.extend(unique_la2)

    if lines:
        fig.legend(lines, labels, loc='upper right', bbox_to_anchor=(0.95, 0.93)) # Adjust legend position

    plt.savefig(os.path.join(output_dir, 'ess_resampling.png'))
    plt.close()
    print("Saved ESS and resampling plot.")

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
        ax1.axhline(0, color='gray', linestyle='--', linewidth=0.8) # Line at zero inventory


    if 'delta_skew' in df.columns and df['delta_skew'].notna().any():
        ax2 = ax1.twinx()
        color = 'darkorange'
        ax2.set_ylabel('Delta Skew', color=color)
        ax2.plot(df['timestamp'], df['delta_skew'], color=color, label='Delta Skew', linestyle=':', linewidth=1.5)
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.axhline(0, color='gray', linestyle='--', linewidth=0.8) # Line at zero skew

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
    plt.savefig(os.path.join(output_dir, 'inventory_skew.png'))
    plt.close()
    print("Saved inventory and skew plot.")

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
    
    if 'E_Xt' in df.columns and df['E_Xt'].notna().any(): # Overlay estimated true price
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
    plt.savefig(os.path.join(output_dir, 'order_book_mid_true_price.png'))
    plt.close()
    print("Saved order book depth, mid-price, and true price plot.")


# --- New Plotting Functions ---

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
    plt.savefig(os.path.join(output_dir, 'true_price_vs_optimal_quotes.png'))
    plt.close()
    print("Saved true price vs optimal quotes plot.")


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
    # plt.yscale('log') # Optional: if spreads vary a lot
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spread_analysis.png'))
    plt.close()
    print("Saved spread analysis plot.")

def plot_innovations(df, output_dir):
    """Plots the innovation: log(observed_mid) - E_Xt."""
    plt.figure(figsize=(18, 8))
    if 'last_traded_price' in df.columns and df['last_traded_price'].notna().any() and \
       'E_Xt' in df.columns and df['E_Xt'].notna().any():
        df_valid = df.dropna(subset=['last_traded_price', 'E_Xt'])
        # Ensure last_traded_price is positive before taking log
        df_valid = df_valid[df_valid['last_traded_price'] > 0]
        if not df_valid.empty:
            df_valid['innovation'] = np.log(df_valid['last_traded_price']) - df_valid['E_Xt']
            plt.plot(df_valid['timestamp'], df_valid['innovation'], label='Innovation (log(Yt) - E_Xt)', color='teal', linewidth=1)
            plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
            
            # Add rolling mean and std of innovation
            rolling_window = min(len(df_valid) // 10, 50) # Dynamic window, capped
            if rolling_window > 1:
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
            plt.savefig(os.path.join(output_dir, 'innovations.png'))
            print("Saved innovations plot.")
        else:
            print("No valid data for innovations plot (e.g., non-positive prices).")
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
    plt.yscale('log') # Likelihoods can span many orders of magnitude
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gmm_likelihood_components.png'))
    plt.close()
    print("Saved GMM likelihood components plot.")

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
        # Determine if y-axis should be symmetric log if values cross zero significantly
        min_util = df['calculated_max_expected_utility'].min()
        max_util = df['calculated_max_expected_utility'].max()
        if min_util < 0 and max_util > 0 and (abs(min_util) > 1e-5 or abs(max_util) > 1e-5): # Check for non-trivial range around zero
            plt.yscale('symlog', linthresh=1e-5) # Adjust linthresh as needed
            plt.ylabel('Expected Utility (Symlog Scale)')


        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'max_expected_utility.png'))
        plt.close()
        print("Saved max expected utility plot.")
    else:
        print("Skipping max expected utility plot: Column not found.")

def main():
    df = load_latest_csv(LOG_DIR)

    if df is not None and not df.empty:
        print(f"DataFrame columns: {df.columns.tolist()}") # Print columns for debugging

        # --- Call existing plots ---
        plot_price_distributions(df, OUTPUT_DIR)
        plot_volatility_distribution(df, OUTPUT_DIR)
        plot_trading_volume(df, OUTPUT_DIR)
        plot_lambda_t(df, OUTPUT_DIR)
        plot_ess_and_resampling(df, OUTPUT_DIR)
        plot_inventory_and_skew(df, OUTPUT_DIR)
        plot_order_book_depth_example(df, OUTPUT_DIR) # This one now includes E_Xt

        # --- Call new plots ---
        plot_estimated_true_price_vs_optimal_quotes(df, OUTPUT_DIR)
        plot_spread_analysis(df, OUTPUT_DIR)
        plot_innovations(df, OUTPUT_DIR)
        plot_gmm_likelihood_components(df, OUTPUT_DIR)
        plot_expected_utility(df, OUTPUT_DIR)

        print(f"All plots saved to {OUTPUT_DIR}")
    else:
        print("No data loaded or DataFrame is empty. Skipping plotting.")

if __name__ == '__main__':
    main()