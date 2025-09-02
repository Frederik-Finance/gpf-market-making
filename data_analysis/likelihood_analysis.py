import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from datetime import datetime
import numpy as np
from scipy import stats # Needed for probplot and norm
import warnings

# Suppress specific warnings for a cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# --- Configuration ---
# The script will now scan this directory for all .csv files.
LOG_DIR = '/root/binance-market-making/Market-Making-Algo/data_logs'

# Define the output directory relative to this script's location
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'charts_report_consolidated')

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
    df = df.sort_values('timestamp').reset_index(drop=True)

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

    if 'last_traded_price' in df.columns and df['last_traded_price'].nunique() > 1:
        df['log_returns'] = np.log(df['last_traded_price']).diff()

    return df


# --- Redesigned Plots for Justifying Model Choice ---

def plot_log_return_distribution(df, output_dir):
    if 'log_returns' not in df.columns: return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 50: return

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Distribution of Market Log Returns vs. Normal Distribution', fontsize=20, y=0.96)

    sns.histplot(log_returns, kde=False, stat="density", label='Empirical Distribution', color='dodgerblue', bins=250, ax=ax1, alpha=0.7)
    mu, std = stats.norm.fit(log_returns)
    x = np.linspace(log_returns.min(), log_returns.max(), 500)
    p = stats.norm.pdf(x, mu, std)
    ax1.plot(x, p, 'r--', linewidth=2, label=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})')
    ax1.set_yscale('log')
    ax1.set_title('Full Distribution (Log Scale on Y-Axis)', fontsize=14)
    ax1.set_ylabel('Density (Log Scale)')
    ax1.legend()
    ax1.text(0.05, 0.95, 'Log scale reveals the "fat tails" that are\nmuch larger than the normal fit predicts.', transform=ax1.transAxes, fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='ivory', alpha=0.8))

    tail_threshold = 4 * std
    tails_data = log_returns[np.abs(log_returns) > tail_threshold]
    sns.histplot(tails_data, kde=False, stat="density", color='orangered', bins=50, ax=ax2, label=f'Empirical Tails (> {tail_threshold:.2e})')
    ax2.plot(x, p, 'r--', linewidth=2)
    ax2.set_title(f'Zoom on Tails (Events Beyond 4 Std Dev)', fontsize=14)
    ax2.set_xlabel('Log Return', fontsize=12)
    ax2.set_ylabel('Density')
    ax2.legend()
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(output_dir, '1_empirical_returns_distribution.png'))
    plt.close()
    print("Saved: 1_empirical_returns_distribution.png")

def plot_log_return_qq(df, output_dir):
    if 'log_returns' not in df.columns: return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 20: return

    lower_bound = log_returns.quantile(0.005)
    upper_bound = log_returns.quantile(0.995)
    log_returns_filtered = log_returns[(log_returns >= lower_bound) & (log_returns <= upper_bound)]

    plt.style.use('seaborn-v0_8-whitegrid')
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)
    stats.probplot(log_returns_filtered, dist=stats.norm, plot=ax)
    
    ax.get_lines()[0].set_markerfacecolor('deepskyblue'); ax.get_lines()[0].set_markeredgecolor('darkblue'); ax.get_lines()[0].set_markersize(4.0); ax.get_lines()[0].set_alpha(0.5)
    ax.get_lines()[1].set_linewidth(3.0); ax.get_lines()[1].set_color('red')

    ax.set_title('Q-Q Plot of Log Returns vs. Normal', fontsize=20); ax.set_xlabel('Theoretical Quantiles (Normal)', fontsize=14); ax.set_ylabel('Sample Quantiles (Log Returns)', fontsize=14)
    ax.text(0.95, 0.05, 'S-shaped curve shows data has "fat tails"\nand is more peaked than a normal distribution.', transform=ax.transAxes, fontsize=12, verticalalignment='bottom', horizontalalignment='right', bbox=dict(boxstyle='round,pad=0.5', fc='ivory', alpha=0.7))

    plt.savefig(os.path.join(output_dir, '2_empirical_returns_qq_plot.png'))
    plt.close()
    print("Saved: 2_empirical_returns_qq_plot.png")

def plot_standardized_innovations_distribution(df, output_dir):
    required_cols = ['last_traded_price', 'E_Xt', 'E_Zt']
    if not all(col in df.columns for col in required_cols): return

    df_valid = df.dropna(subset=required_cols).copy()
    df_valid = df_valid[df_valid['last_traded_price'] > 0]
    df_valid['innovation'] = np.log(df_valid['last_traded_price']) - df_valid['E_Xt']
    df_valid['std_innovation'] = df_valid['innovation'] / np.exp(df_valid['E_Zt'])
    std_innovations = df_valid['std_innovation'].dropna()
    if len(std_innovations) < 50: return

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Distribution of Standardized Filter Innovations', fontsize=20, y=0.96)

    sns.histplot(std_innovations, kde=False, stat="density", label='Standardized Innovations', color='mediumseagreen', bins=250, ax=ax1, alpha=0.7)
    mu, std = 0, 1
    x = np.linspace(std_innovations.min(), std_innovations.max(), 500)
    p = stats.norm.pdf(x, mu, std)
    ax1.plot(x, p, 'k--', linewidth=2, label='Standard Normal N(0,1)')
    fit_mu, fit_std = stats.norm.fit(std_innovations)
    ax1.axvline(fit_mu, color='red', linestyle=':', label=f'Innovations Mean = {fit_mu:.3f}')
    ax1.set_yscale('log'); ax1.set_title('Full Distribution (Log Scale on Y-Axis)', fontsize=14); ax1.set_ylabel('Density (Log Scale)'); ax1.legend(); ax1.set_xlim(-8, 8)

    tail_threshold = 4
    tails_data = std_innovations[np.abs(std_innovations) > tail_threshold]
    if not tails_data.empty:
        sns.histplot(tails_data, kde=False, stat="density", color='tomato', bins=50, ax=ax2, label=f'Empirical Tails (> {tail_threshold} Std Dev)')
    ax2.plot(x, p, 'k--', linewidth=2)
    ax2.set_title(f'Zoom on Tails (Events Beyond 4 Std Dev)', fontsize=14); ax2.set_xlabel('Standardized Innovation: (log(Yt) - E[Xt]) / exp(E[Zt])', fontsize=12); ax2.set_ylabel('Density');
    if not tails_data.empty:
        ax2.legend()
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(output_dir, '3_filter_innovations_distribution.png'))
    plt.close()
    print("Saved: 3_filter_innovations_distribution.png")

# --- Snapshot Plotting Functions ---

def plot_price_and_filter_state(df, output_dir):
    plt.figure(figsize=(18, 8)); plt.style.use('seaborn-v0_8-whitegrid')
    plt.plot(df['timestamp'], df['last_traded_price'], label='Observed Price (Yt)', alpha=0.7, color='skyblue', linewidth=1)
    if 'E_Xt' in df.columns and df['E_Xt'].notna().any():
        plt.plot(df['timestamp'], np.exp(df['E_Xt']), label='Estimated True Price (e^E[Xt])', color='red', linewidth=1.5)
    xt_quantile_cols = sorted([col for col in df.columns if 'Xt_p' in col and df[col].notna().any()])
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(xt_quantile_cols)))
    for i, col in enumerate(xt_quantile_cols):
        plt.plot(df['timestamp'], np.exp(df[col]), label=f'p{col.split("p")[-1]}', linestyle='--', alpha=0.4, color=colors[i], linewidth=1)
    plt.title('Time Series: Observed Price and Estimated True Price', fontsize=16); plt.xlabel('Timestamp', fontsize=12); plt.ylabel('Price', fontsize=12)
    plt.legend(loc='upper left', fontsize='small'); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_timeseries_price_filter_state.png')); plt.close()
    print("Saved: 4_timeseries_price_filter_state.png")

def plot_volatility_timeseries(df, output_dir):
    plt.figure(figsize=(18, 8)); plt.style.use('seaborn-v0_8-whitegrid')
    if 'E_Zt' in df.columns and df['E_Zt'].notna().any():
        annualized_vol_pct = np.exp(df['E_Zt']) * np.sqrt(365) * 100
        plt.plot(df['timestamp'], annualized_vol_pct, label='Est. Annualized Volatility (%)', color='blue', linewidth=1.5)
    zt_quantile_cols = sorted([col for col in df.columns if 'Zt_p' in col and df[col].notna().any()])
    colors = plt.cm.viridis(np.linspace(0, 1, len(zt_quantile_cols)))
    for i, col in enumerate(zt_quantile_cols):
        annualized_vol_q_pct = np.exp(df[col]) * np.sqrt(365) * 100
        plt.plot(df['timestamp'], annualized_vol_q_pct, label=f'p{col.split("p")[-1]}', linestyle='--', alpha=0.5, color=colors[i], linewidth=1)
    plt.title('Time Series: Estimated Annualized Volatility', fontsize=16); plt.xlabel('Timestamp', fontsize=12); plt.ylabel('Annualized Volatility (%)', fontsize=12)
    plt.legend(loc='upper left', fontsize='small'); plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '5_timeseries_volatility_state.png')); plt.close()
    print("Saved: 5_timeseries_volatility_state.png")

def plot_volatility_distribution_histogram(df, output_dir):
    if 'E_Zt' not in df.columns: return
    annualized_vol_pct = (np.exp(df['E_Zt']) * np.sqrt(365) * 100).dropna()
    if len(annualized_vol_pct) < 50: return

    plt.style.use('seaborn-v0_8-whitegrid'); plt.figure(figsize=(14, 8))
    ax = sns.kdeplot(annualized_vol_pct, color='darkcyan', fill=True, linewidth=2, label='KDE of Volatility')
    sns.rugplot(annualized_vol_pct, color='black', alpha=0.2, height=0.05, label='Volatility Levels')
    plt.title('Distribution of Estimated Annualized Volatility', fontsize=20); plt.xlabel('Annualized Volatility (%)', fontsize=14); plt.ylabel('Density', fontsize=14)
    plt.text(0.95, 0.95, 'KDE shows the smoothed distribution of the\nmodel\'s volatility estimates. The rug plot at\nthe bottom shows the discrete levels produced.', transform=ax.transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right', bbox=dict(boxstyle='round,pad=0.5', fc='ivory', alpha=0.8))
    plt.legend()
    plt.savefig(os.path.join(output_dir, '6_empirical_volatility_distribution.png')); plt.close()
    print("Saved: 6_empirical_volatility_distribution.png")

# --- GMM SENSITIVITY ANALYSIS ---

def perform_gmm_sensitivity_analysis(df, output_dir):
    """
    Performs a sensitivity analysis on the GMM likelihood model by comparing
    a baseline Normal model against GMMs with different jump factors.
    Calculates Log-Likelihood, AIC, and BIC for model comparison.
    """
    required_cols = ['last_traded_price', 'log_returns', 'E_Xt', 'E_Zt', 'calculated_lam_t']
    if not all(col in df.columns for col in required_cols):
        print("Skipping GMM analysis: Missing one of the required columns for likelihood calculation.")
        return

    analysis_df = df[required_cols].dropna().copy()
    if len(analysis_df) < 100:
        print("Not enough valid data points for GMM sensitivity analysis.")
        return

    models = {
        'Normal': {'type': 'normal', 'jump_factor': 1.0, 'w1': 1.0, 'k': 2},
        'GMM (Jump x2)': {'type': 'gmm', 'jump_factor': 2.0, 'w1': 0.8, 'k': 3},
        'GMM (Jump x3)': {'type': 'gmm', 'jump_factor': 3.0, 'w1': 0.8, 'k': 3},
        'GMM (Jump x5)': {'type': 'gmm', 'jump_factor': 5.0, 'w1': 0.8, 'k': 3},
        'GMM (Jump x10)': {'type': 'gmm', 'jump_factor': 10.0, 'w1': 0.8, 'k': 3},
    }
    
    logY_obs = np.log(analysis_df['last_traded_price'])
    expected_mean = analysis_df['E_Xt'].shift(1).bfill()
    
    lam_t = analysis_df['calculated_lam_t']
    E_Zt_prev = analysis_df['E_Zt'].shift(1).bfill()
    
    sigma_obs_base = lam_t * np.exp(E_Zt_prev)
    # --- FIX: Enforce a minimum value for the standard deviation to prevent division by zero ---
    sigma_obs_base = np.maximum(sigma_obs_base, 1e-9)

    results = []
    n_samples = len(analysis_df)
    
    for name, params in models.items():
        print(f"Analyzing model: {name}...")
        
        sigma_normal = sigma_obs_base
        
        if params['type'] == 'gmm':
            sigma_jump = sigma_obs_base * params['jump_factor']
            w1 = params['w1']
            w2 = 1.0 - w1
            
            likelihood_normal_comp = stats.norm.pdf(logY_obs, loc=expected_mean, scale=sigma_normal)
            likelihood_jump_comp = stats.norm.pdf(logY_obs, loc=expected_mean, scale=sigma_jump)
            likelihoods = w1 * likelihood_normal_comp + w2 * likelihood_jump_comp
        else: # Normal model
            likelihoods = stats.norm.pdf(logY_obs, loc=expected_mean, scale=sigma_normal)
            
        total_log_likelihood = np.sum(np.log(likelihoods + 1e-300))
        
        k = params['k']
        aic = 2 * k - 2 * total_log_likelihood
        bic = k * np.log(n_samples) - 2 * total_log_likelihood
        
        results.append({
            'Model': name,
            'Log-Likelihood': total_log_likelihood,
            'AIC': aic,
            'BIC': bic
        })

    results_df = pd.DataFrame(results)
    print("\n--- GMM Sensitivity Analysis Results ---")
    print(results_df)
    
    plot_gmm_analysis_results(results_df, output_dir)
    return results_df

def plot_gmm_analysis_results(results_df, output_dir):
    """Plots the results of the GMM sensitivity analysis."""
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
    fig.suptitle('GMM Likelihood Model Comparison', fontsize=20, y=0.97)
    
    metrics = ['Log-Likelihood', 'AIC', 'BIC']
    best_is_max = [True, False, False] 
    
    for i, metric in enumerate(metrics):
        sns.barplot(x='Model', y=metric, data=results_df, ax=axes[i], palette='viridis', hue='Model', legend=False)
        axes[i].set_title(f'{metric} Comparison', fontsize=14)
        axes[i].set_ylabel(metric, fontsize=12)
        axes[i].tick_params(axis='x', rotation=15)
        
        if results_df[metric].notna().any():
            if best_is_max[i]:
                best_val = results_df[metric].max()
            else:
                best_val = results_df[metric].min()
            
            for bar in axes[i].patches:
                if np.isclose(bar.get_height(), best_val):
                    bar.set_color('gold')
                    bar.set_edgecolor('black')
        
    axes[2].set_xlabel('Model Configuration', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(output_dir, '7_gmm_sensitivity_analysis.png'))
    plt.close()
    print("\nSaved: 7_gmm_sensitivity_analysis.png")


def main():
    """Main function to load data and generate all plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_and_prepare_data(LOG_DIR)
    if df is not None and not df.empty:
        print("\n" + "="*50)
        print("Generating Model Justification Plots...")
        print("="*50)
        plot_log_return_distribution(df.copy(), OUTPUT_DIR)
        plot_log_return_qq(df.copy(), OUTPUT_DIR)
        plot_standardized_innovations_distribution(df.copy(), OUTPUT_DIR)
        plot_volatility_distribution_histogram(df.copy(), OUTPUT_DIR)
        
        print("\n" + "="*50)
        print("Generating GMM Sensitivity Analysis...")
        print("="*50)
        perform_gmm_sensitivity_analysis(df.copy(), OUTPUT_DIR)

        print("\n" + "="*50)
        print("Generating Algorithm State Time-Series Plots...")
        print("="*50)
        plot_price_and_filter_state(df.copy(), OUTPUT_DIR)
        plot_volatility_timeseries(df.copy(), OUTPUT_DIR)
        
        print("\n" + "="*50)
        print(f"All plots saved to directory: {os.path.abspath(OUTPUT_DIR)}")
    else:
        print("Execution finished: No data loaded or DataFrame was empty.")

if __name__ == '__main__':
    main()
