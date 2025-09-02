import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import os
import glob
from datetime import datetime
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


# --- Redesigned Plots for Justifying Model Choice ---

def plot_log_return_distribution(df, output_dir):
    """
    Plots the distribution of log returns using Plotly.
    """
    if 'log_returns' not in df.columns:
        print("Skipping log return distribution: 'log_returns' column not found.")
        return
    log_returns = df['log_returns'].dropna()
    if len(log_returns) < 50:
        print("Not enough data points for meaningful distribution plot.")
        return

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.1,
                        subplot_titles=('Full Distribution (Log Scale on Y-Axis)', 'Zoom on Tails'))

    # Top Plot: Full Distribution
    fig.add_trace(go.Histogram(x=log_returns, name='Empirical Distribution',
                               histnorm='probability density', nbinsx=250,
                               marker_color='dodgerblue', opacity=0.7),
                  row=1, col=1)

    mu, std = stats.norm.fit(log_returns)
    x = np.linspace(log_returns.min(), log_returns.max(), 500)
    p = stats.norm.pdf(x, mu, std)
    fig.add_trace(go.Scatter(x=x, y=p, mode='lines',
                             name=f'Normal Fit (μ={mu:.2e}, σ={std:.2e})',
                             line=dict(color='red', dash='dash')),
                  row=1, col=1)

    fig.update_yaxes(title_text='Density (Log Scale)', type="log", row=1, col=1)

    # Bottom Plot: Tails
    tail_threshold = 4 * std
    tails_data = log_returns[np.abs(log_returns) > tail_threshold]
    fig.add_trace(go.Histogram(x=tails_data, name=f'Empirical Tails (> {tail_threshold:.2e})',
                               histnorm='probability density', nbinsx=50,
                               marker_color='orangered'),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=p, mode='lines',
                             name=f'Normal Fit', showlegend=False,
                             line=dict(color='red', dash='dash')),
                  row=2, col=1)

    fig.update_yaxes(title_text='Density', row=2, col=1)
    fig.update_xaxes(title_text='Log Return', row=2, col=1)
    
    fig.update_layout(title_text='Distribution of Market Log Returns vs. Normal Distribution',
                      title_x=0.5, height=800, bargap=0.1)

    fig.write_html(os.path.join(output_dir, '1_empirical_returns_distribution.html'))
    print("Saved: 1_empirical_returns_distribution.html")

# --- Snapshot Plotting Functions (Modified to Zoom and use Plotly) ---

def plot_price_and_filter_state(df, output_dir):
    """
    Plots a zoomed-in view of the observed price and estimated true price using Plotly.
    """
    df_plot = df.set_index('timestamp')
    start_date = '2025-06-09'
    end_date = '2025-06-14'
    df_plot = df_plot.loc[start_date:end_date]
    print(f"Plotting zoomed price view for date range: {start_date} to {end_date}")

    fig = go.Figure()

    # Add credible interval first to have it in the background
    xt_quantile_cols = sorted([col for col in df_plot.columns if 'Xt_p' in col and df_plot[col].notna().any()])
    if len(xt_quantile_cols) >= 2:
        lower_bound_col = xt_quantile_cols[0]
        upper_bound_col = xt_quantile_cols[-1]
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[lower_bound_col]),
                                 mode='lines', line=dict(width=0),
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[upper_bound_col]),
                                 mode='lines', line=dict(width=0),
                                 fill='tonexty', fillcolor='rgba(211,211,211,0.5)',
                                 name='Credible Interval'))

    # Add main price traces
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['last_traded_price'],
                             mode='lines', name='Observed Price (Yt)',
                             line=dict(color='skyblue', width=2)))

    if 'E_Xt' in df_plot.columns and df_plot['E_Xt'].notna().any():
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot['E_Xt']),
                                 mode='lines', name='Estimated True Price (e^E[Xt])',
                                 line=dict(color='red', width=2.5)))

    fig.update_layout(title_text='Time Series: Observed Price and Estimated True Price (Zoomed)',
                      title_x=0.5, xaxis_title='Timestamp', yaxis_title='Price',
                      height=600)

    fig.write_html(os.path.join(output_dir, '4_timeseries_price_filter_state_ZOOMED.html'))
    print("Saved: 4_timeseries_price_filter_state_ZOOMED.html")

def plot_volatility_timeseries(df, output_dir):
    """
    Plots a zoomed-in view of the estimated annualized volatility using Plotly.
    """
    if 'E_Zt' not in df.columns or not df['E_Zt'].notna().any(): return
    
    df_plot = df.set_index('timestamp')
    start_date = '2025-06-09'
    end_date = '2025-06-14'
    df_plot = df_plot.loc[start_date:end_date]
    print(f"Plotting zoomed volatility view for date range: {start_date} to {end_date}")

    fig = go.Figure()

    # Add credible interval first
    zt_quantile_cols = sorted([col for col in df_plot.columns if 'Zt_p' in col and df_plot[col].notna().any()])
    if len(zt_quantile_cols) >= 2:
        lower_bound_col = zt_quantile_cols[0]
        upper_bound_col = zt_quantile_cols[-1]
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[lower_bound_col]) * np.sqrt(365) * 100,
                                 mode='lines', line=dict(width=0),
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=df_plot.index, y=np.exp(df_plot[upper_bound_col]) * np.sqrt(365) * 100,
                                 mode='lines', line=dict(width=0),
                                 fill='tonexty', fillcolor='rgba(211,211,211,0.5)',
                                 name='Credible Interval'))
    
    # Add main volatility trace
    annualized_vol_pct = np.exp(df_plot['E_Zt']) * np.sqrt(365) * 100
    fig.add_trace(go.Scatter(x=df_plot.index, y=annualized_vol_pct,
                             mode='lines', name='Est. Annualized Volatility (%)',
                             line=dict(color='blue', width=2.5)))

    fig.update_layout(title_text='Time Series: Estimated Annualized Volatility (Zoomed)',
                      title_x=0.5, xaxis_title='Timestamp', yaxis_title='Annualized Volatility (%)',
                      height=600)

    fig.write_html(os.path.join(output_dir, '5_timeseries_volatility_state_ZOOMED.html'))
    print("Saved: 5_timeseries_volatility_state_ZOOMED.html")

def main():
    """Main function to load data and generate all plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_and_prepare_data(LOG_DIR)
    if df is not None and not df.empty:
        print("\n" + "="*50)
        print("Generating Model Justification Plots (Full Timeseries)...")
        print("="*50)
        plot_log_return_distribution(df.copy(), OUTPUT_DIR)
        # Other full-timeseries plots can be called here if needed

        print("\n" + "="*50)
        print("Generating Algorithm State Time-Series Plots (Zoomed View)...")
        print("="*50)
        plot_price_and_filter_state(df.copy(), OUTPUT_DIR)
        plot_volatility_timeseries(df.copy(), OUTPUT_DIR)
        
        print("\n" + "="*50)
        print(f"All plots saved to directory: {os.path.abspath(OUTPUT_DIR)}")
    else:
        print("Execution finished: No data loaded or DataFrame was empty.")

if __name__ == '__main__':
    main()
