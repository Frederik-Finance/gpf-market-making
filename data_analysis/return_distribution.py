import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# --- Configuration ---
LOG_DIR = '/root/binance-market-making/Market-Making-Algo/data_logs'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'return_analysis_report')

# --- Data Loading ---
def load_and_prepare_data(log_directory):
    """
    Loads and prepares the consolidated data from CSV files.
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
        print("No dataframes were successfully loaded.")
        return None

    df = pd.concat(df_list, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Select only the necessary columns and set timestamp as index
    df = df[['timestamp', 'last_traded_price']].set_index('timestamp')
    df.dropna(inplace=True)
    
    return df

# --- Analysis and Plotting Function ---
def analyze_and_plot_returns(df, freq, freq_label, output_dir):
    """
    Resamples data to a given frequency, calculates returns and volatility,
    and generates a distribution plot.
    
    Args:
        df (pd.DataFrame): The input dataframe with a DatetimeIndex.
        freq (str): The resampling frequency string (e.g., '30s', '1min').
        freq_label (str): A human-readable label for the frequency.
        output_dir (str): The directory to save the plot in.
    """
    print(f"\nAnalyzing returns for {freq_label} intervals...")
    
    if df.empty:
        print("Input dataframe is empty. Skipping.")
        return

    # 1. Resample the price data to get the last price in each interval
    price_resampled = df['last_traded_price'].resample(freq).last().dropna()
    
    # 2. Calculate logarithmic returns
    log_returns = np.log(price_resampled / price_resampled.shift(1)).dropna()
    
    # 3. Calculate realized volatility (standard deviation of returns in each window)
    # This gives a measure of volatility for each resampled period.
    realized_volatility = df['last_traded_price'].resample(freq).apply(
        lambda x: np.log(x / x.shift(1)).std()
    ).dropna()

    print(f"Descriptive Statistics for {freq_label} Log Returns:")
    print(log_returns.describe())
    
    if len(log_returns) < 20:
        print("Not enough data points after resampling to create a plot.")
        return

    # 4. Generate the plot
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(12, 7))
    
    # Plot the histogram of empirical returns
    sns.histplot(log_returns, bins=150, stat='density', 
                 label=f'Logarithmic Returns ({freq_label})', 
                 color='sandybrown', alpha=0.7)
                 
    # Overlay the best-fit normal distribution
    mu, std = norm.fit(log_returns)
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 200)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, 'dodgerblue', linewidth=2, label='Normal Distribution Fit')
    
    plt.title(f'Distribution of {freq_label} Logarithmic Returns', fontsize=18, pad=20)
    plt.xlabel('Logarithmic Return', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.legend(fontsize=12)
    
    # Save the plot
    filename = f'return_distribution_{freq_label.replace(" ", "_")}.png'
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()
    print(f"Saved: {filename}")


# --- Main Execution ---
def main():
    """Main function to run the full analysis pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading and preparing data...")
    df = load_and_prepare_data(LOG_DIR)
    
    if df is None or df.empty:
        print("Execution halted: No data to process.")
        return

    # --- Run Analysis for Different Time Frequencies ---
    analyze_and_plot_returns(df, '30s', '30-Second', OUTPUT_DIR)
    analyze_and_plot_returns(df, '1min', '1-Minute', OUTPUT_DIR)
    analyze_and_plot_returns(df, '30min', '30-Minutes', OUTPUT_DIR)

    
    print("\n" + "="*50)
    print(f"Analysis complete. Reports saved to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == '__main__':
    main()
