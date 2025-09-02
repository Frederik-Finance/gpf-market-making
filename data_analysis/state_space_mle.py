import pandas as pd
import numpy as np
import os
import glob
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# --- Configuration ---
LOG_DIR = '/root/binance-market-making/Market-Making-Algo/data_logs'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mle_cluster_report')
TIME_SEGMENT_HOURS = 1  # Duration of each time window for MLE in hours

# Suppress RuntimeWarning from sqrt of negative numbers, which we handle
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --- Data Loading (Consistent with previous script) ---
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

    # Ensure necessary columns are numeric and drop rows with NaNs in key columns
    cols_to_numeric = ['last_traded_price', 'E_Xt', 'E_Zt']
    for col in cols_to_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df.dropna(subset=cols_to_numeric, inplace=True)
    
    # Filter out non-positive prices before taking the log
    df = df[df['last_traded_price'] > 0]
    
    # Create the log price column needed for the likelihood function
    df['log_price'] = np.log(df['last_traded_price'])
    
    # Calculate time difference 'dt' for the likelihood function
    df['dt'] = df['timestamp'].diff().dt.total_seconds().fillna(0)

    return df

# --- Maximum Likelihood Estimation (MLE) ---

def log_likelihood_heston(params, data):
    """
    Calculates the negative log-likelihood of the Heston model parameters given the data.
    This version includes robustness checks and a joint likelihood for both price and volatility.
    """
    kappa_price, kappa_vol, theta_vol, sigma_vol = params
    local_data = data.copy()
    local_data['xt_prev'] = local_data['E_Xt'].shift(1)
    local_data['zt_prev'] = local_data['E_Zt'].shift(1)
    local_data.dropna(inplace=True)
    
    if local_data.empty: return np.inf

    # --- Price Likelihood ---
    mu_price_target = local_data['log_price'].mean()
    xt_pred = local_data['xt_prev'] + kappa_price * (mu_price_target - local_data['xt_prev']) * local_data['dt']
    price_variance = np.maximum(np.exp(local_data['zt_prev'])**2 * local_data['dt'], 1e-12)
    log_likelihood_price = norm.logpdf(local_data['log_price'], loc=xt_pred, scale=np.sqrt(price_variance))
    
    # --- Volatility Likelihood ---
    zt_pred = local_data['zt_prev'] + kappa_vol * (theta_vol - local_data['zt_prev']) * local_data['dt']
    vol_variance = np.maximum(sigma_vol**2 * local_data['dt'], 1e-12)
    log_likelihood_vol = norm.logpdf(local_data['E_Zt'], loc=zt_pred, scale=np.sqrt(vol_variance))

    # --- Robustness and Combined Likelihood ---
    if np.any(~np.isfinite(log_likelihood_price)) or np.any(~np.isfinite(log_likelihood_vol)):
        return np.inf
        
    return -(np.sum(log_likelihood_price) + np.sum(log_likelihood_vol))


def find_optimal_params_for_segment(segment):
    """
    Runs the MLE optimization for a single data segment.
    """
    segment = segment[segment['dt'] > 0].copy()
    if len(segment) < 50: return None
        
    initial_theta_vol = segment['E_Zt'].mean()
    initial_params = [0.5, 0.1, initial_theta_vol, 0.2]  
    bounds = [(1e-3, 10), (1e-3, 10), (-10, -1), (1e-3, 5)]
    
    result = minimize(log_likelihood_heston, initial_params, args=(segment,), method='L-BFGS-B', bounds=bounds, options={'disp': False, 'maxiter': 200})
    
    if result.success:
        return result.x
    else:
        if "ABNORMAL" in result.message.upper(): print(f"Warning: Optimization failed. Msg: {result.message}")
        return None

# --- Clustering and Visualization ---

def plot_tsne_clusters(params_df):
    """
    Performs K-Means clustering and visualizes the results with t-SNE.
    """
    if len(params_df) < 2:
        print("Not enough data points to generate a t-SNE plot.")
        return

    print("\nVisualizing parameter regimes with t-SNE...")
    perplexity_value = min(25, len(params_df) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity_value, random_state=42)
    
    numeric_cols = ['kappa_price', 'kappa_vol', 'theta_vol', 'sigma_vol']
    params_2d = tsne.fit_transform(params_df[numeric_cols])
    
    params_df['tsne-2d-one'] = params_2d[:,0]
    params_df['tsne-2d-two'] = params_2d[:,1]
    
    plt.figure(figsize=(16, 10))
    sns.scatterplot(
        x="tsne-2d-one", y="tsne-2d-two",
        hue="cluster",
        palette=sns.color_palette("hsv", n_colors=params_df['cluster'].nunique()),
        data=params_df, legend="full", alpha=0.8, s=150)
    plt.title('t-SNE Projection of Optimal Parameter Clusters', fontsize=20, pad=20)
    plt.xlabel('t-SNE Dimension 1', fontsize=14)
    plt.ylabel('t-SNE Dimension 2', fontsize=14)
    plt.legend(title='Parameter Regime')
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'parameter_clusters_tsne.png'))
    plt.close()
    print(f"Saved: parameter_clusters_tsne.png")

# --- Final Visualization Function ---
def plot_timeseries_with_regimes_and_mse(df, params_df):
    """
    Plots the price time series with shaded backgrounds for each cluster/regime,
    and a subplot showing the model's rolling MSE. This version zooms into a specific date range.
    """
    print("\nGenerating final time series plot with regimes and rolling MSE...")

    # 1. Prepare data: Map clusters back to the main dataframe
    df.set_index('timestamp', inplace=True)
    params_df.set_index('timestamp', inplace=True)
    df_merged = pd.merge_asof(df, params_df[['cluster']], 
                              left_index=True, right_index=True, 
                              direction='backward')

    # 2. Calculate rolling MSE
    df_merged['squared_error'] = (df_merged['last_traded_price'] - np.exp(df_merged['E_Xt'].shift(1)))**2
    time_window = f'{TIME_SEGMENT_HOURS}h'
    df_merged['rolling_mse'] = df_merged['squared_error'].rolling(window=time_window, min_periods=10).mean()

    # Define the date range to zoom in on
    start_date = '2025-06-09'
    end_date = '2025-06-14'
    plot_data = df_merged.loc[start_date:end_date]
    print(f"Plotting zoomed view for date range: {start_date} to {end_date}")

    # 3. Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), sharex=True, 
                                  gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('Market Regimes and Model Performance (Zoomed View)', fontsize=22, y=0.95)

    # 4. Top plot: Price and shaded regimes, using the filtered 'plot_data'
    ax1.plot(plot_data.index, plot_data['last_traded_price'], label='Observed Mid-Price', color='black', linewidth=0.9)
    
    # FIX: Create a robust color mapping for all possible clusters
    all_clusters = sorted(df_merged['cluster'].dropna().unique())
    palette = sns.color_palette("Set2", n_colors=len(all_clusters))
    color_map = {cluster_id: color for cluster_id, color in zip(all_clusters, palette)}

    # Ensure cluster IDs are handled correctly if some are not in the zoomed range
    unique_clusters_in_view = sorted(plot_data['cluster'].dropna().unique())
    for cluster_id in unique_clusters_in_view:
        is_cluster = plot_data['cluster'] == cluster_id
        ax1.fill_between(plot_data.index, ax1.get_ylim()[0], ax1.get_ylim()[1], 
                         where=is_cluster, color=color_map[cluster_id], 
                         alpha=0.3, label=f'Regime {int(cluster_id)}')
    
    ax1.set_ylabel('Asset Price', fontsize=14)
    ax1.set_title('Price Time Series by Detected Market Regime', fontsize=16)
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    # ax1.legend(by_label.values(), by_label.keys())
    ax1.grid(True, which='major', linestyle='--', linewidth=0.5)

    # 5. Bottom plot: Rolling MSE, using the filtered 'plot_data'
    ax2.plot(plot_data.index, plot_data['rolling_mse'], label='Rolling MSE', color='crimson')
    ax2.set_xlabel('Timestamp', fontsize=14)
    ax2.set_ylabel('Rolling MSE', fontsize=14)
    ax2.set_yscale('log')
    ax2.set_title("Model's One-Step-Ahead Prediction Error", fontsize=16)
    # ax2.legend()
    ax2.grid(True, which='major', linestyle='--', linewidth=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(OUTPUT_DIR, 'timeseries_regimes_and_mse_ZOOMED.png'))
    plt.close()
    print("Saved: timeseries_regimes_and_mse_ZOOMED.png")


# --- Main Execution ---
def main():
    """Main function to run the full analysis pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading and preparing data...")
    df = load_and_prepare_data(LOG_DIR)
    if df is None or df.empty:
        print("Execution halted: No data to process.")
        return

    # --- 1. Segment Data and Run MLE ---
    print("\nSegmenting data and running MLE on each window...")
    df.set_index('timestamp', inplace=True)
    time_rule = f'{TIME_SEGMENT_HOURS}h'
    
    optimal_params_list = []
    segment_timestamps = []
    for name, segment in df.groupby(pd.Grouper(freq=time_rule)):
        print(f"Processing segment: {name}")
        if segment.empty: continue
        optimal_params = find_optimal_params_for_segment(segment)
        if optimal_params is not None:
            optimal_params_list.append(optimal_params)
            segment_timestamps.append(name)

    if not optimal_params_list:
        print("MLE failed for all segments. Cannot proceed.")
        return

    params_df = pd.DataFrame(optimal_params_list, columns=['kappa_price', 'kappa_vol', 'theta_vol', 'sigma_vol'])
    params_df['timestamp'] = segment_timestamps
    print(f"\nSuccessfully found optimal parameters for {len(params_df)} segments.")
    print("Sample of found parameters:\n", params_df.head())

    # --- 2. K-Means Clustering ---
    print("\nClustering parameters with K-Means...")
    n_samples = len(params_df)
    if n_samples < 3:
        print("Not enough segments to form multiple clusters. Skipping.")
        return
    else:
        n_clusters = min(5, n_samples)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        
        numeric_cols = ['kappa_price', 'kappa_vol', 'theta_vol', 'sigma_vol']
        params_df['cluster'] = kmeans.fit_predict(params_df[numeric_cols])
        
        print("\nCluster centers (mean parameters for each regime):\n", params_df.groupby('cluster').mean())

        # --- [NEW] Calculate and Report Rolling Error Metrics per Cluster ---
        print("\nCalculating rolling error metrics per cluster...")

        # Create a copy of the original df with its timestamp index for merging
        df_for_error_calc = df.copy()

        # Prepare params_df for merging by setting timestamp as index
        params_df_indexed = params_df.copy()
        params_df_indexed.set_index('timestamp', inplace=True)

        # Merge cluster assignments back into the main dataframe
        df_merged = pd.merge_asof(df_for_error_calc, params_df_indexed[['cluster']],
                                  left_index=True, right_index=True,
                                  direction='backward')
        df_merged.dropna(subset=['cluster'], inplace=True)

        # Calculate one-step-ahead squared error
        df_merged['squared_error'] = (df_merged['last_traded_price'] - np.exp(df_merged['E_Xt'].shift(1)))**2
        df_merged.dropna(subset=['squared_error'], inplace=True)

        # Calculate rolling MSE and RMSE
        time_window = f'{TIME_SEGMENT_HOURS}h'
        df_merged['rolling_mse'] = df_merged['squared_error'].rolling(window=time_window, min_periods=10).mean()
        df_merged['rolling_rmse'] = np.sqrt(df_merged['rolling_mse'])

        # Drop any NaNs that resulted from the rolling calculations
        df_merged.dropna(subset=['rolling_mse', 'rolling_rmse'], inplace=True)

        if not df_merged.empty:
            # Group by the identified clusters and calculate error statistics
            cluster_error_stats = df_merged.groupby('cluster')[['rolling_mse', 'rolling_rmse']].agg(['mean', 'median'])
            print("\nRolling MSE and RMSE Statistics per Cluster:\n", cluster_error_stats)
        else:
            print("\nCould not calculate error statistics; no data remained after processing.")

        # --- 3. t-SNE & Final Timeseries Visualization ---
        # The plotting functions use their own copies of the dataframes
        plot_tsne_clusters(params_df.copy())
        # The main df is reset here for the plotting function, which expects a non-indexed df
        plot_timeseries_with_regimes_and_mse(df.reset_index(), params_df.copy())
    
    print("\n" + "="*50)
    print(f"Analysis complete. Report saved to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == '__main__':
    main()