import pandas as pd
import numpy as np
import os
import glob
from scipy.stats import norm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

# --- Configuration ---
LOG_DIR = '/root/binance-market-making/Market-Making-Algo/data_logs'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'utility_report')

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
        return None

    df_list = []
    for file_path in csv_files:
        try:
            df_part = pd.read_csv(file_path)
            # For this analysis, we need particle data which is not in the logs.
            # We will simulate it based on the mean and variance from the logs.
            df_list.append(df_part)
        except Exception as e:
            print(f"Warning: Could not read or process {os.path.basename(file_path)}. Error: {e}")
            continue

    if not df_list:
        return None

    df = pd.concat(df_list, ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Ensure necessary columns are numeric and drop rows with NaNs in key columns
    cols = ['last_traded_price', 'E_Xt', 'Var_Xt', 'E_Zt', 'Var_Zt', 'calculated_lam_t']
    df.dropna(subset=cols, inplace=True)
    df = df[df['last_traded_price'] > 0]
    return df

# --- Utility Calculation Function ---

def calculate_utility_landscape(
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
    This function re-creates the decision space for visualization.
    """
    estimated_true_price = np.exp(estimated_true_log_price)

    # Define the grid of spreads to search over
    max_spread = (spread_range_bps / 10000.0) * estimated_true_price
    spread_values = np.linspace(0, max_spread, n_grid_steps)

    # Create a meshgrid for bid and ask deltas from the true price
    # delta = (spread / 2)
    delta_b_vals = spread_values / 2
    delta_a_vals = spread_values / 2
    
    utility_grid = np.zeros((n_grid_steps, n_grid_steps))

    # Pre-calculate common terms
    true_price_particles = np.exp(particles_xt)
    observation_noise_std = lambda_t * np.exp(particles_zt)
    observation_noise_std = np.maximum(observation_noise_std, 1e-9)

    utility_func = lambda w: (1.0 - np.exp(-alpha_risk * w)) / alpha_risk if abs(alpha_risk) > 1e-9 else w

    for i, db in enumerate(delta_b_vals):
        for j, da in enumerate(delta_a_vals):
            pb = estimated_true_price - db
            pa = estimated_true_price + da

            if pb >= pa:
                utility_grid[i, j] = -np.inf # Invalid crossed quote
                continue
            
            log_pb = np.log(pb)
            log_pa = np.log(pa)

            # Probabilities of hit/lift per particle (from the formula provided)
            z_scores_b = (log_pb - particles_xt) / observation_noise_std
            z_scores_a = (log_pa - particles_xt) / observation_noise_std
            
            prob_bid_hit = norm.cdf(z_scores_b)
            prob_ask_lifted = 1.0 - norm.cdf(z_scores_a)
            prob_no_trade = np.maximum(0.0, norm.cdf(z_scores_a) - norm.cdf(z_scores_b))
            
            # PnL scenarios
            pnl_bid_hit = quantity * (true_price_particles - pb)
            pnl_ask_lifted = quantity * (pa - true_price_particles)
            
            # Utility for each scenario
            utility_bid_hit = utility_func(pnl_bid_hit)
            utility_ask_lifted = utility_func(pnl_ask_lifted)
            utility_no_trade = utility_func(0.0)
            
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


# --- Plotting Function ---
def plot_3d_utility_surface(utility_grid, delta_b, delta_a, snapshot_data, output_dir):
    """
    Creates a 3D surface plot of the utility landscape.
    """
    fig = plt.figure(figsize=(18, 12))
    ax = fig.add_subplot(111, projection='3d')

    # Create meshgrid for plotting
    B, A = np.meshgrid(delta_b, delta_a)
    
    # Plot the surface
    surf = ax.plot_surface(B, A, utility_grid.T, cmap=cm.viridis, linewidth=0, antialiased=False, alpha=0.9)

    # Find and highlight the maximum utility point
    max_utility = np.nanmax(utility_grid)
    if np.isfinite(max_utility):
        idx = np.unravel_index(np.nanargmax(utility_grid), utility_grid.shape)
        max_b_delta = delta_b[idx[0]]
        max_a_delta = delta_a[idx[1]]
        ax.scatter(max_b_delta, max_a_delta, max_utility, color='red', s=200, label=f'Optimal Quote (Utility={max_utility:.4f})', depthshade=False, edgecolor='black', linewidth=1.5)

    ax.set_title(f'Expected Utility Landscape at {snapshot_data["timestamp"]}', fontsize=20, pad=20)
    ax.set_xlabel('Bid Spread (Delta from Fair Price)', fontsize=12, labelpad=15)
    ax.set_ylabel('Ask Spread (Delta from Fair Price)', fontsize=12, labelpad=15)
    ax.set_zlabel('Expected Utility', fontsize=12, labelpad=10)
    
    ax.view_init(elev=30., azim=-60) # Set viewing angle
    fig.colorbar(surf, shrink=0.5, aspect=5, label='Utility Value')
    plt.legend()
    plt.savefig(os.path.join(output_dir, f'utility_surface_{snapshot_data["timestamp"]:%Y%m%d_%H%M%S}.png'))
    plt.close()
    print(f"Saved: utility_surface_{snapshot_data['timestamp']:%Y%m%d_%H%M%S}.png")


# --- Main Execution ---
def main():
    """Main function to load data and generate the utility landscape plot."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading data...")
    df = load_and_prepare_data(LOG_DIR)
    if df is None or df.empty:
        print("Execution halted: No data to process.")
        return

    # --- Select a single timestamp to analyze ---
    # We pick a point in the middle of the dataset to ensure it's interesting
    snapshot_index = len(df) // 2
    snapshot_data = df.iloc[snapshot_index]
    print(f"\nAnalyzing snapshot from timestamp: {snapshot_data['timestamp']}")

    # --- Simulate Particle Data for the Snapshot ---
    # In a real scenario, you would have the particle data. Here we simulate it
    # based on the logged mean (E_Xt, E_Zt) and variance (Var_Xt, Var_Zt).
    n_particles = 1000
    particles_xt = np.random.normal(snapshot_data['E_Xt'], np.sqrt(snapshot_data['Var_Xt']), n_particles)
    particles_zt = np.random.normal(snapshot_data['E_Zt'], np.sqrt(snapshot_data['Var_Zt']), n_particles)
    particle_weights = np.ones(n_particles) / n_particles

    # --- Calculate the Utility Landscape ---
    print("Calculating utility landscape for the selected snapshot...")
    utility_grid, delta_b, delta_a = calculate_utility_landscape(
        estimated_true_log_price=snapshot_data['E_Xt'],
        particles_xt=particles_xt,
        particles_zt=particles_zt,
        particle_weights=particle_weights,
        lambda_t=snapshot_data['calculated_lam_t'],
        alpha_risk=0.1,  # Example risk aversion
        quantity=1.0,    # Example trade quantity
        spread_range_bps=50, # Search spreads up to 50 BPS
        n_grid_steps=40      # Create a 40x40 grid
    )

    # --- Generate the 3D Plot ---
    if np.any(np.isfinite(utility_grid)):
        print("Generating 3D surface plot...")
        plot_3d_utility_surface(utility_grid, delta_b, delta_a, snapshot_data, OUTPUT_DIR)
        print("Analysis complete.")
    else:
        print("Could not calculate a valid utility landscape. Skipping plot generation.")

if __name__ == '__main__':
    main()
