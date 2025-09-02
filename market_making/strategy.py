import numpy as np
import asyncio
from scipy.stats import norm
from collections import deque
from datetime import datetime, timezone
import pandas as pd # Needed for Timedelta
import uuid
from decimal import Decimal, ROUND_HALF_UP
from .inventory import InventoryManager
from .execution import OrderExecution
import numpy as np
from scipy.stats import norm
from collections import deque
from datetime import datetime, timezone
import pandas as pd

class ParticleFilterOUExpVolGPFWeights: # New name
    def __init__(self, n_particles, initial_xt_target_mean,
                 kappa_price, kappa_vol, theta_vol, sigma_vol, rho_corr,
                 max_data_points, mixture_weight_normal, mixture_jump_factor): # Added mixture params
        self.N = n_particles
        self.mu_price_target_config = float(initial_xt_target_mean) if initial_xt_target_mean is not None else None
        self.kappa_price = float(kappa_price)
        self.kappa_vol = float(kappa_vol)
        self.theta_vol_val = float(theta_vol)
        self.sigma_vol_val = float(sigma_vol)
        self.rho_corr = float(rho_corr)
        self.mixture_weight_normal = float(mixture_weight_normal)
        self.mixture_jump_factor = float(mixture_jump_factor)

        self.particles = np.zeros((self.N, 2))
        self.weights = np.ones(self.N) / self.N
        
        self.particles[:,1] = np.random.normal(self.theta_vol_val, self.sigma_vol_val * 0.75, self.N)
        
        self.current_mu_price_target = self.mu_price_target_config
        if self.current_mu_price_target is not None:
            self.particles[:,0] = np.random.normal(self.current_mu_price_target, 0.01, self.N)

        self.last_timestamp: datetime | None = None

        self.observed_prices_history = deque(maxlen=max_data_points)
        # ... (other history deques) ...
        self.estimated_xt_history = deque(maxlen=max_data_points)
        self.estimated_zt_history = deque(maxlen=max_data_points)
        self.lambda_t_history = deque(maxlen=max_data_points)
        self.volume_history = deque(maxlen=max_data_points)
        self.timestamps_history = deque(maxlen=max_data_points)
        self.log_data_history = deque(maxlen=max_data_points)

        # Quantile levels to be logged
        self.quantile_levels = [10, 25, 50, 75, 90]

        try:
            self.MIN_Z_VALUE = self.theta_vol_val - 7 * self.sigma_vol_val
            self.MAX_Z_VALUE = self.theta_vol_val + 7 * self.sigma_vol_val
        except TypeError:
            print("Warning: Invalid theta_vol or sigma_vol for MIN/MAX_Z_VALUE. Using defaults.")
            self.MIN_Z_VALUE, self.MAX_Z_VALUE = -5.0, 0.0

    def initialize_filter_xt(self, price: float, current_ts: datetime, best_bid_price: float, best_ask_price: float, order_book_depth_data: dict, delta_skew_value: float):
        x0 = np.log(price)
        self.current_mu_price_target = x0
        self.particles[:,0] = np.random.normal(x0, 0.005, self.N)
        self.weights[:] = 1.0 / self.N
        self.last_timestamp = current_ts

        E_Xt_initial = x0
        Var_Xt_initial = (0.005**2)
        E_Zt_initial = self.theta_vol_val
        Var_Zt_initial = (self.sigma_vol_val * 0.75)**2
        ESS_initial = float(self.N)
        # For initialization, quantiles might be less meaningful or based on initial spread
        # Pass empty dicts for quantiles, False for resampled, and the provided order book/skew
        initial_xt_quantiles = {q: np.nan for q in self.quantile_levels}
        initial_zt_quantiles = {q: np.nan for q in self.quantile_levels}
        self._store_history(price, 0.0, 0.0, current_ts, best_bid_price, best_ask_price,
                            E_Xt_initial, Var_Xt_initial, E_Zt_initial, Var_Zt_initial,
                            ESS_initial, 1.0, 0.0, self.current_mu_price_target, 0.0, 0.0, 0.0,
                            initial_xt_quantiles, initial_zt_quantiles, False, order_book_depth_data, delta_skew_value,
                            initial_call=True)
        print(f"Particle filter X_t initialized at {current_ts} with price {price}, log_price {x0}.")

    def update_estimate(self, P_obs: float, lam_t: float, vol: float, ts: datetime, best_bid_price: float, best_ask_price: float, order_book_depth_data: dict, delta_skew_value: float):
        logY_obs = np.log(P_obs)

        if self.last_timestamp is None:
            # Called from MarketMakingStrategy which has access to best_bid_price, best_ask_price
            # Pass along order_book_depth_data and delta_skew_value
            self.initialize_filter_xt(P_obs, ts, best_bid_price, best_ask_price, order_book_depth_data, delta_skew_value)
            # _store_history is now called by initialize_filter_xt, so no need to call it here.
            return

        dt = max((ts - self.last_timestamp).total_seconds(), 1e-6)
        if dt <= 1e-6 and ts == self.last_timestamp: dt = 1e-6
        elif dt <= 0:
            print(f"Warning: dt <= 0 ({dt}s). ts: {ts}, last_ts: {self.last_timestamp}. Using small positive dt.")
            dt = 1e-6

        X_prev, Z_prev = self.particles[:,0].copy(), self.particles[:,1].copy()

        # --- GPF Weight Update: Calculate f(Y_ti | X_{ti-1}, Z_{ti-1}) ---
        # This uses the *previous* state of particles (X_prev, Z_prev)
        # 1. Predict mean and variance of Z_t given Z_prev
        mean_Z_pred = Z_prev + self.kappa_vol * (self.theta_vol_val - Z_prev) * dt
        var_Z_pred = (self.sigma_vol_val**2) * dt 
        # For the predictive likelihood, we need E[exp(Z_t)] and potentially Var[exp(Z_t)]
        # If Z_t ~ N(mu_z, sigma_z^2), then exp(Z_t) is log-normal.
        # E[exp(Z_t)] = exp(mu_z + sigma_z^2 / 2)
        expected_curr_vol_pred = np.exp(mean_Z_pred + var_Z_pred / 2.0) # E[e^Z_t | Z_{t-1}]

        # 2. Predict mean and variance of X_t given X_prev and Z_prev (via predicted Z_t stats)
        if self.current_mu_price_target is None: self.current_mu_price_target = logY_obs # Should be initialized
        else: self.current_mu_price_target = self.current_mu_price_target * 0.999 + logY_obs * 0.001
        
        mean_X_pred = X_prev + self.kappa_price * (self.current_mu_price_target - X_prev) * dt
        # Variance of X_t due to its dynamics, using E[e^Z_t | Z_{t-1}] for diffusion term
        var_X_pred = (expected_curr_vol_pred**2) * dt # Var[ integral(e^Z_s dW_s) ]
        var_X_pred = np.maximum(var_X_pred, 1e-12)

        # 3. Calculate mean and variance of the predictive distribution for Y_t
        # Y_t = X_t + lam_t * exp(Z_t) * noise_epsilon
        # E[Y_t | X_prev, Z_prev] = E[X_t | X_prev, Z_prev] = mean_X_pred
        # Var[Y_t | X_prev, Z_prev] = Var[X_t | X_prev, Z_prev] + E[(lam_t * exp(Z_t))^2 | Z_prev]
        # Approx: Var[X_t | X_prev, Z_prev] + (lam_t * E[exp(Z_t) | Z_prev])^2
        # These predictive moments for Y_t are conditioned on X_{t-1} and Z_{t-1} (through X_prev, Z_prev and their propagated estimates).
        predictive_Y_mean = mean_X_pred
        observation_noise_var_pred = (lam_t * expected_curr_vol_pred)**2
        predictive_Y_var = var_X_pred + observation_noise_var_pred
        predictive_Y_var = np.maximum(predictive_Y_var, 1e-12) # Ensure positive variance

        # Calculate the one-step-ahead predictive likelihood for each particle: f(logY_obs | X_prev^(j), Z_prev^(j)).
        # This is the core of the GPF weighting: how likely is the current observation logY_obs
        # given the particle's state at t-1 (X_prev, Z_prev).
        # --- Start of Gaussian Mixture Model for Observation Noise Likelihood ---
        w1 = self.mixture_weight_normal
        w2 = 1.0 - w1
        
        # var_X_pred is already calculated: variance from the process model for X_t
        # expected_curr_vol_pred is already calculated: E[e^Z_t | Z_{t-1}]
        
        # Variance of observation noise for the 'normal' regime
        var_obs_normal = (lam_t * expected_curr_vol_pred)**2
        # Variance of observation noise for the 'jump' regime
        var_obs_jump = (lam_t * expected_curr_vol_pred * self.mixture_jump_factor)**2
        
        # Total predictive variance for Y_obs under normal regime
        predictive_Y_var_normal = var_X_pred + var_obs_normal # var_X_pred is var_X_pred_val from instructions
        # Total predictive variance for Y_obs under jump regime
        predictive_Y_var_jump = var_X_pred + var_obs_jump   # var_X_pred is var_X_pred_val from instructions
        
        likelihood_normal = norm.pdf(logY_obs, loc=predictive_Y_mean, scale=np.sqrt(np.maximum(predictive_Y_var_normal, 1e-12)))
        likelihood_jump = norm.pdf(logY_obs, loc=predictive_Y_mean, scale=np.sqrt(np.maximum(predictive_Y_var_jump, 1e-12)))
        
        predictive_likelihoods = w1 * likelihood_normal + w2 * likelihood_jump
        # --- End of Gaussian Mixture Model ---
        
        # Calculate average likelihood components using weights *before* current observation's likelihoods were applied
        # (i.e., self.weights at this point represent w_{t-1})
        avg_likelihood_normal = np.average(likelihood_normal, weights=self.weights)
        avg_likelihood_jump = np.average(likelihood_jump, weights=self.weights)
        avg_total_predictive_likelihoods = np.average(predictive_likelihoods, weights=self.weights)

        # GPF Weighting Step: Update weights by multiplying with the predictive likelihoods.
        self.weights *= predictive_likelihoods
        self.weights += 1e-300 # Add a small constant to prevent weights from becoming exactly zero.
        
        current_sum_weights = np.sum(self.weights)
        if current_sum_weights < 1e-150:
            print(f"Warning: Sum of weights {current_sum_weights} very small after predictive likelihood. Re-initializing.")
            self.weights[:] = 1.0 / self.N
        else:
            self.weights /= current_sum_weights
        # --- End of GPF Weight Update ---


        # Resampling (Based on newly computed GPF weights)
        current_ess = 1.0 / np.sum(self.weights**2) 
        resampled_this_step = False # Initialize flag
        if current_ess < self.N / 2.0:
            try:
                indices = np.random.choice(self.N, self.N, p=self.weights)
                X_prev = X_prev[indices] # Resample X_prev used for Z and X proposal
                Z_prev = Z_prev[indices] # Resample Z_prev used for Z and X proposal
                self.weights[:] = 1.0 / self.N
                resampled_this_step = True # Set flag if resampling occurred
            except ValueError as e:
                print(f"Error during resampling: {e}. Weights: {self.weights}. Re-initializing.")
                self.weights[:] = 1.0 / self.N
                # resampled_this_step remains False if error
        
        # Now X_prev and Z_prev are the resampled states from t-1.
        # Now propose new states X_t, Z_t for these resampled particles.

        # 1. Propose Z_t (Log-Volatility): Standard Ornstein-Uhlenbeck (OU) process propagation.
        # This step evolves the log-volatility Z_t based on its previous state Z_prev (resampled)
        # and the OU dynamics (mean reversion to theta_vol_val, volatility sigma_vol_val).
        # This proposal for Z_t is NOT directly guided by the current observation logY_obs.
        dW_vol = np.random.normal(0, np.sqrt(dt), self.N) # New random numbers
        Z_proposed = np.clip(
            Z_prev + self.kappa_vol * (self.theta_vol_val - Z_prev) * dt + self.sigma_vol_val * dW_vol,
            self.MIN_Z_VALUE, self.MAX_Z_VALUE
        )
        self.particles[:,1] = Z_proposed
        curr_vol_particles_proposed = np.exp(Z_proposed) # exp(Z_t_proposed^(j))

        # 2. Propose X_t (Log-Price): Guided by the current observation logY_obs.
        # The proposal distribution for X_t aims to sample particles that are consistent
        # with both the OU dynamics of X_t and the observed logY_obs.
        # This is a key aspect of the GPF: using the observation to guide the particle proposal.
        mu_X_dyn_pred_for_proposal = X_prev + self.kappa_price * (self.current_mu_price_target - X_prev) * dt
        sigma_X_dyn_sq_for_proposal = (curr_vol_particles_proposed**2) * dt
        
        sigma_Y_sq_obs = (lam_t * curr_vol_particles_proposed)**2
        sigma_Y_sq_obs = np.maximum(sigma_Y_sq_obs, 1e-12)
        sigma_X_dyn_sq_for_proposal = np.maximum(sigma_X_dyn_sq_for_proposal, 1e-12)

        # Optimal proposal for X_t (Gaussian case) combines dynamics and observation:
        # mean_prop = var_prop * (mean_dyn / var_dyn + obs / var_obs_noise)
        # var_prop = 1 / (1 / var_dyn + 1 / var_obs_noise)
        optimal_X_prop_var = (sigma_Y_sq_obs * sigma_X_dyn_sq_for_proposal) / (sigma_Y_sq_obs + sigma_X_dyn_sq_for_proposal)
        optimal_X_prop_mean = optimal_X_prop_var * (mu_X_dyn_pred_for_proposal / sigma_X_dyn_sq_for_proposal + logY_obs / sigma_Y_sq_obs)
        
        # Sample new X_t particles from this optimal, guided proposal distribution.
        self.particles[:,0] = np.random.normal(optimal_X_prop_mean, np.sqrt(np.maximum(optimal_X_prop_var, 1e-12))) # Ensure var positive for sqrt

        # Calculate current E_X, Var_X, E_Z, Var_Z before updating last_timestamp and storing history
        # Ensure weights are normalized if they are not guaranteed to be after resampling
        # If self.weights is already normalized (sums to 1) after resampling, this explicit normalization isn't strictly needed.
        # However, it's safer to ensure it.
        if abs(np.sum(self.weights) - 1.0) > 1e-9 : # Check if not already normalized
            current_normalized_weights = self.weights / np.sum(self.weights)
        else:
            current_normalized_weights = self.weights

        E_Xt_current = np.average(self.particles[:,0], weights=current_normalized_weights)
        Var_Xt_current = np.average((self.particles[:,0] - E_Xt_current)**2, weights=current_normalized_weights)
        E_Zt_current = np.average(self.particles[:,1], weights=current_normalized_weights)
        Var_Zt_current = np.average((self.particles[:,1] - E_Zt_current)**2, weights=current_normalized_weights)

        # Calculate quantiles for Xt and Zt
        xt_quantiles = {q: np.percentile(self.particles[:,0], q) for q in self.quantile_levels}
        zt_quantiles = {q: np.percentile(self.particles[:,1], q) for q in self.quantile_levels}

        self.last_timestamp = ts
        self._store_history(P_obs, lam_t, vol, ts, best_bid_price, best_ask_price,
                            E_Xt_current, Var_Xt_current, E_Zt_current, Var_Zt_current,
                            current_ess, current_sum_weights, dt, self.current_mu_price_target,
                            avg_likelihood_normal, avg_likelihood_jump, avg_total_predictive_likelihoods,
                            xt_quantiles, zt_quantiles, resampled_this_step, order_book_depth_data, delta_skew_value,
                            initial_call=False)

    def _store_history(self, P_obs, lam_t, vol, ts, best_bid_price, best_ask_price,
                       E_Xt, Var_Xt, E_Zt, Var_Zt, ess, current_sum_weights, dt, current_mu_price_target,
                       avg_likelihood_normal, avg_likelihood_jump, avg_total_predictive_likelihoods,
                       xt_quantiles, zt_quantiles, resampled_this_step, order_book_depth_data, delta_skew_value, # New params
                       initial_call=False):
        log_entry = {
            "timestamp": ts,
            "best_bid_price": best_bid_price,
            "best_ask_price": best_ask_price,
            "last_traded_price": P_obs,
            "last_traded_volume": vol,
            "calculated_lam_t": lam_t,
            "E_Xt": E_Xt,
            "Var_Xt": Var_Xt,
            "E_Zt": E_Zt,
            "Var_Zt": Var_Zt,
            "ESS": ess,
            "sum_weights_before_norm": current_sum_weights,
            "calculated_dt": dt,
            "current_mu_price_target": current_mu_price_target,
            "avg_likelihood_normal": avg_likelihood_normal,
            "avg_likelihood_jump": avg_likelihood_jump,
            "avg_total_predictive_likelihoods": avg_total_predictive_likelihoods,
            "resampled_this_step": resampled_this_step,
            "delta_skew": delta_skew_value
        }

        # Add quantiles to log_entry
        for q_level in self.quantile_levels:
            log_entry[f"Xt_p{q_level}"] = xt_quantiles.get(q_level, np.nan)
            log_entry[f"Zt_p{q_level}"] = zt_quantiles.get(q_level, np.nan)

        # Add order book depth data to log_entry
        for i in range(3): # Top 3 levels
            # Bids
            try:
                bid_price, bid_qty = order_book_depth_data.get('bids', [])[i]
            except IndexError:
                bid_price, bid_qty = np.nan, np.nan
            log_entry[f"bid_price_l{i+1}"] = bid_price
            log_entry[f"bid_qty_l{i+1}"] = bid_qty
            # Asks
            try:
                ask_price, ask_qty = order_book_depth_data.get('asks', [])[i]
            except IndexError:
                ask_price, ask_qty = np.nan, np.nan
            log_entry[f"ask_price_l{i+1}"] = ask_price
            log_entry[f"ask_qty_l{i+1}"] = ask_qty

        self.log_data_history.append(log_entry)
        
        self.observed_prices_history.append(P_obs)
        self.estimated_xt_history.append(E_Xt)
        self.estimated_zt_history.append(E_Zt)
        self.lambda_t_history.append(lam_t)
        self.volume_history.append(vol)
        self.timestamps_history.append(ts)


import numpy as np
from scipy.stats import norm
from decimal import Decimal, ROUND_HALF_UP # For precise price rounding if needed, though numpy used here primarily

def calculate_optimal_bid_ask_quantities_utility( 
    estimated_true_log_price_mean: float | None, # E[Xt|Gt]
    particles_xt: np.ndarray,                  # Current Xt particles (log-prices)
    particles_zt: np.ndarray,                  # Current Zt particles (log-volatilities)
    particle_weights: np.ndarray,              # Current particle weights
    current_lambda_t: float | None,            # Most recent Lambda_t value (from collector)
    alpha_risk: float,                         # Risk aversion parameter
    candidate_quantities: list[float],         # List of candidate qb/qa values, e.g., [0.1, 0.5, 1.0]
    max_spread_bps: float,                     # Max spread to search in BPS
    n_spread_steps: int,                       # Number of spread values to test
    tick_size: float,                          # Tick size for rounding bid/ask
    min_spread_abs_ticks: int,                 # Min spread in ticks
    delta_skew: float                          # Inventory-based skew amount
    ) -> tuple[float | None, float | None, float | None, float | None, float]:

    if estimated_true_log_price_mean is None or not particles_xt.size or \
       current_lambda_t is None or not candidate_quantities:
        return None, None, None, None, -np.inf # Not enough data or no quantities to test

    estimated_true_price = np.exp(estimated_true_log_price_mean)
    quoting_mid_price = estimated_true_price + delta_skew # Apply inventory skew

    best_b: float | None = None
    best_a: float | None = None
    best_qb: float | None = None
    best_qa: float | None = None
    max_expected_utility: float = -np.inf

    min_abs_spread = float(min_spread_abs_ticks) * tick_size
    max_abs_spread = (max_spread_bps / 10000.0) * estimated_true_price

    if max_abs_spread < min_abs_spread: # Ensure max_spread is at least min_spread
        if min_abs_spread == 0 and tick_size > 0: # If min_abs_spread is 0, ensure at least one tick
             max_abs_spread = min_abs_spread + tick_size
        elif min_abs_spread > 0:
             max_abs_spread = min_abs_spread # If max is less, cap it at min
        # if max_abs_spread becomes 0 and min_abs_spread is also 0, linspace might fail.
        # Ensure max_abs_spread is always > 0 if tick_size > 0
        if max_abs_spread <= 0 and tick_size > 0:
            max_abs_spread = tick_size


    if min_abs_spread == max_abs_spread: # If only one spread value to test
        if n_spread_steps > 1 and min_abs_spread > 0: # Avoids empty linspace if min=max=0
             candidate_spreads = np.array([min_abs_spread])
        elif min_abs_spread == 0 and tick_size > 0 : # If only zero spread is allowed, test one tick
             candidate_spreads = np.array([tick_size])
        elif min_abs_spread == 0 and tick_size == 0: # Unlikely, means continuous pricing
             candidate_spreads = np.array([0.0])
        else: # Default to the single value
             candidate_spreads = np.array([min_abs_spread])
    elif n_spread_steps <=1 :
        candidate_spreads = np.array([min_abs_spread]) # If n_steps is 1, just test min spread
    else:
        candidate_spreads = np.linspace(min_abs_spread, max_abs_spread, n_spread_steps)


    # Utility function: U(w) = (1 - e^(-alpha*w)) / alpha
    if abs(alpha_risk) < 1e-9: # Effectively risk-neutral
        utility_func = lambda w: w
    else:
        utility_func = lambda w: (1.0 - np.exp(-alpha_risk * w)) / alpha_risk

    # Pre-calculate common terms involving particles
    true_price_particles = np.exp(particles_xt) # Actual prices from log-price particles
    # Λs * e^Zs (from paper notation)
    # current_lambda_t is Λs, np.exp(particles_zt) is e^Zs
    # This term represents the standard deviation of the observation noise Y - X = Lambda*exp(Z)*epsilon
    observation_noise_std_dev_particles = current_lambda_t * np.exp(particles_zt)
    observation_noise_std_dev_particles = np.maximum(observation_noise_std_dev_particles, 1e-9) # Avoid division by zero

    for s_total in candidate_spreads:
        # Ensure spread is at least somewhat positive (e.g. half a tick if tick_size > 0)
        # or allow zero spread if tick_size is 0 (continuous market)
        if tick_size > 0 and s_total < tick_size / 2.0:
            if s_total < 1e-9 : # if spread is effectively zero, skip if we must have some spread
                 if min_abs_spread > 1e-9: continue # skip if min spread should be positive
            # else, it's a very small positive spread, let it proceed for now, rounding will handle it

        # Center candidate spread around the (potentially skewed) quoting_mid_price
        b_candidate_f = quoting_mid_price - s_total / 2.0
        a_candidate_f = quoting_mid_price + s_total / 2.0

        # Round to tick size
        if tick_size > 0:
            b_candidate = round(b_candidate_f / tick_size) * tick_size
            a_candidate = round(a_candidate_f / tick_size) * tick_size
        else: # Continuous market, no rounding
            b_candidate = b_candidate_f
            a_candidate = a_candidate_f

        # Ensure valid spread after rounding (b < a)
        if b_candidate >= a_candidate:
            if tick_size > 0 and a_candidate > b_candidate - tick_size + 1e-9 : # if they are equal or ask is lower
                 # Attempt to fix: if they became equal due to rounding, nudge bid down by one tick
                 if a_candidate > tick_size: # ensure bid doesn't go negative if ask is small
                      b_candidate = a_candidate - tick_size
                 else: # cannot form a valid positive spread if ask is too small
                      continue
            elif tick_size == 0 and a_candidate <= b_candidate + 1e-9: # for continuous, ensure a > b
                 continue # skip if ask is not strictly greater than bid
            else: # if a_candidate < b_candidate (crossed) or other invalid state
                 continue

        # If after fixing, still b_candidate >= a_candidate, skip
        if b_candidate >= a_candidate - 1e-9: # Use a small epsilon for float comparison
            continue

        # Convert to log prices for CDF calculation (once per b,a pair)
        try:
            log_b_candidate = np.log(b_candidate) if b_candidate > 0 else -np.inf
            log_a_candidate = np.log(a_candidate) if a_candidate > 0 else -np.inf
        except FloatingPointError: # log(0) or log(negative)
            continue # Invalid prices, skip this spread

        # Per-particle Z-scores for Y being at b_candidate and a_candidate
        # Z_score = (log_P_observed - particle_xt) / observation_noise_std_dev_for_that_particle
        z_scores_for_y_at_b = (log_b_candidate - particles_xt) / observation_noise_std_dev_particles
        z_scores_for_y_at_a = (log_a_candidate - particles_xt) / observation_noise_std_dev_particles

        # Per-particle probabilities of different scenarios for Y
        # P(Y < b_candidate | particle_xt, particle_zt)
        prob_y_lt_b_particles = norm.cdf(z_scores_for_y_at_b)
        # P(Y > a_candidate | particle_xt, particle_zt)
        prob_y_gt_a_particles = 1.0 - norm.cdf(z_scores_for_y_at_a)
        # P(b_candidate <= Y <= a_candidate | particle_xt, particle_zt)
        prob_y_between_ba_particles = norm.cdf(z_scores_for_y_at_a) - norm.cdf(z_scores_for_y_at_b)
        prob_y_between_ba_particles = np.maximum(prob_y_between_ba_particles, 0.0) # Clamp due to potential numerical precision issues

        # Loop over candidate quantities
        for q_b_cand_f in candidate_quantities:
            for q_a_cand_f in candidate_quantities:
                # Assuming q_b and q_a are chosen from the same set of candidates.
                # You could have separate candidate_quantities_bid and _ask lists if needed.
                q_b_cand = float(q_b_cand_f) # ensure float
                q_a_cand = float(q_a_cand_f)

                # PnL if bid hit (we buy at b_candidate, true value is true_price_particles)
                # Assuming incoming Volume_s is large enough to fill our q_b_cand
                pnl_if_bid_hit = q_b_cand * (true_price_particles - b_candidate)
                # PnL if ask lifted (we sell at a_candidate, true value is true_price_particles)
                pnl_if_ask_lifted = q_a_cand * (a_candidate - true_price_particles)
                # PnL if no trade = 0.0

                # Calculate utility for each PnL scenario
                utility_val_if_bid_hit = utility_func(pnl_if_bid_hit)
                utility_val_if_ask_lifted = utility_func(pnl_if_ask_lifted)
                utility_val_if_no_trade = utility_func(0.0) # This is U(0) = 0

                # Expected utility per particle: sum of (utility_scenario * prob_scenario_particle)
                expected_utility_per_particle = (
                    utility_val_if_bid_hit    * prob_y_lt_b_particles +
                    utility_val_if_ask_lifted * prob_y_gt_a_particles +
                    utility_val_if_no_trade   * prob_y_between_ba_particles
                )

                # Overall expected utility: weighted average of per-particle expected utilities
                current_total_expected_utility = np.sum(expected_utility_per_particle * particle_weights)

                if current_total_expected_utility > max_expected_utility:
                    max_expected_utility = current_total_expected_utility
                    best_b = b_candidate
                    best_a = a_candidate
                    best_qb = q_b_cand
                    best_qa = q_a_cand

    return best_b, best_a, best_qb, best_qa, max_expected_utility

from .inventory import InventoryManager
from .execution import OrderExecution

from decimal import Decimal, ROUND_HALF_UP # Ensure Decimal is imported
import time # For updating timestamps of active orders if needed (though placement time is already stored)
from datetime import datetime, timezone 
import numpy as np


class MarketMakingStrategy:
    def __init__(self, exchange, symbol, config, inventory_manager, order_execution, **kwargs):
        self.exchange = exchange
        self.symbol = symbol
        self.config = config
        self.inventory_manager = inventory_manager
        self.order_execution = order_execution
        self.risk_manager = kwargs.get("risk_manager")
        self.pf_filter = ParticleFilterOUExpVolGPFWeights(
            self.config.N_PARTICLES, self.config.OU_MU_PRICE_TARGET_INITIAL, self.config.OU_KAPPA_PRICE,
            self.config.OU_KAPPA_VOL, self.config.OU_THETA_VOL, self.config.OU_SIGMA_VOL,
            self.config.OU_RHO_CORR, self.config.MAX_DATA_POINTS, self.config.PF_MIXTURE_WEIGHT_NORMAL,
            self.config.PF_MIXTURE_JUMP_FACTOR
        )
        self.optimal_bid, self.optimal_ask, self.max_utility = None, None, -np.inf
        self.optimal_qb, self.optimal_qa = None, None
        self.order_tif = getattr(self.config, "ORDER_TIF", "GTX")
        self.order_post_only = getattr(self.config, "ORDER_POST_ONLY", True)
        self.price_tolerance_ticks = getattr(self.config, "PRICE_TOLERANCE_TICKS", Decimal("0.5"))

    async def process_orderbook_update(self, *args, **kwargs):
        _start_dec_ts = time.perf_counter()
        try:
            risk_blocked = self.risk_manager and not self.risk_manager.execution_permitted()
            if risk_blocked and self.order_execution._get_current_open_order_count() > 0:
                await self.order_execution.cancel_all_strategy_orders_async(self.symbol)

            bids, asks = self.exchange.current_bids, self.exchange.current_asks
            if not (bids and asks):
                self.last_decision_latency = time.perf_counter() - _start_dec_ts
                return

            b_px, b_q = bids[0]
            a_px, a_q = asks[0]
            mid = (b_px + a_px) / 2.0
            vol = b_q + a_q # Total volume at top level
            
            # Ensure lambda calculation is robust
            lambda_volume_sensitivity = getattr(self.config, "LAMBDA_VOLUME_SENSITIVITY", 1.0) # Provide a default
            lambda_base = getattr(self.config, "LAMBDA_BASE", 0.001) # Provide a default
            lam = max(lambda_base + 1.0 / (lambda_volume_sensitivity * max(vol, 1e-9)), 1e-7)
            now = datetime.now(timezone.utc)

            # Update particle filter

            # Prepare order_book_depth_data
            order_book_depth_data = {'bids': [], 'asks': []}
            for i in range(min(3, len(bids))):
                order_book_depth_data['bids'].append((bids[i][0], bids[i][1]))
            for i in range(min(3, len(asks))):
                order_book_depth_data['asks'].append((asks[i][0], asks[i][1]))

            await self.inventory_manager.update_position_async(self.symbol)
            current_inventory_for_pf = self.inventory_manager.get_position()
            delta_skew_for_pf = -current_inventory_for_pf * self.config.INVENTORY_SKEW_SENSITIVITY
            
            loop = asyncio.get_running_loop()
            if self.pf_filter.current_mu_price_target is None:
                await loop.run_in_executor(
                    None, self.pf_filter.initialize_filter_xt, mid, now, b_px, a_px, order_book_depth_data, delta_skew_for_pf
                )
            else:
                await loop.run_in_executor(
                    None, self.pf_filter.update_estimate, mid, lam, vol, now, b_px, a_px, order_book_depth_data, delta_skew_for_pf
                )

            current_est_log_price_xt_mean = None
            if self.pf_filter.particles[:, 0].size > 0 and self.pf_filter.weights.size > 0:
                current_est_log_price_xt_mean = np.average(self.pf_filter.particles[:, 0], weights=self.pf_filter.weights)
            else:
                current_est_log_price_xt_mean = None # Ensure it's None if not calculated

            # --- Data Preparation for Pruning and Order Cap ---
            current_pf_fair_price = None
            if current_est_log_price_xt_mean is not None:
                try:
                    current_pf_fair_price = np.exp(current_est_log_price_xt_mean)
                except Exception as e:
                    print(f"[{datetime.now(timezone.utc)}] Error calculating current_pf_fair_price: {e}")
                    current_pf_fair_price = None # Explicitly set to None on error

            current_inventory_for_pruning = current_inventory_for_pf
            current_processing_timestamp = time.time() # Consistent timestamp for this cycle's pruning

            # --- Call prune_stale_orders ---
            if current_pf_fair_price is not None and current_pf_fair_price > 0:
                await self.prune_stale_orders_async(current_pf_fair_price, current_inventory_for_pruning, current_processing_timestamp)
            else:
                print(f"[{datetime.now(timezone.utc)}] Skipping prune_stale_orders due to invalid/missing fair price.")

            # --- Optimal Spread Calculation and Core Quoting Logic ---
            optimal_b_float, optimal_a_float, optimal_qb_float, optimal_qa_float, max_util_val = None, None, None, None, -np.inf

            if self.pf_filter.timestamps_history and current_est_log_price_xt_mean is not None and self.pf_filter.lambda_t_history:
                current_lambda_t_for_spread = self.pf_filter.lambda_t_history[-1]
                await self.inventory_manager.update_position_async(self.symbol)
                current_inventory_for_spread_calc = self.inventory_manager.get_position()
                delta_skew_for_spread_calc = -current_inventory_for_spread_calc * self.config.INVENTORY_SKEW_SENSITIVITY

                print(f"[{datetime.now(timezone.utc)}] Inventory for spread calc: {current_inventory_for_spread_calc}, Delta Skew: {delta_skew_for_spread_calc} for {self.symbol}")

                loop = asyncio.get_running_loop()
                _optimal_b, _optimal_a, _optimal_qb, _optimal_qa, _max_util = await loop.run_in_executor(
                    None, # Use the default thread pool
                    calculate_optimal_bid_ask_quantities_utility,
                    current_est_log_price_xt_mean,
                    self.pf_filter.particles[:, 0],
                    self.pf_filter.particles[:, 1],
                    self.pf_filter.weights,
                    current_lambda_t_for_spread,
                    self.config.ALPHA_RISK_AVERSION,
                    getattr(self.config, "CANDIDATE_QUANTITIES", [self.config.OPTIMAL_SPREAD_QB_QA]),
                    self.config.OPTIMAL_SPREAD_MAX_BPS,
                    self.config.OPTIMAL_SPREAD_N_STEPS,
                    self.config.TICK_SIZE_FOR_SPREAD_SEARCH,
                    self.config.MIN_SPREAD_ABS_TICKS,
                    delta_skew_for_spread_calc
                )
                optimal_b_float = _optimal_b
                optimal_a_float = _optimal_a
                # Store these on self for logging and potential Dash use
                self.optimal_qb = _optimal_qb if _optimal_qb is not None else self.config.OPTIMAL_SPREAD_QB_QA
                self.optimal_qa = _optimal_qa if _optimal_qa is not None else self.config.OPTIMAL_SPREAD_QB_QA
                optimal_qb_float = self.optimal_qb # Use the stored value
                optimal_qa_float = self.optimal_qa # Use the stored value
                max_util_val = _max_util
                
                self.optimal_bid = optimal_b_float # Store the float version for reference if needed
                self.optimal_ask = optimal_a_float
                self.max_utility = max_util_val
            else:
                print(f"[{now}] Not enough data to calculate optimal spread for {self.symbol}. Cancelling strategy orders.")
                cancel_all_response = await self.order_execution.cancel_all_strategy_orders_async(self.symbol)
                if self.pf_filter.log_data_history:
                    try:
                        await self.inventory_manager.update_position_async(self.symbol)
                        current_inventory_after_cancel = self.inventory_manager.get_position()
                        latest_log_entry = self.pf_filter.log_data_history[-1]
                        latest_log_entry["optimal_bid_price"] = self.optimal_bid
                        latest_log_entry["optimal_ask_price"] = self.optimal_ask
                        latest_log_entry["optimal_bid_quantity"] = self.optimal_qb
                        latest_log_entry["optimal_ask_quantity"] = self.optimal_qa
                        latest_log_entry["calculated_max_expected_utility"] = self.max_utility
                        latest_log_entry["current_inventory_position"] = current_inventory_after_cancel
                        latest_log_entry["order_action_type_cancel_all"] = "CANCEL_ALL_ORDERS_NO_DATA"
                        latest_log_entry["order_action_params_cancel_all"] = {"symbol": self.symbol, "reason": "Not enough data for spread calc"}
                        latest_log_entry["order_action_response_cancel_all"] = cancel_all_response
                    except Exception as e:
                        print(f"[{datetime.now(timezone.utc)}] Error updating log entry after spread calc failure for {self.symbol}: {e}")
                self.last_decision_latency = time.perf_counter() - _start_dec_ts
                return

            # --- Intelligent Order Placement Logic ---
            if optimal_b_float is not None and optimal_a_float is not None:
                # ENSURE QUOTES ARE NOT CROSSING:
                # Get the live L1 book prices for comparison
                live_best_bid, _ = self.exchange.current_bids[0]
                live_best_ask, _ = self.exchange.current_asks[0]
                
                safe_bid_price = optimal_b_float
                safe_ask_price = optimal_a_float
                
                # Check if our aggressive bid would cross the live ask
                if safe_bid_price >= live_best_ask:
                    new_safe_bid = live_best_ask - self.config.TICK_SIZE_FOR_SPREAD_SEARCH
                    print(f"[{now}] DO_NOT_CROSS: Optimal bid {safe_bid_price:.4f} crosses live ask {live_best_ask:.4f}. Adjusting to {new_safe_bid:.4f}.")
                    safe_bid_price = new_safe_bid

                # Check if our aggressive ask would cross the live bid
                if safe_ask_price <= live_best_bid:
                    new_safe_ask = live_best_bid + self.config.TICK_SIZE_FOR_SPREAD_SEARCH
                    print(f"[{now}] DO_NOT_CROSS: Optimal ask {safe_ask_price:.4f} crosses live bid {live_best_bid:.4f}. Adjusting to {new_safe_ask:.4f}.")
                    safe_ask_price = new_safe_ask
                    
                # If after adjustment, the spread is invalid (crossed), we must not quote.
                if safe_bid_price >= safe_ask_price:
                    print(f"[{now}] DO_NOT_CROSS: Spread is invalid after safety adjustment ({safe_bid_price:.4f} >= {safe_ask_price:.4f}). Pulling all quotes.")
                    await self.order_execution.cancel_all_strategy_orders_async(self.symbol)
                    return # Exit the logic for this cycle
                
                # Ensure prices are Decimals for precise comparison
                try:
                    desired_bid_price = Decimal(str(safe_bid_price)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
                    desired_ask_price = Decimal(str(safe_ask_price)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
                    desired_bid_quantity = Decimal(str(optimal_qb_float))
                    desired_ask_quantity = Decimal(str(optimal_qa_float))
                    
                except Exception as e:
                    print(f"[{now}] Error converting optimal prices/qty to Decimal for {self.symbol}: {optimal_b_float}, {optimal_a_float}, {optimal_qb_float}, {optimal_qa_float}. Error: {e}")
                    await self.order_execution.cancel_all_strategy_orders_async(self.symbol)
                    return

                tick_size_decimal = Decimal(str(self.config.TICK_SIZE_FOR_SPREAD_SEARCH))
                price_tolerance = tick_size_decimal * Decimal(str(self.config.PRICE_TOLERANCE_TICKS))

                # --- Manage BUY Side ---
                active_buy_orders_list = self.order_execution.active_limit_orders_map.get(self.symbol, {}).get("BUY", [])
                active_buy_order = active_buy_orders_list[0] if active_buy_orders_list else None
                needs_new_buy_order = True

                if active_buy_order:
                    active_buy_price = Decimal(str(active_buy_order.price))
                    active_buy_quantity = Decimal(str(active_buy_order.qty))
                    if abs(active_buy_price - desired_bid_price) <= price_tolerance and \
                       active_buy_quantity == desired_bid_quantity:
                        needs_new_buy_order = False
                    else:
                        print(f"[{now}] Active BUY for {self.symbol} is STALE. Cancelling.")
                        cancel_response_buy = await self.order_execution.cancel_tracked_order_async(self.symbol, "BUY", specific_cid_to_match=active_buy_order.cid)
                        if self.pf_filter.log_data_history:
                            latest_log_entry = self.pf_filter.log_data_history[-1]
                            latest_log_entry["order_action_type_cancel_buy"] = "CANCEL_BUY_ORDER_STALE"
                            latest_log_entry["order_action_response_cancel_buy"] = cancel_response_buy

                await self.order_execution.cleanup_expired_and_excess_async()
                pair_id = uuid.uuid4().hex[:12]          # fresh ID for this bid/ask pair
                
                if needs_new_buy_order and desired_bid_quantity > 0 and not self.risk_manager.is_bid_blocked():
                    print(f"[{now}] Placing new BUY for {self.symbol} @{desired_bid_price} Q:{desired_bid_quantity}")
                    order_response_buy = None
                    try:
                        order_response_buy = await self.order_execution.place_order_async(
                            symbol=self.symbol, side="BUY", order_type="LIMIT",
                            quantity=float(desired_bid_quantity), price=float(desired_bid_price),
                            time_in_force=self.order_tif, post_only=self.order_post_only, pair_id=pair_id
                        )
                    except Exception as e:
                        print(f"[{now}] Error placing new BUY order for {self.symbol}: {e}")
                        order_response_buy = {"error": str(e)}

                    if self.pf_filter.log_data_history:
                        latest_log_entry = self.pf_filter.log_data_history[-1]
                        latest_log_entry["order_action_type_buy"] = "PLACE_BUY_ORDER"
                        latest_log_entry["order_action_params_buy"] = {"symbol": self.symbol, "side": "BUY", "quantity": float(desired_bid_quantity), "price": float(desired_bid_price)}
                        latest_log_entry["order_action_response_buy"] = order_response_buy

                # --- Manage SELL Side ---
                active_sell_orders_list = self.order_execution.active_limit_orders_map.get(self.symbol, {}).get("SELL", [])
                active_sell_order = active_sell_orders_list[0] if active_sell_orders_list else None
                needs_new_sell_order = True

                if active_sell_order:
                    active_sell_price = Decimal(str(active_sell_order.price))
                    active_sell_quantity = Decimal(str(active_sell_order.qty))
                    if abs(active_sell_price - desired_ask_price) <= price_tolerance and \
                       active_sell_quantity == desired_ask_quantity:
                        needs_new_sell_order = False
                    else:
                        print(f"[{now}] Active SELL for {self.symbol} is STALE. Desired P:{desired_ask_price} Q:{desired_ask_quantity}, Active P:{active_sell_price} Q:{active_sell_quantity}. Cancelling.")
                        # cancel_response_sell = self.order_execution.cancel_tracked_order(self.symbol, "SELL", specific_cid_to_match=active_sell_order.cid)
                        cancel_response_sell = await self.order_execution.cancel_tracked_order_async(self.symbol, "SELL", specific_cid_to_match=active_sell_order.cid)
                        if self.pf_filter.log_data_history:
                            try:
                                latest_log_entry = self.pf_filter.log_data_history[-1]
                                latest_log_entry["order_action_type_cancel_sell"] = "CANCEL_SELL_ORDER_STALE"
                                latest_log_entry["order_action_params_cancel_sell"] = {"symbol": self.symbol, "side": "SELL", "reason": "Stale"}
                                latest_log_entry["order_action_response_cancel_sell"] = cancel_response_sell
                            except Exception as e:
                                print(f"[{datetime.now(timezone.utc)}] Error logging cancel SELL order for {self.symbol}: {e}")

                if needs_new_sell_order and desired_ask_quantity > 0 and not self.risk_manager.is_ask_blocked():
                    print(f"[{now}] Placing new SELL for {self.symbol} @{desired_ask_price} Q:{desired_ask_quantity}")
                    order_response_sell = None
                    try:
                        order_response_sell = await self.order_execution.place_order_async(
                            symbol=self.symbol, side="SELL", order_type="LIMIT",
                            quantity=float(desired_ask_quantity), price=float(desired_ask_price),
                            time_in_force=self.order_tif, post_only=self.order_post_only, pair_id=pair_id
                        )
                    except Exception as e:
                        print(f"[{now}] Error placing new SELL order for {self.symbol}: {e}")
                        order_response_sell = {"error": str(e)}

                    if self.pf_filter.log_data_history:
                        latest_log_entry = self.pf_filter.log_data_history[-1]
                        latest_log_entry["order_action_type_sell"] = "PLACE_SELL_ORDER"
                        latest_log_entry["order_action_params_sell"] = {"symbol": self.symbol, "side": "SELL", "quantity": float(desired_ask_quantity), "price": float(desired_ask_price)}
                        latest_log_entry["order_action_response_sell"] = order_response_sell
            else:
                await self.order_execution.cancel_all_strategy_orders_async(self.symbol)
            
            # Update the latest log entry with strategy decisions and inventory
            if self.pf_filter.log_data_history:
                try:
                    await self.inventory_manager.update_position_async(self.symbol)
                    current_inventory_at_end = self.inventory_manager.get_position()
                    latest_log_entry = self.pf_filter.log_data_history[-1] # Get the last dictionary
                    # Fields added by _store_history (quantiles, resampled_flag, order_book_depth, delta_skew from pf) are already there.
                    # Add/update fields specific to this strategy block:
                    latest_log_entry["optimal_bid_price"] = self.optimal_bid
                    latest_log_entry["optimal_ask_price"] = self.optimal_ask
                    latest_log_entry["optimal_bid_quantity"] = self.optimal_qb
                    latest_log_entry["optimal_ask_quantity"] = self.optimal_qa
                    latest_log_entry["calculated_max_expected_utility"] = self.max_utility
                    latest_log_entry["current_inventory_position"] = current_inventory_at_end # Log the most current inventory
                    # If delta_skew_for_spread_calc was different from delta_skew_for_pf and needs logging:
                    # latest_log_entry["delta_skew_for_spread_calc"] = delta_skew_for_spread_calc
                except IndexError:
                    print(f"[{datetime.now(timezone.utc)}] Log data history was empty, could not update with strategy data for {self.symbol}.")
                except Exception as e:
                    print(f"[{datetime.now(timezone.utc)}] Error updating log entry with strategy data for {self.symbol}: {e}")
            latest_inventory_for_cap = self.inventory_manager.get_position()
            if current_pf_fair_price is not None and current_pf_fair_price > 0:
                await self.enforce_total_order_cap_async(current_pf_fair_price, latest_inventory_for_cap, current_processing_timestamp)
            else:
                print(f"[{datetime.now(timezone.utc)}] Skipping enforce_total_order_cap due to invalid/missing fair price.")
        finally:
                self.last_decision_latency = time.perf_counter() - _start_dec_ts
  
    # ───────────────── latency helper ──────────────────────────────
    def get_last_decision_latency(self) -> float:
        """Return most recent PF+quoting latency in seconds."""
        return getattr(self, "last_decision_latency", 0.0)
    
    async def check_stale_orders_async(self):
        """Periodically checks for and cancels orders that are too old."""
        now_ts = time.time()
        order_timeout_seconds = getattr(self.config, "ORDER_TIMEOUT_SECONDS", 60)

        active_orders_for_symbol = self.order_execution.active_limit_orders_map.get(self.symbol, {})

        for side in ["BUY", "SELL"]:
            order_list = active_orders_for_symbol.get(side, [])
            if not order_list:
                continue

            order_to_check = order_list[0]

            if hasattr(order_to_check, 'placed_ts') and (now_ts - order_to_check.placed_ts) > order_timeout_seconds:
                print(f"[{datetime.now(timezone.utc)}] check_stale_orders: Order {order_to_check.cid} timed out. Cancelling.")
                # Now the await is valid because the parent function is async def.
                await self.order_execution.cancel_tracked_order_async(self.symbol, side, specific_cid_to_match=order_to_check.cid)

    def _calculate_staleness_score(self, order: 'TrackedOrder', current_pf_fair_price: float, current_inventory: float, current_timestamp: float) -> tuple[float, dict]:
        """
        Calculates the staleness score and individual penalty components for a given order.
        Returns a tuple: (total_score, penalty_details_dict).
        """
        # 1. TTL Penalty
        age_seconds = current_timestamp - order.placed_ts
        if self.config.STALE_ORDER_AGE_SECONDS > 0:
            ttl_penalty = min(1.0, age_seconds / self.config.STALE_ORDER_AGE_SECONDS)
        else:
            ttl_penalty = 1.0 if age_seconds > 0 else 0.0

        # 2. Orphan Penalty
        orphan_penalty = 1.0 if not self.order_execution._mate_exists(order) else 0.0

        # 3. Fair Price Deviation Penalty
        order_price_decimal = Decimal(str(order.price))
        fair_price_decimal = Decimal(str(current_pf_fair_price))

        deviation = abs(order_price_decimal - fair_price_decimal)
        if fair_price_decimal > Decimal(0):
            deviation_bps = (deviation / fair_price_decimal) * Decimal(10000)
        else:
            deviation_bps = Decimal('Infinity')

        if self.config.STALE_ORDER_FAIR_PRICE_DEVIATION_BPS > 0:
            fp_deviation_penalty = min(1.0, float(deviation_bps / Decimal(str(self.config.STALE_ORDER_FAIR_PRICE_DEVIATION_BPS))))
        else:
            fp_deviation_penalty = 1.0 if deviation_bps > Decimal(0) else 0.0

        # 4. Inventory Pressure Penalty
        inv_pressure_penalty = 0.0
        if order.side.upper() == 'BUY' and current_inventory > self.config.INVENTORY_PRESSURE_THRESHOLD:
            excess_inventory = current_inventory - self.config.INVENTORY_PRESSURE_THRESHOLD
            inv_pressure_penalty = min(1.0, excess_inventory * self.config.INVENTORY_PRESSURE_PENALTY_SCALAR)
        elif order.side.upper() == 'SELL' and current_inventory < -self.config.INVENTORY_PRESSURE_THRESHOLD:
            shortfall_inventory = abs(current_inventory) - self.config.INVENTORY_PRESSURE_THRESHOLD
            inv_pressure_penalty = min(1.0, shortfall_inventory * self.config.INVENTORY_PRESSURE_PENALTY_SCALAR)

        # Calculate Staleness Score
        score = (
            ttl_penalty * self.config.SCORE_WEIGHT_TTL +
            orphan_penalty * self.config.SCORE_WEIGHT_ORPHAN +
            fp_deviation_penalty * self.config.SCORE_WEIGHT_FAIR_PRICE_DEVIATION +
            inv_pressure_penalty * self.config.SCORE_WEIGHT_INVENTORY_PRESSURE
        )

        penalty_details = {
            "ttl_penalty": ttl_penalty,
            "age_seconds": age_seconds,
            "orphan_penalty": orphan_penalty,
            "fp_deviation_penalty": fp_deviation_penalty,
            "deviation_bps": float(deviation_bps) if deviation_bps != Decimal('Infinity') else float('inf'),
            "inv_pressure_penalty": inv_pressure_penalty
        }
        return score, penalty_details

    async def prune_stale_orders_async(self, current_pf_fair_price: float, current_inventory: float, current_timestamp: float):
        if current_pf_fair_price <= 0:
            return

        orders_to_prune_info = []
        active_orders_for_symbol = self.order_execution.active_limit_orders_map.get(self.symbol, {})

        for side in ["BUY", "SELL"]:
            order = active_orders_for_symbol.get(side)
            if not order:
                continue

            score, penalties = self._calculate_staleness_score(order, current_pf_fair_price, current_inventory, current_timestamp)

            if score >= self.config.HARD_CANCEL_SCORE_THRESHOLD:
                orders_to_prune_info.append({
                    "order_obj": order,
                    "score": score,
                    **penalties
                })

        for item in orders_to_prune_info:
            order_to_cancel = item["order_obj"]
            print(f"[{datetime.now(timezone.utc)}] Pruning order {order_to_cancel.cid} with score: {item['score']:.4f}")
            await self.order_execution.cancel_tracked_order_async(order_to_cancel.symbol, order_to_cancel.side, specific_cid_to_match=order_to_cancel.cid)

    async def enforce_total_order_cap_async(self, current_pf_fair_price: float, current_inventory: float, current_timestamp: float):
            current_total_orders = self.order_execution._get_current_open_order_count()

            if current_total_orders <= self.config.MAX_TOTAL_OPEN_ORDERS:
                return

            num_orders_to_cull = current_total_orders - self.config.MAX_TOTAL_OPEN_ORDERS
            print(f"[{datetime.now(timezone.utc)}] Total open orders ({current_total_orders}) exceed cap. Need to cull {num_orders_to_cull} orders.")

            if current_pf_fair_price <= 0:
                return

            scored_orders = []
            active_orders_for_symbol = self.order_execution.active_limit_orders_map.get(self.symbol, {})
            for side in ["BUY", "SELL"]:
                order = active_orders_for_symbol.get(side)
                if order:
                    score, _ = self._calculate_staleness_score(order, current_pf_fair_price, current_inventory, current_timestamp)
                    scored_orders.append((score, order))

            scored_orders.sort(key=lambda x: x[0], reverse=True)

            for i in range(min(num_orders_to_cull, len(scored_orders))):
                score_to_cull, order_to_cull = scored_orders[i]
                print(f"[{datetime.now(timezone.utc)}] Enforcing cap. Cancelling order {order_to_cull.cid} with score: {score_to_cull:.4f}")
                await self.order_execution.cancel_tracked_order_async(order_to_cull.symbol, order_to_cull.side, specific_cid_to_match=order_to_cull.cid)