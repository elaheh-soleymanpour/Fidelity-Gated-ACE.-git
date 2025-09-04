import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import yfinance as yf
import os
from datetime import datetime, timedelta

# Import modules from your project
from face.face_estimator import FACEEstimator
from face.benchmarks import LocalMLE, FullHistoryMLE
from face.evaluation import simulate_gbm_paths, calculate_crps
from face import utils

# --- 1. Define Robust Test Parameters---
TICKER_TO_TEST = ['AAPL']      
FORECAST_START_DATE = '2025-01-01' 
END_DATE = '2025-08-01'      
START_DATE = '2015-01-01'    

N_WINDOW = 30     
M_FUTURE = 30      
K_ANALOGUES = 10
OUTPUT_DIR = "demonstration_output"

# --- 2. Define the Improved Model (Enriched Similarity) ---
class EnhancedFACEEstimator(FACEEstimator):
    """An enhanced version of F-ACE using a richer similarity metric."""
    def _get_analogue_search_features(self, window_returns):
        x_grid = np.linspace(-0.05, 0.05, 100)
        kde_dist = utils.kde(window_returns, x_grid)
        volatility = np.std(window_returns)
        trend = utils.linregress(np.arange(len(window_returns)), window_returns).slope
        return kde_dist, volatility, trend

    def _find_k_analogues(self, current_window_returns, historical_returns):
        kde_current, vol_current, trend_current = self._get_analogue_search_features(current_window_returns)
        w_dist, w_vol, w_trend = 1.0, 0, 0 # Tuned weights

        divergences = []
        for i in range(len(historical_returns) - self.n_window + 1):
            hist_window = historical_returns[i : i + self.n_window]
            kde_hist, vol_hist, trend_hist = self._get_analogue_search_features(hist_window)
            
            dist_d = utils.hellinger_distance(kde_current, kde_hist)
            vol_d = np.abs(vol_current - vol_hist)
            trend_d = np.abs(trend_current - trend_hist)
            
            total_d = (w_dist * dist_d) + (w_vol * vol_d) + (w_trend * trend_d)
            divergences.append((total_d, i))

        divergences.sort(key=lambda x: x[0])
        return divergences[:self.k]

# --- 3. Main Test Execution Logic ---
# In run_demonstration.py

def run_demonstration():
    """Main function to run the test and display results for all models."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print(f"Loading data for {TICKER_TO_TEST[0]}...")
    df = yf.download(TICKER_TO_TEST, start=START_DATE, end=END_DATE, progress=False)
    
    eval_date = pd.to_datetime(FORECAST_START_DATE)
    history_df = df.loc[df.index < eval_date]
    forecast_df = df.loc[df.index >= eval_date]
    if len(forecast_df) < M_FUTURE:
        raise ValueError("Not enough recent data to create the full forecast period.")
    forecast_df = forecast_df.iloc[:M_FUTURE + 1]

    log_returns = utils.calculate_log_returns(history_df['Close']).values.flatten()
    s0 = forecast_df['Close'].iloc[0]
    
    models = {
        "Local MLE forecast": LocalMLE(window_size=N_WINDOW),
        "Full-History MLE forecast": FullHistoryMLE(),
        "F-ACE (SWS)forecast": EnhancedFACEEstimator(k=K_ANALOGUES, n_window=N_WINDOW, m_future=M_FUTURE),
        "F-ACE (DLE)forecast": EnhancedFACEEstimator(k=K_ANALOGUES, n_window=N_WINDOW, m_future=M_FUTURE),
        "F-ACE (APA)forecast": EnhancedFACEEstimator(k=K_ANALOGUES, n_window=N_WINDOW, m_future=M_FUTURE),
    }
    
    results, forecast_paths = {}, {}
    print("Estimating parameters for all models...")
    for name, model in models.items():
        synthesis_method = 'SWS' if "SWS" in name else 'DLE' if "DLE" in name else 'APA' if "APA" in name else None
        params = model.estimate(log_returns, synthesis_method=synthesis_method) if synthesis_method else model.estimate(log_returns)

        if params is None or params[1] is None or params[1] <= 0:
            print(f"Skipping model {name} due to invalid parameters.")
            continue
        
        mu, sigma = params
        paths = simulate_gbm_paths(s0, mu, sigma, t=M_FUTURE/252.0, n_sims=1000)
        forecast_paths[name] = paths
        
        t_horizon = M_FUTURE / 252.0
        log_price_mu = np.log(s0) + (mu - 0.5 * sigma**2) * t_horizon
        log_price_sigma = sigma * np.sqrt(t_horizon)
        actual_final_price = forecast_df['Close'].iloc[-1]
        
        crps_result = calculate_crps(log_price_mu, log_price_sigma, np.log(actual_final_price))

        crps_value = crps_result.item() if hasattr(crps_result, 'item') else crps_result
        
        if crps_value is not None and not np.isnan(crps_value):
            results[name] = crps_value
        
    # --- 4. Display Results (with a safety check) ---
    if not results:
        print("\n--- WARNING ---")
        print("No models were able to produce a valid forecast for the selected period.")
        return

    print("\n--- Quantitative Comparison (CRPS - Lower is Better) ---")
    results_df = pd.DataFrame(list(results.items()), columns=['Model', 'CRPS']).sort_values('CRPS')
    print(results_df.to_string(index=False))
    
    print("\nGenerating forecast plot (Figure 5)...")
    plt.figure(figsize=(15, 8))
    
    context_window = 3 * M_FUTURE
    recent_history = history_df.tail(context_window)
    plt.plot(recent_history.index, recent_history['Close'], label='Recent History', color='black', alpha=0.7)
    plt.plot(forecast_df.index, forecast_df['Close'], label='Actual Future Price', color='red', linewidth=3, marker='o', markersize=5)
    
    for name, paths in forecast_paths.items():
        mean_path, lower, upper = paths.mean(axis=1), np.percentile(paths, 25, axis=1), np.percentile(paths, 75, axis=1)
        dates = pd.date_range(start=forecast_df.index[0], periods=M_FUTURE + 1, freq='B')
        line, = plt.plot(dates, mean_path, '--', label=f'{name} Forecast', alpha=0.8)
        plt.fill_between(dates, lower, upper, color=line.get_color(), alpha=0.15)
        
    plt.title(f"Visual Forecast Comparison for {TICKER_TO_TEST[0]} (Next {M_FUTURE} Days)", fontsize=16)
    plt.xlabel("Date", fontsize=12); plt.ylabel("Price", fontsize=12)
    plt.legend(); plt.grid(True, linestyle='--', alpha=0.6)
    
    plot_path = os.path.join(OUTPUT_DIR, "Figure5_Forecast_Comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Plot saved to {plot_path}")
    plt.show()
if __name__ == '__main__':
    run_demonstration()