# face/evaluation.py
import numpy as np
from scipy.stats import norm

def simulate_gbm_paths(s0, mu, sigma, t, n_sims=1000, delta_t=1/252):
    """Simulates future price paths using Geometric Brownian Motion."""
    n_steps = int(t / delta_t)
    if n_steps <= 0: n_steps = 1
    paths = np.zeros((n_steps + 1, n_sims))
    paths[0] = s0
    for i in range(1, n_steps + 1):
        z = np.random.standard_normal(n_sims)
        paths[i] = paths[i-1] * np.exp((mu - 0.5 * sigma**2) * delta_t + sigma * np.sqrt(delta_t) * z)
    return paths

def calculate_crps(mu_forecast, sigma_forecast, actual_value):
    """Continuous Ranked Probability Score for a Gaussian forecast."""
    if sigma_forecast is None or sigma_forecast <= 0: return np.nan
    z = (actual_value - mu_forecast) / sigma_forecast
    crps = sigma_forecast * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return crps