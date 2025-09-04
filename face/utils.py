# face/utils.py
import numpy as np
from scipy.stats import norm, linregress

def _clamp_small(x, eps=1e-9):
    return x if abs(x) > eps else eps

def calculate_log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()

def pearson_correlation(x, y):
    x, y = np.array(x), np.array(y)
    if len(x) < 2 or len(y) < 2: return 0.0
    x_mean, y_mean = x.mean(), y.mean()
    num = np.sum((x - x_mean) * (y - y_mean))
    den = np.sqrt(np.sum((x - x_mean)**2)) * np.sqrt(np.sum((y - y_mean)**2))
    return num / _clamp_small(den)

def kde(data, x_grid, h=None):
    data = np.asarray(data)
    n = len(data)
    if h is None:
        std_dev = np.std(data, ddof=1)
        if std_dev == 0: std_dev = 1.0
        h = 1.06 * std_dev * n**(-1/5)
    if h == 0: h = 1e-3
    u = (x_grid[:, None] - data) / h
    pdf = np.mean(norm.pdf(u), axis=1)
    return pdf / np.trapz(pdf, x_grid)

def hellinger_distance(p, q):
    p, q = np.asarray(p), np.asarray(q)
    return np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2)

def estimate_mle_params(log_returns, delta_t=1/252):
    m = len(log_returns)
    if m < 2: return None, None
    theta_hat = np.sum(log_returns) / (m * delta_t)
    sigma_sq_hat = np.sum((log_returns - theta_hat * delta_t)**2) / (m * delta_t)
    if sigma_sq_hat < 0: return None, None # Safety check
    mu_hat = theta_hat + sigma_sq_hat / 2
    return mu_hat, np.sqrt(sigma_sq_hat)