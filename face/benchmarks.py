# face/benchmarks.py
from . import utils

class LocalMLE:
    """Standard Local MLE benchmark using a recent window of data."""
    def __init__(self, window_size):
        self.window_size = window_size
    
    def estimate(self, log_returns):
        if len(log_returns) < self.window_size:
            return None, None
        recent_returns = log_returns[-self.window_size:]
        return utils.estimate_mle_params(recent_returns)

class FullHistoryMLE:
    """Full-History MLE benchmark using all available data."""
    def estimate(self, log_returns):
        if len(log_returns) < 2:
            return None, None
        return utils.estimate_mle_params(log_returns)