import numpy as np
import torch
from scipy.stats import linregress
from . import utils

class FACEEstimator:
    """
    Implements the core logic for the Analogy-Based Causal Estimation.
    This base class uses simple distributional similarity.
    """
    def __init__(self, k, n_window, m_future):
        self.k = k
        self.n_window = n_window
        self.m_future = m_future
        self.attention_net = None

    def _get_window_features(self, window_returns):
        """Extracts features [mean, std, trend] as a Tensor for the APA model."""
        mean = np.mean(window_returns)
        std = np.std(window_returns)
        slope = linregress(np.arange(len(window_returns)), window_returns).slope
        return torch.tensor([mean, std, slope], dtype=torch.float32)

    def _find_k_analogues(self, current_window_returns, historical_returns):
        """Finds the k best historical analogues based on simple Hellinger distance."""
        x_grid = np.linspace(
            min(current_window_returns.min(), historical_returns.min()),
            max(current_window_returns.max(), historical_returns.max()), 500)
        kde_current = utils.kde(current_window_returns, x_grid)

        divergences = []
        for i in range(len(historical_returns) - self.n_window + 1):
            hist_window = historical_returns[i : i + self.n_window]
            kde_hist = utils.kde(hist_window, x_grid)
            div = utils.hellinger_distance(kde_current, kde_hist)
            divergences.append((div, i))

        divergences.sort(key=lambda x: x[0])
        return divergences[:self.k]

    def _get_analogue_futures_and_params(self, analogues, historical_returns):
        """Extracts future trajectories and estimates MLE params for each analogue."""
        analogue_details = []
        for div, idx in analogues:
            future = historical_returns[idx + self.n_window : idx + self.n_window + self.m_future]
            if len(future) == self.m_future:
                mu, sigma = utils.estimate_mle_params(future)
                if mu is not None:
                    analogue_details.append({
                        "divergence": div, "window_returns": historical_returns[idx : idx + self.n_window],
                        "future_returns": future, "mu_hat": mu, "sigma_hat": sigma
                    })
        return analogue_details

    def estimate(self, log_returns, synthesis_method='DLE'):
        if len(log_returns) < 2 * self.n_window: return None, None
        
        current_window = log_returns[-self.n_window:]
        historical_data = log_returns[:-self.n_window]
        
        analogues = self._find_k_analogues(current_window, historical_data)
        analogue_details = self._get_analogue_futures_and_params(analogues, historical_data)
        
        if not analogue_details: return None, None

        if synthesis_method == 'SWS':
            return self._synthesize_sws(analogue_details)
        elif synthesis_method == 'DLE':
            return self._synthesize_dle(analogue_details)
        elif synthesis_method == 'APA':
            if self.attention_net is None:
                self.attention_net = torch.nn.Sequential(
                    torch.nn.Linear(6, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
                )
            return self._synthesize_apa(current_window, analogue_details)
        else:
            raise ValueError(f"Unknown synthesis method: {synthesis_method}")

    def _synthesize_sws(self, analogue_details):
        weights = np.array([1 / utils._clamp_small(d['divergence']) for d in analogue_details])
        weights /= weights.sum()
        mu = sum(d['mu_hat'] * w for d, w in zip(analogue_details, weights))
        sigma_sq = sum(d['sigma_hat']**2 * w for d, w in zip(analogue_details, weights))
        return mu, np.sqrt(sigma_sq)

    def _synthesize_dle(self, analogue_details):
        divergences = np.array([d['divergence'] for d in analogue_details])
        clamped_divs = np.where(divergences < 1e-9, 1e-9, divergences)
        inv_divs = 1 / clamped_divs
        pooled_returns = np.concatenate([d['future_returns'] for d in analogue_details])
        weights = np.repeat(inv_divs, self.m_future)
        weights /= weights.sum()
        
        weighted_mean = np.average(pooled_returns, weights=weights)
        weighted_var = np.average((pooled_returns - weighted_mean)**2, weights=weights)
        sigma_sq = weighted_var / (1/252.0)
        mu = (weighted_mean / (1/252.0)) + 0.5 * sigma_sq
        return mu, np.sqrt(sigma_sq)
        
    def _synthesize_apa(self, current_window, analogue_details):
        q = self._get_window_features(current_window)
        keys = torch.stack([self._get_window_features(d['window_returns']) for d in analogue_details])
        values = torch.tensor([[d['mu_hat'], d['sigma_hat']**2] for d in analogue_details], dtype=torch.float32)
        
        with torch.no_grad():
            x = torch.cat([q.expand_as(keys), keys], dim=1)
            attention_scores = self.attention_net(x)
            attention_weights = torch.softmax(attention_scores, dim=0)
        final_params = torch.sum(attention_weights * values, dim=0)
        return final_params[0].item(), np.sqrt(final_params[1].item())