"""NCAL: Noise-Calibrated Adaptive LISTA with Huber reweighting."""
import torch
import torch.nn as nn

def soft_threshold(z, tau):
    return torch.sign(z) * torch.clamp(torch.abs(z) - tau, min=0.0)

def huber_weights(residual, delta):
    a = residual.abs()
    return torch.where(a > delta, delta / (a + 1e-8), torch.ones_like(a))

class PlainLISTA(nn.Module):
    def __init__(self, n, m, layers=10):
        super().__init__()
        self.layers = layers
        self.log_step = nn.Parameter(torch.full((layers,), -1.386))
        self.log_tau = nn.Parameter(torch.full((layers,), -2.0))
        self.register_buffer('A', torch.empty(m, n))
    def set_A(self, A): self.A.copy_(A)
    def forward(self, y, A=None):
        A = self.A if A is None else A
        x = torch.zeros(y.shape[0], A.shape[1], device=y.device)
        for k in range(self.layers):
            step = torch.exp(self.log_step[k]); tau = torch.exp(self.log_tau[k])
            r = y - x @ A.T
            x = soft_threshold(x + step * (r @ A), tau)
        return x

class NCAL(nn.Module):
    """Noise-calibrated adaptive LISTA.
    Steps correspond 1-to-1 to Algorithm 1 in the paper."""
    def __init__(self, n, m, layers=10):
        super().__init__()
        self.layers = layers
        self.log_step = nn.Parameter(torch.full((layers,), -1.386))
        self.log_tau0 = nn.Parameter(torch.full((layers,), -3.0))
        self.log_alpha = nn.Parameter(torch.full((layers,), -1.386))   # tau scaling by sigma_hat
        self.log_beta = nn.Parameter(torch.full((layers,), -1.386))    # delta scaling by sigma_hat
        self.log_gamma = nn.Parameter(torch.tensor(0.0))     # MAD calibration scalar
        self.register_buffer('A', torch.empty(m, n))
    def set_A(self, A): self.A.copy_(A)
    def forward(self, y, A=None):
        A = self.A if A is None else A
        B = y.shape[0]
        x = torch.zeros(B, A.shape[1], device=y.device)
        # Warm start: 2 plain soft-threshold steps (layers 0-1, tau0 only)
        for k in range(2):
            step_w = torch.exp(self.log_step[k]); tau_w = torch.exp(self.log_tau0[k])
            x = soft_threshold(x + step_w * ((y - x @ A.T) @ A), tau_w)
        # MAD noise estimate from the warm-start residual (Eq. 7)
        r0 = y - x @ A.T
        mad = torch.median(torch.abs(r0 - torch.median(r0, dim=1, keepdim=True).values), dim=1).values
        sigma_hat = 1.4826 * mad * torch.exp(self.log_gamma) + 1e-4
        for k in range(2, self.layers):
            step = torch.exp(self.log_step[k])
            tau = torch.exp(self.log_tau0[k]) + torch.exp(self.log_alpha[k]) * sigma_hat
            delta = 1.345 * sigma_hat * torch.exp(self.log_beta[k])
            r = y - x @ A.T
            w = huber_weights(r, delta.unsqueeze(1))
            grad = (w * r) @ A
            x = soft_threshold(x + step * grad, tau.unsqueeze(1))
        return x
