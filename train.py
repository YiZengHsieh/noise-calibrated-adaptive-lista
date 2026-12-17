"""Training for NCAL / PlainLISTA (see run_experiment.py for full pipeline)."""
import torch
from model import NCAL, PlainLISTA

def train_model(model, A, Xtr, Ytr, epochs=40, bs=128, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    n = Xtr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            pred = model(Ytr[idx], A)
            loss = torch.mean((pred - Xtr[idx])**2)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / n)
    return hist
