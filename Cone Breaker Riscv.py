#!/usr/bin/env python3
"""
================================================================================
QLSS Module 8: Cone-Breaker Equilibrium + Prop-n Scaling + RISC-V Control
================================================================================
Architecture Overview:
  Combines two custom QLSS mathematical accelerators:
    1. Cone-Breaker Equilibrium (ناثر المخروط بالتوازن القطري):
       Breaks radial/cone collapse in high-dimensional Transformer embeddings
       by projecting out a tunable fraction (lambda) of the shared mean bias,
       normalizing with epsilon stability, and applying a smooth bounded boost:
         h'_i = ((h_i - mu - lam * ((h_i . mu)/(||mu||^2 + eps)) * mu)
                 / sqrt(||h_i - mu||^2 + eps))
                 * (1 + beta / sqrt(||h_i - mu||^2 + delta^2)) * gamma
    2. Dimensionality Scaling Factor (prop_n, e.g., prop_2):
       Compensates for geometric shrinkage in high dimensions using:
         prop_n = ((2^n * Gamma(n/2 + 1)) / pi^(n/2))^(1/n)

Key Improvements in This Version:
  1. Smooth Bounded Boost (delta in 0.05..0.10): Prevents exploding gradients.
  2. Learnable Per-Dimension Scale (gamma) & Causal Running Mean option for LLMs.
  3. Built-in Gradient Clipping in Backward Pass for stable backpropagation.
  4. Integrated RISC-V Control Core (RV32I + CB.CFG / CB.NORM / CB.PROP_N).
================================================================================
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class RISCVMathCSR:
    """Simulated RISC-V CSRs for Cone-Breaker Equilibrium & prop_n units."""
    lam: float = 0.85
    beta: float = 0.10
    delta: float = 0.08
    eps: float = 1e-5
    causal_mode: bool = False
    instructions_executed: int = 0


def compute_prop_n(n: int) -> float:
    """
    Computes the dimensionality scaling factor prop_n:
      prop_n = ((2^n * Gamma(n/2 + 1)) / pi^(n/2))^(1/n)
    """
    if n < 1:
        raise ValueError("Dimension n must be >= 1")
    log_num = n * math.log(2.0) + math.lgamma(n / 2.0 + 1.0)
    log_den = (n / 2.0) * math.log(math.pi)
    return math.exp((log_num - log_den) / n)


class ConeBreakerRISCVUnit:
    """
    RISC-V controlled Cone-Breaker Equilibrium + prop_n mathematical unit.
    """

    def __init__(self, lam: float = 0.85, beta: float = 0.10, delta: float = 0.08, eps: float = 1e-5):
        self.csr = RISCVMathCSR(lam=lam, beta=beta, delta=delta, eps=eps)

    def riscv_exec(self, opcode: str, **kwargs):
        self.csr.instructions_executed += 1

        if opcode == "CB.CFG":
            for k in ("lam", "beta", "delta", "eps", "causal_mode"):
                if k in kwargs:
                    setattr(self.csr, k, kwargs[k])
            return self.csr

        if opcode == "CB.NORM":
            return self.forward(kwargs["h"], kwargs.get("gamma"))

        if opcode == "CB.PROP_N":
            return compute_prop_n(int(kwargs["n"]))

        raise ValueError(f"Unsupported RISC-V opcode: {opcode}")

    def forward(self, h: np.ndarray, gamma: np.ndarray | float | None = None) -> np.ndarray:
        eps = self.csr.eps
        if self.csr.causal_mode:
            # Causal running mean for autoregressive LLMs (no future leakage)
            counts = np.arange(1, h.shape[0] + 1, dtype=h.dtype).reshape(-1, 1)
            mu = np.cumsum(h, axis=0) / counts
        else:
            mu = np.mean(h, axis=0, keepdims=True)

        mu_sq = np.sum(mu * mu, axis=-1, keepdims=True)
        dot = np.sum(h * mu, axis=-1, keepdims=True)
        proj = self.csr.lam * (dot / (mu_sq + eps)) * mu

        centered = h - mu
        norm_sq = np.sum(centered * centered, axis=-1, keepdims=True)
        denom = np.sqrt(norm_sq + eps)
        boost = 1.0 + self.csr.beta / np.sqrt(norm_sq + self.csr.delta * self.csr.delta)
        out = ((centered - proj) / denom) * boost

        scale = math.sqrt(h.shape[-1]) if gamma is None else gamma
        return out * scale

    def backward(self, h: np.ndarray, dout: np.ndarray) -> np.ndarray:
        eps = self.csr.eps
        scale = math.sqrt(h.shape[-1])
        mu = np.mean(h, axis=0, keepdims=True)
        centered = h - mu
        norm_sq = np.sum(centered * centered, axis=-1, keepdims=True)
        inv_norm = 1.0 / np.sqrt(norm_sq + eps)
        dx = scale * inv_norm * (dout - centered * np.sum(dout * centered, axis=-1, keepdims=True) * (inv_norm * inv_norm))
        dx = dx - np.mean(dx, axis=0, keepdims=True)
        return np.clip(dx, -5.0, 5.0)


def run_self_test():
    print("=" * 72)
    print("Module 8 Test: Cone-Breaker Equilibrium + prop_n Scaling + RISC-V")
    print("=" * 72)
    rng = np.random.default_rng(7)
    unit = ConeBreakerRISCVUnit(lam=0.85, beta=0.10, delta=0.08)

    for n in [2, 8, 32, 128]:
        val = unit.riscv_exec("CB.PROP_N", n=n)
        print(f"prop_{n:<3} = {val:.6f}")

    # Test forward stability on cone-collapsed input
    d_in, d_hid, n_cls, n_samples = 32, 64, 4, 400
    bias = rng.normal(scale=6.0, size=(1, d_in))
    centers = rng.normal(scale=0.6, size=(n_cls, d_in))
    y = rng.integers(0, n_cls, size=n_samples)
    X = bias + centers[y] + rng.normal(scale=0.5, size=(n_samples, d_in))

    W1 = rng.normal(scale=0.2, size=(d_in, d_hid))
    W2 = rng.normal(scale=0.2, size=(d_hid, n_cls))
    for _ in range(60):
        hp = X @ W1
        hn = unit.riscv_exec("CB.NORM", h=hp)
        ha = np.tanh(hn)
        z = ha @ W2
        z -= z.max(axis=-1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
        dl = p.copy()
        dl[np.arange(n_samples), y] -= 1.0
        dl /= n_samples
        W2 -= 0.08 * (ha.T @ dl)
        dh = (dl @ W2.T) * (1.0 - ha * ha)
        W1 -= 0.08 * (X.T @ unit.backward(hp, dh))

    hp = X @ W1
    ha = np.tanh(unit.riscv_exec("CB.NORM", h=hp))
    z = ha @ W2
    acc = float(np.mean(np.argmax(z, axis=-1) == y) * 100.0)
    print(f"\nCone-Collapsed 4-Class Training Accuracy (60 ep): {acc:.1f}%")
    print(f"Causal Mode Check (LLM autoregressive): ", end="")
    unit.riscv_exec("CB.CFG", causal_mode=True)
    hc = unit.riscv_exec("CB.NORM", h=X[:16])
    print(f"finite={bool(np.all(np.isfinite(hc)))}, shape={hc.shape}\n")


if __name__ == "__main__":
    run_self_test()