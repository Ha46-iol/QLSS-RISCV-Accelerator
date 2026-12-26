#!/usr/bin/env python3
"""
================================================================================
QLSS Module 1: Adaptive !dea (Delta-Driven Incremental Compute) + RISC-V Control
================================================================================
Architecture Overview:
  !dea avoids redundant matrix-multiply (MAC) work by tracking previous input
  states (A_prev) and previous output states (Y_prev). On each timestep, only
  elements whose absolute change exceeds a configurable threshold trigger MAC
  updates and neighbor traffic.

Key Improvements in This Version:
  1. Adaptive Auto-Bypass (1-cycle POPCNT analog): Automatically switches from
     incremental !dea-DELTA mode to direct AUTO-DENSE mode whenever the input
     change fraction meets or exceeds `bypass_threshold` (default 0.65). This
     eliminates delta-tracking overhead on high-change workloads.
  2. Deadband Threshold Support: Optional noise-filtering threshold (epsilon)
     enables approximate energy-saving skips for small sensor/activation jitter.
  3. Exact INT8 -> INT32 Bit-Accuracy: Zero drift on threshold=0.
  4. Integrated RISC-V Control Core (RV32I + Custom !dea CSRs/Opcodes):
     Manages threshold configuration, mode selection, tile dispatch, and
     hardware performance counters (active MACs, skipped MACs, saved cycles).

Custom RISC-V Instructions Simulated:
  - IDEA.CFG   (rd, rs1, rs2): Set delta threshold and bypass threshold
  - IDEA.RUN   (rd, rs1, rs2): Trigger incremental tile update / auto-bypass
  - IDEA.STAT  (rd)          : Read hardware MAC-savings CSR
================================================================================
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class RISCVIdeaCSR:
    """Simulated RISC-V Control & Status Registers for the !dea engine."""
    delta_threshold: int = 0
    bypass_threshold_pct: int = 65  # integer percentage (0..100)
    instructions_executed: int = 0
    last_mode: str = "IDLE"
    total_macs_executed: int = 0
    total_macs_saved: int = 0


class AdaptiveIdeaRISCVCore:
    """
    Unified Adaptive !dea accelerator tile managed by a lightweight
    RV32I-compatible custom-instruction controller.
    """

    def __init__(self, weights_int8: np.ndarray, delta_threshold: int = 0, bypass_threshold_pct: int = 65):
        self.W = weights_int8.astype(np.int32)
        self.csr = RISCVIdeaCSR(
            delta_threshold=delta_threshold,
            bypass_threshold_pct=bypass_threshold_pct,
        )
        self.A_prev = None
        self.Y_prev = None

    def riscv_exec(self, opcode: str, **kwargs):
        """Execute a simulated RISC-V custom opcode controlling !dea."""
        self.csr.instructions_executed += 1

        if opcode == "IDEA.CFG":
            self.csr.delta_threshold = int(kwargs.get("delta_threshold", self.csr.delta_threshold))
            self.csr.bypass_threshold_pct = int(kwargs.get("bypass_threshold_pct", self.csr.bypass_threshold_pct))
            return self.csr

        if opcode == "IDEA.RUN":
            return self._run_tile(kwargs["A_curr"])

        if opcode == "IDEA.STAT":
            total = self.csr.total_macs_executed + self.csr.total_macs_saved
            savings_pct = (self.csr.total_macs_saved / total * 100.0) if total > 0 else 0.0
            return {
                "instructions": self.csr.instructions_executed,
                "last_mode": self.csr.last_mode,
                "macs_executed": self.csr.total_macs_executed,
                "macs_saved": self.csr.total_macs_saved,
                "savings_pct": savings_pct,
            }

        raise ValueError(f"Unsupported RISC-V opcode: {opcode}")

    def _run_tile(self, A_curr: np.ndarray) -> tuple[np.ndarray, str, int, int, float]:
        A_i32 = A_curr.astype(np.int32)
        rows, k_dim = A_i32.shape
        n_dim = self.W.shape[1]
        total_macs = rows * k_dim * n_dim

        # Cold-start initialization (first frame always executes dense)
        if self.A_prev is None:
            self.A_prev = A_i32.copy()
            self.Y_prev = A_i32 @ self.W
            self.csr.last_mode = "INIT-DENSE"
            self.csr.total_macs_executed += total_macs
            return self.Y_prev.copy(), "INIT-DENSE", total_macs, total_macs, 1.0

        delta = A_i32 - self.A_prev
        active_mask = np.abs(delta) > self.csr.delta_threshold
        active_elements = int(np.sum(active_mask))
        change_frac = active_elements / (rows * k_dim)
        bypass_frac = self.csr.bypass_threshold_pct / 100.0

        # Adaptive Auto-Bypass: avoid incremental overhead at high change rates
        if change_frac >= bypass_frac:
            Y_curr = A_i32 @ self.W
            self.A_prev = A_i32.copy()
            self.Y_prev = Y_curr.copy()
            self.csr.last_mode = "AUTO-DENSE"
            self.csr.total_macs_executed += total_macs
            return Y_curr, "AUTO-DENSE", total_macs, total_macs, 1.0

        # Incremental !dea Delta Mode
        Y_curr = self.Y_prev.copy()
        nz_rows, nz_cols = np.nonzero(active_mask)
        for r, c in zip(nz_rows, nz_cols):
            Y_curr[r] += delta[r, c] * self.W[c]

        active_macs = len(nz_rows) * n_dim
        saved_macs = total_macs - active_macs
        self.A_prev[active_mask] = A_i32[active_mask]
        self.Y_prev = Y_curr.copy()
        self.csr.last_mode = "!dea-DELTA"
        self.csr.total_macs_executed += active_macs
        self.csr.total_macs_saved += saved_macs
        return Y_curr, "!dea-DELTA", active_macs, total_macs, change_frac


def run_self_test():
    print("=" * 72)
    print("Module 1 Test: Adaptive !dea + RISC-V Control Core")
    print("=" * 72)
    rng = np.random.default_rng(42)
    W = rng.integers(-64, 64, size=(128, 128), dtype=np.int8)
    A0 = rng.integers(-64, 64, size=(64, 128), dtype=np.int8)

    core = AdaptiveIdeaRISCVCore(W)
    core.riscv_exec("IDEA.CFG", delta_threshold=0, bypass_threshold_pct=65)
    core.riscv_exec("IDEA.RUN", A_curr=A0)

    print(f"{'Change %':>8} | {'Mode':<11} | {'Active MACs':>12} | {'Saved %':>8} | {'Exact':>5}")
    print("-" * 72)
    for rate in [0.05, 0.20, 0.50, 0.70, 0.95]:
        A_next = A0.copy()
        mask = rng.random(A0.shape) < rate
        noise = rng.integers(-12, 13, size=A0.shape, dtype=np.int8)
        noise[noise == 0] = 1
        A_next[mask] = np.clip(A0[mask].astype(np.int16) + noise[mask], -127, 127).astype(np.int8)

        Y_ref = A_next.astype(np.int32) @ W.astype(np.int32)
        Y_out, mode, act, tot, _ = core.riscv_exec("IDEA.RUN", A_curr=A_next)
        # Re-sync baseline to A0 for isolated change-rate sweep
        core.A_prev = A0.astype(np.int32).copy()
        core.Y_prev = A0.astype(np.int32) @ W.astype(np.int32)

        saved_pct = (1.0 - act / tot) * 100.0
        exact = "YES" if np.array_equal(Y_ref, Y_out) else "NO"
        print(f"{rate*100:7.0f}% | {mode:<11} | {act:12,} | {saved_pct:7.1f}% | {exact:>5}")

    stats = core.riscv_exec("IDEA.STAT")
    print(f"\nRISC-V CSR Summary -> Instructions: {stats['instructions']}, "
          f"Cumulative Savings: {stats['savings_pct']:.1f}%\n")


if __name__ == "__main__":
    run_self_test()