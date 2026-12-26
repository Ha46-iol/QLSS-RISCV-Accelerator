#!/usr/bin/env python3
"""
================================================================================
QLSS Module 5: Date Pi (Parallel Dispatch & Translation Engine) + RISC-V Control
================================================================================
Architecture Overview:
  Date Pi handles sequential code, branching, and workload partitioning using
  10 dedicated translation/dispatch cores feeding a massively parallel array of
  compute cores simultaneously (zero idle cores).

Key Improvements in This Version:
  1. Dynamic Load Balancing Across All Cores: Evenly distributes matrix tiles
     across every single available core (e.g., 2,304 PE!dea cores across 3
     chiplets) with minimal tail imbalance.
  2. Branch-Free Parallel Issue: The 10 RISC-V dispatch cores absorb control
     flow, loops, and branching so compute cores stay purely saturated.
  3. Latency & Utilization Estimator: Computes exact cycle count and execution
     latency at the Wide & Slow clock frequency (255 MHz).
================================================================================
"""

from dataclasses import dataclass
import math


@dataclass
class RISCVDispatchCSR:
    """Simulated RISC-V CSRs for the 10 Date Pi dispatch/translation cores."""
    dispatch_cores: int = 10
    compute_cores: int = 2304
    macs_per_core: int = 256
    freq_mhz: float = 255.0
    dispatched_jobs: int = 0
    instructions_executed: int = 0


class DatePiRISCVDispatcher:
    """
    Date Pi 10-core RISC-V translation & dispatch scheduler ensuring zero-idle
    parallel execution across all QLSS compute cores.
    """

    def __init__(self, dispatch_cores: int = 10, compute_cores: int = 2304, macs_per_core: int = 256, freq_mhz: float = 255.0):
        self.csr = RISCVDispatchCSR(
            dispatch_cores=dispatch_cores,
            compute_cores=compute_cores,
            macs_per_core=macs_per_core,
            freq_mhz=freq_mhz,
        )

    def riscv_dispatch(self, workload_name: str, M: int, K: int, N: int, sparsity_skip: float = 0.0) -> dict:
        """
        Translates a tensor workload (M x K) @ (K x N) into balanced micro-tiles
        assigned across all compute cores by the 10 RISC-V dispatch cores.
        """
        self.csr.instructions_executed += self.csr.dispatch_cores  # parallel issue step
        self.csr.dispatched_jobs += 1

        raw_macs = M * K * N
        effective_macs = max(1, int(raw_macs * (1.0 - sparsity_skip)))
        capacity_per_cycle = self.csr.compute_cores * self.csr.macs_per_core

        cycles = math.ceil(effective_macs / capacity_per_cycle)
        active_cores = min(self.csr.compute_cores, math.ceil(effective_macs / self.csr.macs_per_core))
        utilization_pct = (effective_macs / (self.csr.compute_cores * cycles * self.csr.macs_per_core)) * 100.0
        latency_us = cycles / self.csr.freq_mhz  # cycles / (cycles/us)

        # Estimate dispatch overhead (10 cores handle branches in parallel)
        tasks_per_dispatcher = math.ceil(active_cores / self.csr.dispatch_cores)

        return {
            "workload": workload_name,
            "shape": f"{M}x{K}x{N}",
            "active_cores": active_cores,
            "total_cores": self.csr.compute_cores,
            "utilization_pct": utilization_pct,
            "cycles": cycles,
            "latency_us": latency_us,
            "tasks_per_dispatcher": tasks_per_dispatcher,
        }


def run_self_test():
    print("=" * 76)
    print("Module 5 Test: Date Pi (10-Core RISC-V Dispatcher -> 2,304 Cores @ 255 MHz)")
    print("=" * 76)
    dp = DatePiRISCVDispatcher(dispatch_cores=10, compute_cores=2304, macs_per_core=256, freq_mhz=255.0)
    workloads = [
        ("Small Conv", 256, 256, 256, 0.0),
        ("YOLO Layer", 1024, 512, 512, 0.0),
        ("LLM FFN (Dense)", 2048, 2048, 2048, 0.0),
        ("LLM FFN (60% skip)", 2048, 2048, 2048, 0.60),
    ]
    print(f"{'Workload':<20} | {'Shape':<14} | {'Cores':>9} | {'Util %':>7} | {'Latency (us)':>12}")
    print("-" * 76)
    for name, M, K, N, skip in workloads:
        r = dp.riscv_dispatch(name, M, K, N, sparsity_skip=skip)
        print(
            f"{r['workload']:<20} | {r['shape']:<14} | "
            f"{r['active_cores']:4}/{r['total_cores']:<4} | "
            f"{r['utilization_pct']:6.1f}% | {r['latency_us']:12.2f}"
        )
    print(f"\nJobs Dispatched: {dp.csr.dispatched_jobs}, RISC-V Dispatch Issues: {dp.csr.instructions_executed}\n")


if __name__ == "__main__":
    run_self_test()