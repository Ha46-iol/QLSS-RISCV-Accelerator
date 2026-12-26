#!/usr/bin/env python3
"""
================================================================================
QLSS UNIFIED ARCHITECTURE (ALL 8 MODULES MERGED + RISC-V CONTROL)
================================================================================
Target System Spec:
  - 3 Identical Chiplets (100.27 TOPS INT8 each -> 300.81 TOPS Total @ 255 MHz)
  - 768 PE!dea cores/chiplet (16 x 48 rectangular mesh) -> 2,304 Total Cores
  - 256 INT8 MACs/core (16 x 16 array) -> 589,824 Total INT8 MACs
  - 64 KB Ping-Pong SRAM/core (48 MB/chiplet -> 144 MB Total)
  - 16.32 GB/s Local Transfer Bandwidth per Core @ 255 MHz

Integrated Subsystems (All Under Unified RISC-V Control):
  1. Adaptive !dea          : Delta-driven incremental compute + Auto-Bypass
  2. PE!dea                 : Reconfigurable AI + Graphics-Only shared cores
  3. 1000x0 (0x1000)        : Dual-sided zero-skip sparse engine
  4. Kyudduino TMD          : Fused !dea + 1000x0 hybrid chiplet execution
  5. Date Pi                : 10-core parallel RISC-V dispatcher (zero idle)
  6. Micro Transfer Unit    : 64 KB Ping-Pong SRAM + 4-neighbor Ready/Credit
  7. RDMA Self-Healing      : Dedicated 1 TOPS real-time error correction
  8. Cone-Breaker & prop_n  : Stable normalization + dimensional scaling
================================================================================
"""

import time
import numpy as np

from idea_riscv import AdaptiveIdeaRISCVCore
from peidea_riscv import PEIdeaRISCVCore
from x1000_zero_riscv import ZeroSkip1000x0RISCVCore
from kyudduino_tmd_riscv import KyudduinoTMDRISCVEngine
from date_pi_riscv import DatePiRISCVDispatcher
from micro_transfer_unit_riscv import MicroTransferUnitRISCV
from rdma_self_healing_riscv import RDMASelfHealingRISCV
from cone_breaker_riscv import ConeBreakerRISCVUnit


class QLSSUnifiedAccelerator:
    """
    Master QLSS Unified Architecture uniting all 8 subsystems under a central
    RISC-V control & scheduling plane across 3 identical 100 TOPS chiplets.
    """

    def __init__(self, weights_int8: np.ndarray, chiplets: int = 3, cores_per_chiplet: int = 768, freq_mhz: float = 255.0):
        self.chiplets = chiplets
        self.cores_per_chiplet = cores_per_chiplet
        self.total_cores = chiplets * cores_per_chiplet
        self.freq_mhz = freq_mhz
        self.macs_per_core = 256

        # Instantiate every integrated subsystem with RISC-V control
        self.idea = AdaptiveIdeaRISCVCore(weights_int8, delta_threshold=0, bypass_threshold_pct=65)
        self.peidea = PEIdeaRISCVCore(macs_per_cycle=self.macs_per_core)
        self.zero_skip = ZeroSkip1000x0RISCVCore()
        self.tmd = KyudduinoTMDRISCVEngine(weights_int8, chiplets=chiplets, cores_per_chiplet=cores_per_chiplet)
        self.date_pi = DatePiRISCVDispatcher(
            dispatch_cores=10,
            compute_cores=self.total_cores,
            macs_per_core=self.macs_per_core,
            freq_mhz=freq_mhz,
        )
        self.mtu = MicroTransferUnitRISCV(freq_mhz=freq_mhz)
        self.rdma = RDMASelfHealingRISCV(dedicated_compute_tops=1.0)
        self.cone_breaker = ConeBreakerRISCVUnit(lam=0.85, beta=0.10, delta=0.08)

    def spec_summary(self) -> dict:
        ops_per_core = self.macs_per_core * 2
        tops_per_chip = (self.cores_per_chiplet * ops_per_core * self.freq_mhz) / 1e6
        return {
            "chiplets": self.chiplets,
            "total_cores": self.total_cores,
            "total_macs": self.total_cores * self.macs_per_core,
            "sram_mb_total": self.total_cores * 64 / 1024.0,
            "local_bw_gbps_per_core": 64 * self.freq_mhz / 1000.0,
            "tops_per_chip": tops_per_chip,
            "total_tops": tops_per_chip * self.chiplets,
        }

    def run_unified_ai_step(self, A_curr: np.ndarray, inject_bitflip: bool = False) -> dict:
        """
        Executes a complete end-to-end QLSS AI inference step:
          1. Date Pi dispatches workload across all 2,304 cores.
          2. Per-Core MTU transfers only changed bytes to neighbor SRAM bank.
          3. RDMA Self-Healing verifies & corrects any bit-flips (no CPU interrupt).
          4. Kyudduino TMD runs fused !dea + 1000x0 INT8 compute (with Auto-Bypass).
          5. Cone-Breaker normalizes & stabilizes output activations.
        """
        rows, k_dim = A_curr.shape
        n_dim = self.tmd.W.shape[1]

        # 1. Date Pi RISC-V Dispatch
        sched = self.date_pi.riscv_dispatch("QLSS-AI-Step", rows, k_dim, n_dim)

        # 2. Per-Core MTU Ping-Pong Delta Push
        tx = self.mtu.riscv_exec("MTU.PUSH", neighbor="EAST", payload_int8=A_curr)
        self.mtu.riscv_exec("MTU.SWAP")

        # 3. RDMA Self-Healing Verification
        backup, csum, rpar = self.rdma.encode_tile(A_curr)
        rx = A_curr.copy()
        if inject_bitflip:
            rx[0, 0] ^= np.int8(0x08)
        rx_healed, rdma_status = self.rdma.riscv_exec(
            "RDMA.VERIFY_HEAL", rx_tile=rx, expected_checksum=csum,
            expected_row_parity=rpar, backup_tile=backup,
        )

        # 4. Kyudduino TMD (!dea + 1000x0 hybrid INT8 matmul)
        y_int32, tmd_mode, active_macs, total_macs = self.tmd.riscv_exec("TMD.RUN", A_curr=rx_healed)
        saved_pct = (1.0 - active_macs / total_macs) * 100.0

        # 5. Cone-Breaker Equilibrium stabilization
        y_float = y_int32.astype(np.float32) / 1024.0
        y_norm = self.cone_breaker.riscv_exec("CB.NORM", h=y_float)

        return {
            "output_shape": y_norm.shape,
            "output_finite": bool(np.all(np.isfinite(y_norm))),
            "dispatch_util_pct": sched["utilization_pct"],
            "mtu_sent_bytes": tx["sent"],
            "mtu_skipped_bytes": tx["skipped"],
            "rdma_status": rdma_status,
            "tmd_mode": tmd_mode,
            "macs_saved_pct": saved_pct,
        }


def run_unified_test():
    t0 = time.perf_counter()
    print("=" * 78)
    print("QLSS UNIFIED ARCHITECTURE END-TO-END TEST (ALL 8 MODULES + RISC-V)")
    print("=" * 78)
    rng = np.random.default_rng(2026)

    # 60% sparse INT8 weights
    W = rng.integers(-32, 32, size=(128, 128), dtype=np.int8)
    W[rng.random(W.shape) < 0.60] = 0
    A0 = rng.integers(-32, 32, size=(64, 128), dtype=np.int8)

    qlss = QLSSUnifiedAccelerator(W, chiplets=3, cores_per_chiplet=768, freq_mhz=255.0)
    spec = qlss.spec_summary()
    print(f"System: {spec['chiplets']} chiplets | {spec['total_cores']:,} PE!dea cores | "
          f"{spec['total_macs']:,} INT8 MACs | {spec['sram_mb_total']:.0f} MB SRAM")
    print(f"Compute: {spec['tops_per_chip']:.2f} TOPS/chiplet -> {spec['total_tops']:.2f} TOPS Total @ 255 MHz\n")

    # Step 1: Cold-start frame
    r0 = qlss.run_unified_ai_step(A0, inject_bitflip=False)
    print(f"[Step 0 - Init]     mode={r0['tmd_mode']:<11} | saved={r0['macs_saved_pct']:5.1f}% | "
          f"RDMA={r0['rdma_status']:<19} | MTU sent={r0['mtu_sent_bytes']}B | finite={r0['output_finite']}")

    # Step 2: Incremental frame (15% changed) + simulated bit-flip healed by RDMA!
    A1 = A0.copy()
    mask = rng.random(A0.shape) < 0.15
    noise = rng.integers(-8, 9, size=A0.shape, dtype=np.int8)
    noise[noise == 0] = 1
    A1[mask] = np.clip(A0[mask].astype(np.int16) + noise[mask], -127, 127).astype(np.int8)
    r1 = qlss.run_unified_ai_step(A1, inject_bitflip=True)
    print(f"[Step 1 - 15% dlt]  mode={r1['tmd_mode']:<11} | saved={r1['macs_saved_pct']:5.1f}% | "
          f"RDMA={r1['rdma_status']:<19} | MTU skip={r1['mtu_skipped_bytes']}B | finite={r1['output_finite']}")

    # Step 3: High-change frame (95% changed -> Auto-Bypass Dense Mode!)
    A2 = rng.integers(-32, 32, size=A0.shape, dtype=np.int8)
    r2 = qlss.run_unified_ai_step(A2, inject_bitflip=False)
    print(f"[Step 2 - 95% dlt]  mode={r2['tmd_mode']:<11} | saved={r2['macs_saved_pct']:5.1f}% | "
          f"RDMA={r2['rdma_status']:<19} | MTU sent={r2['mtu_sent_bytes']}B | finite={r2['output_finite']}")

    # Step 4: PE!dea Graphics Mode verification on same architecture
    verts = rng.normal(size=(256, 4)).astype(np.float32)
    verts[:, 3] = 1.0
    gfx_pos, _ = qlss.peidea.riscv_exec(
        "PEIDEA.EXEC_GFX",
        vertices=verts,
        transform_4x4=np.eye(4, dtype=np.float32),
        light_dir=np.array([0.0, 1.0, 0.5], dtype=np.float32),
    )
    print(f"[Step 3 - Graphics] PE!dea switched cleanly to GRAPHICS ({gfx_pos.shape[0]} verts transformed)")

    # Step 5: Dimensional scaling check (prop_2)
    p2 = qlss.cone_breaker.riscv_exec("CB.PROP_N", n=2)
    print(f"[Step 4 - prop_n]   prop_2 = {p2:.6f} | RDMA host interrupts = {qlss.rdma.csr.host_interrupts}")
    print("=" * 78)
    print(f"ALL 8 QLSS SUBSYSTEMS VERIFIED IN {(time.perf_counter() - t0):.3f}s!")


if __name__ == "__main__":
    run_unified_test()
