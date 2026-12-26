#!/usr/bin/env python3
"""
================================================================================
QLSS Module 2: PE!dea (Reconfigurable AI + Graphics-Only Core) + RISC-V Control
================================================================================
Architecture Overview:
  PE!dea shares a single physical arithmetic/matrix datapath between two
  primary workloads ONLY:
    1. AI Mode (INT8 Tensor / Matrix Multiply-Accumulate)
    2. Graphics Mode (3D Vertex Transform, Dot-Product Lighting, Blending)
  (Mining mode has been permanently removed from the PE!dea specification.)

Key Improvements in This Version:
  1. Single-Cycle Mode Muxing: Lightweight multiplexer reconfigures the exact
     same 4x4/16x16 arithmetic array between INT8 AI and FP32-like graphics
     linear algebra without duplicating silicon multipliers.
  2. Shared Power Gating & Zero-Skip: Reuses zero/delta gating across both AI
     and Graphics pipelines (e.g., skipping dark/back-facing vertices).
  3. Integrated RISC-V Control Core (RV32I + PEIDEA.MODE / PEIDEA.EXEC):
     Tracks mode switches, utilization, and arithmetic reuse across workloads.
================================================================================
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class RISCVPEIdeaCSR:
    """Simulated RISC-V CSRs for the reconfigurable PE!dea core."""
    active_mode: str = "AI"  # strictly "AI" or "GRAPHICS"
    mode_switches: int = 0
    instructions_executed: int = 0
    ai_ops: int = 0
    graphics_ops: int = 0
    skipped_ops: int = 0


class PEIdeaRISCVCore:
    """
    Reconfigurable AI + Graphics-only PE!dea processing element controlled by
    RISC-V custom instructions.
    """

    VALID_MODES = ("AI", "GRAPHICS")

    def __init__(self, macs_per_cycle: int = 256):
        self.macs_per_cycle = macs_per_cycle
        self.csr = RISCVPEIdeaCSR()

    def riscv_exec(self, opcode: str, **kwargs):
        self.csr.instructions_executed += 1

        if opcode == "PEIDEA.MODE":
            mode = kwargs["mode"].upper()
            if mode not in self.VALID_MODES:
                raise ValueError(f"PE!dea only supports {self.VALID_MODES}, got '{mode}'")
            if mode != self.csr.active_mode:
                self.csr.active_mode = mode
                self.csr.mode_switches += 1
            return self.csr.active_mode

        if opcode == "PEIDEA.EXEC_AI":
            if self.csr.active_mode != "AI":
                self.riscv_exec("PEIDEA.MODE", mode="AI")
            return self._exec_ai_int8(kwargs["A"], kwargs["W"])

        if opcode == "PEIDEA.EXEC_GFX":
            if self.csr.active_mode != "GRAPHICS":
                self.riscv_exec("PEIDEA.MODE", mode="GRAPHICS")
            return self._exec_graphics_transform(
                kwargs["vertices"], kwargs["transform_4x4"], kwargs["light_dir"]
            )

        if opcode == "PEIDEA.STAT":
            return {
                "mode": self.csr.active_mode,
                "mode_switches": self.csr.mode_switches,
                "ai_ops": self.csr.ai_ops,
                "graphics_ops": self.csr.graphics_ops,
                "skipped_ops": self.csr.skipped_ops,
                "instructions": self.csr.instructions_executed,
            }

        raise ValueError(f"Unsupported RISC-V opcode: {opcode}")

    def _exec_ai_int8(self, A: np.ndarray, W: np.ndarray) -> np.ndarray:
        """Shared MAC array configured for INT8 AI matrix multiplication."""
        out = A.astype(np.int32) @ W.astype(np.int32)
        total_ops = A.shape[0] * A.shape[1] * W.shape[1] * 2
        self.csr.ai_ops += total_ops
        return out

    def _exec_graphics_transform(
        self, vertices: np.ndarray, transform_4x4: np.ndarray, light_dir: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Shared MAC array re-muxed for 3D vertex transforms and diffuse shading.
        Back-facing/zero-intensity vertices are skipped via !dea-style gating.
        """
        # Transform homogeneous 3D vertices (N, 4) @ (4, 4)
        transformed = vertices @ transform_4x4.T
        n_verts = vertices.shape[0]
        self.csr.graphics_ops += n_verts * 4 * 4 * 2

        # Compute vertex normals dot light direction (diffuse intensity)
        normals = vertices[:, :3]
        norms = np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8
        unit_normals = normals / norms
        l_dir = light_dir / (np.linalg.norm(light_dir) + 1e-8)
        raw_diffuse = unit_normals @ l_dir

        # Zero-gating: skip shading work for back-facing vertices (<= 0)
        skipped = int(np.sum(raw_diffuse <= 0.0))
        self.csr.skipped_ops += skipped * 3
        diffuse = np.maximum(0.0, raw_diffuse)
        self.csr.graphics_ops += (n_verts - skipped) * 3
        return transformed, diffuse


def run_self_test():
    print("=" * 72)
    print("Module 2 Test: PE!dea (AI + Graphics Only) + RISC-V Control Core")
    print("=" * 72)
    rng = np.random.default_rng(7)
    core = PEIdeaRISCVCore(macs_per_cycle=256)

    # 1. Run AI workload
    A = rng.integers(-32, 32, size=(32, 64), dtype=np.int8)
    W = rng.integers(-32, 32, size=(64, 64), dtype=np.int8)
    ai_out = core.riscv_exec("PEIDEA.EXEC_AI", A=A, W=W)

    # 2. Switch dynamically to Graphics workload on the exact same core
    verts = rng.normal(size=(512, 4)).astype(np.float32)
    verts[:, 3] = 1.0
    mat4 = np.eye(4, dtype=np.float32)
    mat4[0, 3] = 1.5
    light = np.array([0.0, 1.0, 0.5], dtype=np.float32)
    gfx_pos, gfx_shade = core.riscv_exec(
        "PEIDEA.EXEC_GFX", vertices=verts, transform_4x4=mat4, light_dir=light
    )

    stats = core.riscv_exec("PEIDEA.STAT")
    print(f"AI Output shape:       {ai_out.shape} (int32), AI Ops: {stats['ai_ops']:,}")
    print(f"Graphics Vertices:     {gfx_pos.shape[0]}, Active GFX Ops: {stats['graphics_ops']:,}")
    print(f"Back-Face Skipped Ops: {stats['skipped_ops']:,}")
    print(f"Mode Switches:         {stats['mode_switches']} (Supported: AI, GRAPHICS only)")
    print(f"RISC-V Instructions:   {stats['instructions']}\n")


if __name__ == "__main__":
    run_self_test()