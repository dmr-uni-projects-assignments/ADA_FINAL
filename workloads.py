"""Built-in benchmark workloads for WindJob."""

from __future__ import annotations

import random
from typing import Dict, List

from models import Job, WorkloadPreset


def _build_thermal_trap() -> WorkloadPreset:
    """N=12, T=25 workload engineered so Greedy overheats early while DP/D&C win decisively."""
    jobs = [
        Job(id=0,  name="Monolith-FP32-Pretrain",  duration=4, value=215, delta_h=36),
        Job(id=1,  name="MegaCluster-AllReduce",   duration=4, value=215, delta_h=36),
        Job(id=2,  name="FlashAttn-Kernel-Burst",  duration=2, value=175, delta_h=27),
        Job(id=3,  name="TensorCore-GEMM-Pack",    duration=2, value=172, delta_h=26),
        Job(id=4,  name="KV-Cache-Quantizer",      duration=2, value=168, delta_h=25),
        Job(id=5,  name="Speculative-Decode-Step", duration=2, value=165, delta_h=24),
        Job(id=6,  name="MoE-Router-Dispatch",     duration=2, value=162, delta_h=23),
        Job(id=7,  name="Gradient-Bucket-Sync",    duration=2, value=158, delta_h=22),
        Job(id=8,  name="Cryo-Loop-Purge",         duration=2, value=60,  delta_h=-18),
        Job(id=9,  name="NVMe-Wal-Checkpoint",     duration=2, value=58,  delta_h=-14),
        Job(id=10, name="Async-Metrics-Flush",     duration=1, value=42,  delta_h=-6),
        Job(id=11, name="L2-Prefetch-Warmup",      duration=2, value=78,  delta_h=4),
    ]
    return WorkloadPreset(
        id="thermal_trap",
        name="Thermal Trap",
        description=(
            "N=12, T=25 — Greedy grabs high-value, high-heat bait jobs (+36°C) early, "
            "saturates thermal headroom, and loses decisively to Bitmask DP & Job-Pool D&C."
        ),
        T=25,
        alpha=0.15,
        jobs=jobs,
    )


def _build_balanced_cluster() -> WorkloadPreset:
    """N=14, T=30 realistic mixed AI training and inference queue."""
    jobs = [
        Job(id=0,  name="Transformer-70B-Step",   duration=4, value=210, delta_h=34),
        Job(id=1,  name="ViT-Huge-Contrastive",   duration=3, value=165, delta_h=28),
        Job(id=2,  name="Whisper-Large-Batch",    duration=3, value=150, delta_h=22),
        Job(id=3,  name="Llama-8B-LoRA-Tune",     duration=3, value=142, delta_h=19),
        Job(id=4,  name="vLLM-Continuous-Batch",  duration=2, value=118, delta_h=14),
        Job(id=5,  name="ONNX-Quant-Calibration", duration=2, value=105, delta_h=11),
        Job(id=6,  name="VectorDB-HNSW-Merge",    duration=2, value=96,  delta_h=8),
        Job(id=7,  name="Tokenizer-Shard-Prep",   duration=2, value=84,  delta_h=3),
        Job(id=8,  name="Parquet-Stream-Decode",  duration=2, value=78,  delta_h=-4),
        Job(id=9,  name="S3-Checkpoint-Upload",   duration=2, value=70,  delta_h=-10),
        Job(id=10, name="ECC-Memory-Scrub",       duration=1, value=45,  delta_h=-14),
        Job(id=11, name="Liquid-Loop-Boost",      duration=2, value=62,  delta_h=-20),
        Job(id=12, name="Triton-Autotune-Grid",   duration=3, value=156, delta_h=25),
        Job(id=13, name="Reward-Model-Scoring",   duration=2, value=112, delta_h=16),
    ]
    return WorkloadPreset(
        id="balanced_cluster",
        name="Balanced Cluster",
        description="N=14, T=30 — Realistic mixed GPU training, inference, and I/O cooling queue.",
        T=30,
        alpha=0.15,
        jobs=jobs,
    )


def _build_dc_showcase() -> WorkloadPreset:
    """N=26, T=45 workload beyond exact Bitmask DP (N <= 16), showcasing Job-Pool D&C."""
    rng = random.Random(2026)
    templates = [
        ("H100-Tensor-Burst", 3, 185, 32),
        ("AllGather-Ring", 3, 170, 28),
        ("FlashDecode-Batch", 2, 132, 21),
        ("FP8-Matmul-Sweep", 2, 125, 18),
        ("KV-Offload-Sync", 2, 92, 6),
        ("Telemetry-Compact", 1, 52, -5),
        ("Cryo-Pump-Cycle", 2, 68, -16),
    ]
    jobs: List[Job] = []
    for i in range(26):
        base_name, base_d, base_v, base_dh = templates[i % len(templates)]
        d = max(1, min(5, base_d + rng.choice([-1, 0, 0, 1])))
        v = max(30, base_v + rng.randint(-18, 22))
        dh = max(-25, min(40, base_dh + rng.randint(-4, 5)))
        jobs.append(Job(id=i, name=f"{base_name}-{i:02d}", duration=d, value=v, delta_h=dh))

    return WorkloadPreset(
        id="dc_showcase",
        name="D&C Scale Showcase",
        description=(
            "N=26, T=45 — Exceeds exact Bitmask DP's N<=16 bound; demonstrates exact "
            "Job-Pool D&C split-merge outperforming Greedy."
        ),
        T=45,
        alpha=0.15,
        jobs=jobs,
    )


def _build_stress_test() -> WorkloadPreset:
    """N=100, T=120 benchmark demonstrating graceful Beam Search (B=200) scaling."""
    rng = random.Random(42)
    prefixes = [
        "Train-Shard",
        "Infer-Batch",
        "Kernel-Opt",
        "Index-Build",
        "Wal-Flush",
        "Cool-Cycle",
    ]
    jobs: List[Job] = []
    for i in range(100):
        d = rng.randint(1, 5)
        dh = rng.randint(-20, 38)
        v = max(25, d * rng.randint(35, 65) + max(0, dh) * 2 + rng.randint(-15, 25))
        jobs.append(
            Job(
                id=i,
                name=f"{prefixes[i % len(prefixes)]}-{i:03d}",
                duration=d,
                value=v,
                delta_h=dh,
            )
        )

    return WorkloadPreset(
        id="stress_test",
        name="Stress Test",
        description="N=100, T=120 — High-scale queue demonstrating Beam Search (B=200) scaling.",
        T=120,
        alpha=0.15,
        jobs=jobs,
    )


WORKLOAD_PRESETS: Dict[str, WorkloadPreset] = {
    preset.id: preset
    for preset in [
        _build_thermal_trap(),
        _build_balanced_cluster(),
        _build_dc_showcase(),
        _build_stress_test(),
    ]
}


def get_all_presets() -> List[WorkloadPreset]:
    """Return all built-in preset workloads in presentation order."""
    return list(WORKLOAD_PRESETS.values())
