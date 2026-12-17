"""Built-in benchmark workloads for WindJob."""  # Module docstring describing the purpose of this file: defining test/benchmark datasets.

from __future__ import annotations  # Enables modern type annotations and forward references.

import random  # Imports Python's pseudo-random number generator module for reproducible synthetic test data.
from typing import Dict, List  # Imports typing helpers for dictionaries and lists.

from models import Job, WorkloadPreset  # Imports `Job` and `WorkloadPreset` data models from `models.py`.


def _build_thermal_trap() -> WorkloadPreset:  # Helper function (leading `_` = internal/private convention) that builds the `"thermal_trap"` preset.
    """N=12, T=25 workload engineered so Greedy overheats early while DP/D&C win decisively."""  # Docstring explaining the purpose of this test case.
    jobs = [  # Starts a list of 12 `Job` instances (`N = 12`).
        Job(id=0,  name="Monolith-FP32-Pretrain",  duration=4, value=215, delta_h=36),  # High-value, long, very hot job (+36 heat) — classic greedy bait.
        Job(id=1,  name="MegaCluster-AllReduce",   duration=4, value=215, delta_h=36),  # Another high-value, long, very hot job (+36 heat).
        Job(id=2,  name="FlashAttn-Kernel-Burst",  duration=2, value=175, delta_h=27),  # Medium duration (2), high value (175), high heat (+27).
        Job(id=3,  name="TensorCore-GEMM-Pack",    duration=2, value=172, delta_h=26),  # Similar high-value, high-heat job (+26).
        Job(id=4,  name="KV-Cache-Quantizer",      duration=2, value=168, delta_h=25),  # High value (168), high heat (+25).
        Job(id=5,  name="Speculative-Decode-Step", duration=2, value=165, delta_h=24),  # High value (165), high heat (+24).
        Job(id=6,  name="MoE-Router-Dispatch",     duration=2, value=162, delta_h=23),  # High value (162), high heat (+23).
        Job(id=7,  name="Gradient-Bucket-Sync",    duration=2, value=158, delta_h=22),  # High value (158), high heat (+22).
        Job(id=8,  name="Cryo-Loop-Purge",         duration=2, value=60,  delta_h=-18),  # Low value (60), but cools the system (`delta_h = -18`).
        Job(id=9,  name="NVMe-Wal-Checkpoint",     duration=2, value=58,  delta_h=-14),  # Low value (58), also cools the system (`delta_h = -14`).
        Job(id=10, name="Async-Metrics-Flush",     duration=1, value=42,  delta_h=-6),  # Short (1), low value (42), mild cooling (`delta_h = -6`).
        Job(id=11, name="L2-Prefetch-Warmup",      duration=2, value=78,  delta_h=4),  # Moderate value (78) with slight warming (`delta_h = +4`).
    ]  # Closes the `jobs` list.
    return WorkloadPreset(  # Constructs and returns a `WorkloadPreset` object for this benchmark.
        id="thermal_trap",  # Unique identifier used to look up this preset.
        name="Thermal Trap",  # Display name shown in the UI/API.
        description=(  # Multi-line string explaining why this workload challenges greedy algorithms.
            "N=12, T=25 — Greedy grabs high-value, high-heat bait jobs (+36°C) early, "  # Notes how greedy gets lured by big immediate value/heat.
            "saturates thermal headroom, and loses decisively to Bitmask DP & Job-Pool D&C."  # Notes that DP and D&C plan ahead / combine cooling & hot jobs better.
        ),  # Closes `description`.
        T=25,  # Total time budget `T = 25`.
        alpha=0.15,  # Cooling rate `alpha = 0.15` (15% cooling per step).
        jobs=jobs,  # Attaches the 12 jobs created above.
    )  # Closes `WorkloadPreset(...)`.


def _build_balanced_cluster() -> WorkloadPreset:  # Helper function that constructs the `"balanced_cluster"` preset.
    """N=14, T=30 realistic mixed AI training and inference queue."""  # Docstring describing a moderate-size mixed workload (`N=14, T=30`).
    jobs = [  # Starts a list of 14 `Job` objects with varied durations, values, and `delta_h` values.
        Job(id=0,  name="Transformer-70B-Step",   duration=4, value=210, delta_h=34),  # Heavy training step: duration 4, value 210, heat +34.
        Job(id=1,  name="ViT-Huge-Contrastive",   duration=3, value=165, delta_h=28),  # Vision training job: duration 3, value 165, heat +28.
        Job(id=2,  name="Whisper-Large-Batch",    duration=3, value=150, delta_h=22),  # Speech batch job: duration 3, value 150, heat +22.
        Job(id=3,  name="Llama-8B-LoRA-Tune",     duration=3, value=142, delta_h=19),  # Fine-tuning job: duration 3, value 142, heat +19.
        Job(id=4,  name="vLLM-Continuous-Batch",  duration=2, value=118, delta_h=14),  # Inference batch job: duration 2, value 118, heat +14.
        Job(id=5,  name="ONNX-Quant-Calibration", duration=2, value=105, delta_h=11),  # Quantization job: duration 2, value 105, heat +11.
        Job(id=6,  name="VectorDB-HNSW-Merge",    duration=2, value=96,  delta_h=8),  # Index merge job: duration 2, value 96, heat +8.
        Job(id=7,  name="Tokenizer-Shard-Prep",   duration=2, value=84,  delta_h=3),  # Preprocessing job: duration 2, value 84, heat +3.
        Job(id=8,  name="Parquet-Stream-Decode",  duration=2, value=78,  delta_h=-4),  # Decoding job with slight cooling: heat -4.
        Job(id=9,  name="S3-Checkpoint-Upload",   duration=2, value=70,  delta_h=-10),  # I/O upload job with cooling: heat -10.
        Job(id=10, name="ECC-Memory-Scrub",       duration=1, value=45,  delta_h=-14),  # Short memory scrub with strong cooling: heat -14.
        Job(id=11, name="Liquid-Loop-Boost",      duration=2, value=62,  delta_h=-20),  # Cooling loop job: duration 2, value 62, heat -20.
        Job(id=12, name="Triton-Autotune-Grid",   duration=3, value=156, delta_h=25),  # Kernel tuning job: duration 3, value 156, heat +25.
        Job(id=13, name="Reward-Model-Scoring",   duration=2, value=112, delta_h=16),  # Scoring job: duration 2, value 112, heat +16.
    ]  # Closes `jobs` list.
    return WorkloadPreset(  # Returns the `WorkloadPreset` for `"balanced_cluster"`.
        id="balanced_cluster",  # Preset ID string.
        name="Balanced Cluster",  # Human-readable preset name.
        description="N=14, T=30 — Realistic mixed GPU training, inference, and I/O cooling queue.",  # Summary of the scenario.
        T=30,  # Time horizon `T = 30`.
        alpha=0.15,  # Cooling rate `alpha = 0.15`.
        jobs=jobs,  # List of 14 jobs.
    )  # Closes `WorkloadPreset(...)`.


def _build_dc_showcase() -> WorkloadPreset:  # Helper function building the `"dc_showcase"` preset (`N=26, T=45`).
    """N=26, T=45 workload beyond exact Bitmask DP (N <= 16), showcasing Job-Pool D&C."""  # Docstring noting `N=26` exceeds exact Bitmask DP's `N <= 16` limit.
    rng = random.Random(2026)  # Creates a seeded RNG (`seed=2026`) so generated jobs are deterministic across runs.
    templates = [  # Base job patterns `(name, duration, value, delta_h)` that get lightly jittered below.
        ("H100-Tensor-Burst", 3, 185, 32),  # Hot compute burst template.
        ("AllGather-Ring", 3, 170, 28),  # Collective communication hot template.
        ("FlashDecode-Batch", 2, 132, 21),  # Inference batch template.
        ("FP8-Matmul-Sweep", 2, 125, 18),  # Matrix multiply template.
        ("KV-Offload-Sync", 2, 92, 6),  # Offload sync template with mild heat increase.
        ("Telemetry-Compact", 1, 52, -5),  # Short telemetry task with mild cooling.
        ("Cryo-Pump-Cycle", 2, 68, -16),  # Cooling cycle template (`delta_h = -16`).
    ]  # Closes `templates` list.
    jobs: List[Job] = []  # Initializes empty list to hold 26 generated `Job` instances.
    for i in range(26):  # Loops `i` from `0` to `25` (`N = 26` jobs total).
        base_name, base_d, base_v, base_dh = templates[i % len(templates)]  # Picks a template cyclically using modulo (`i % 7`).
        d = max(1, min(5, base_d + rng.choice([-1, 0, 0, 1])))  # Perturbs duration by `-1`, `0`, or `+1` (more `0`s), clamped to `[1, 5]`.
        v = max(30, base_v + rng.randint(-18, 22))  # Perturbs value by a random integer in `[-18, 22]`, clamped to at least `30`.
        dh = max(-25, min(40, base_dh + rng.randint(-4, 5)))  # Perturbs `delta_h` by `[-4, 5]`, clamped to valid range `[-25, 40]`.
        jobs.append(Job(id=i, name=f"{base_name}-{i:02d}", duration=d, value=v, delta_h=dh))  # Creates and appends `Job` with zero-padded ID suffix (`00`..`25`).

    return WorkloadPreset(  # Returns the `WorkloadPreset` for `"dc_showcase"`.
        id="dc_showcase",  # Preset ID string.
        name="D&C Scale Showcase",  # Display name highlighting Divide & Conquer scaling.
        description=(  # Explains the algorithm trade-off demonstrated by this preset.
            "N=26, T=45 — Exceeds exact Bitmask DP's N<=16 bound; demonstrates exact "  # Notes why Bitmask DP isn't used here (`2^26` states is too large).
            "Job-Pool D&C split-merge outperforming Greedy."  # Notes that Job-Pool D&C beats Greedy here.
        ),  # Closes `description`.
        T=45,  # Time budget `T = 45`.
        alpha=0.15,  # Cooling rate `alpha = 0.15`.
        jobs=jobs,  # List of 26 generated jobs.
    )  # Closes `WorkloadPreset(...)`.


def _build_stress_test() -> WorkloadPreset:  # Helper function building the `"stress_test"` preset (`N=100, T=120`).
    """N=100, T=120 benchmark demonstrating graceful Beam Search (B=200) scaling."""  # Docstring describing a large-scale benchmark (`N=100, T=120`).
    rng = random.Random(42)  # Creates a seeded RNG (`seed=42`) for reproducible large-workload generation.
    prefixes = [  # Name prefixes for synthetic jobs.
        "Train-Shard",  # Training shard prefix.
        "Infer-Batch",  # Inference batch prefix.
        "Kernel-Opt",  # Kernel optimization prefix.
        "Index-Build",  # Index build prefix.
        "Wal-Flush",  # Write-ahead log flush prefix.
        "Cool-Cycle",  # Cooling cycle prefix.
    ]  # Closes `prefixes` list.
    jobs: List[Job] = []  # Initializes empty list for 100 jobs.
    for i in range(100):  # Loops `i` from `0` to `99` (`N = 100` jobs).
        d = rng.randint(1, 5)  # Picks random integer duration in `[1, 5]`.
        dh = rng.randint(-20, 38)  # Picks random integer `delta_h` in `[-20, 38]`.
        v = max(25, d * rng.randint(35, 65) + max(0, dh) * 2 + rng.randint(-15, 25))  # Computes value loosely proportional to duration & positive heat, with noise, floored at `25`.
        jobs.append(  # Appends the generated `Job` to `jobs`.
            Job(  # Instantiates `Job`.
                id=i,  # Unique ID `0..99`.
                name=f"{prefixes[i % len(prefixes)]}-{i:03d}",  # Cycles through prefixes and formats ID with 3 digits (`000`..`099`).
                duration=d,  # Sets duration.
                value=v,  # Sets computed value.
                delta_h=dh,  # Sets `delta_h`.
            )  # Closes `Job(...)`.
        )  # Closes `jobs.append(...)`.

    return WorkloadPreset(  # Returns the `WorkloadPreset` for `"stress_test"`.
        id="stress_test",  # Preset ID string.
        name="Stress Test",  # Display name for the large benchmark.
        description="N=100, T=120 — High-scale queue demonstrating Beam Search (B=200) scaling.",  # Explains that Beam Search (`beam_width = B = 200`) handles large `N`.
        T=120,  # Time budget `T = 120`.
        alpha=0.15,  # Cooling rate `alpha = 0.15`.
        jobs=jobs,  # List of 100 generated jobs.
    )  # Closes `WorkloadPreset(...)`.


WORKLOAD_PRESETS: Dict[str, WorkloadPreset] = {  # Dictionary mapping preset ID strings to `WorkloadPreset` objects.
    preset.id: preset  # Key is `preset.id`, value is the `WorkloadPreset` instance.
    for preset in [  # Comprehension iterating over the four built-in presets.
        _build_thermal_trap(),  # Includes Thermal Trap (`N=12, T=25`).
        _build_balanced_cluster(),  # Includes Balanced Cluster (`N=14, T=30`).
        _build_dc_showcase(),  # Includes D&C Scale Showcase (`N=26, T=45`).
        _build_stress_test(),  # Includes Stress Test (`N=100, T=120`).
    ]  # Closes list comprehension.
}  # Closes `WORKLOAD_PRESETS` dict.


def get_all_presets() -> List[WorkloadPreset]:  # Helper returning all presets in a fixed order.
    """Return all built-in preset workloads in presentation order."""  # Docstring explaining ordering matches presentation flow.
    return list(WORKLOAD_PRESETS.values())  # Converts dictionary values (Python dicts preserve insertion order) into a `List`.