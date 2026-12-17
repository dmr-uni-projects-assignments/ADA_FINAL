"""Isolated two-pass runtime and peak-memory measurement helper."""

from __future__ import annotations

import time
import tracemalloc
from typing import Callable, List, Optional, Tuple

from models import Job, SolveResponse
from physics import build_timeline


def profile_and_build(
    algorithm_name: str,
    solve_fn: Callable[[], List[Optional[Job]]],
    T: int,
    alpha: float,
    h_init: int,
    h_ambient: int,
    h_max: int,
) -> SolveResponse:
    """Measure wall-clock time without tracemalloc overhead, then peak heap separately."""
    was_tracing = tracemalloc.is_tracing()

    if not was_tracing:
        # Pass 1: Pure timing pass (tracemalloc OFF)
        t0 = time.perf_counter()
        actions = solve_fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Pass 2: Isolated memory pass
        tracemalloc.start()
        try:
            _ = solve_fn()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    else:
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        actions = solve_fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()

    total_score, timeline = build_timeline(
        actions,
        T=T,
        alpha=alpha,
        h_init=h_init,
        h_ambient=h_ambient,
        h_max=h_max,
    )

    return SolveResponse(
        algorithm=algorithm_name,
        total_score=total_score,
        execution_time_ms=round(elapsed_ms, 3),
        peak_memory_mb=round(peak_bytes / (1024.0 * 1024.0), 4),
        timeline=timeline,
    )
