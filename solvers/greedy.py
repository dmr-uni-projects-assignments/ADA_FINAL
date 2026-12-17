"""Local heuristic Greedy baseline solver (scales to N = 1,000+)."""

from __future__ import annotations

from typing import List, Optional

from models import Job, SolveResponse
from physics import (
    DEFAULT_ALPHA,
    H_AMBIENT,
    H_INIT,
    H_MAX,
    next_temp,
)
from solvers._profile import profile_and_build


def greedy_actions(
    jobs: List[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> List[Optional[Job]]:
    """Compute Greedy action sequence (reusable as an initial lower bound)."""
    n = len(jobs)
    unscheduled = set(range(n))
    t = 0
    h = h_init
    actions: List[Optional[Job]] = []

    while t < T:
        rem_time = T - t
        best_idx: Optional[int] = None
        best_key = None

        for idx in unscheduled:
            job = jobs[idx]
            if job.duration > rem_time:
                continue
            h_next = next_temp(h, job.delta_h, alpha=alpha, h_ambient=h_ambient)
            if h_next > h_max:
                continue
            candidate_key = (
                -job.value,
                -(job.value / job.duration),
                job.delta_h,
                job.id,
            )
            if best_key is None or candidate_key < best_key:
                best_key = candidate_key
                best_idx = idx

        if best_idx is not None:
            chosen = jobs[best_idx]
            unscheduled.remove(best_idx)
            actions.append(chosen)
            h = next_temp(h, chosen.delta_h, alpha=alpha, h_ambient=h_ambient)
            t += chosen.duration
        else:
            actions.append(None)
            h = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)
            t += 1

    return actions


def solve_greedy(
    jobs: List[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> SolveResponse:
    """Select the highest-value thermally feasible job at each step, emitting IDLE otherwise."""
    return profile_and_build(
        algorithm_name="Greedy",
        solve_fn=lambda: greedy_actions(
            jobs=jobs,
            T=T,
            alpha=alpha,
            h_init=h_init,
            h_ambient=h_ambient,
            h_max=h_max,
        ),
        T=T,
        alpha=alpha,
        h_init=h_init,
        h_ambient=h_ambient,
        h_max=h_max,
    )
