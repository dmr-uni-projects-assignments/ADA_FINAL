"""Exact exhaustive backtracking solver with branch pruning (N <= 10)."""

from __future__ import annotations

from typing import List, Optional

from models import Job, SolveResponse
from physics import (
    DEFAULT_ALPHA,
    H_AMBIENT,
    H_INIT,
    H_MAX,
    SolverConstraintError,
    next_temp,
)
from solvers._profile import profile_and_build

MAX_BRUTE_FORCE_N = 10


def _brute_force_actions(
    jobs: List[Job],
    T: int,
    alpha: float,
    h_init: int,
    h_ambient: int,
    h_max: int,
) -> List[Optional[Job]]:
    n = len(jobs)
    ordered_jobs = sorted(
        jobs,
        key=lambda j: (-(j.value / j.duration), -j.value, j.duration, j.id),
    )
    durations = [j.duration for j in ordered_jobs]
    values = [j.value for j in ordered_jobs]
    deltas = [j.delta_h for j in ordered_jobs]
    densities = [j.value / j.duration for j in ordered_jobs]

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]
    cool_table: List[int] = [h_ambient] * (h_max + 1)
    for h in range(h_ambient, h_max + 1):
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)
        for i in range(n):
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)
            if nh <= h_max:
                trans[h][i] = nh

    best_score = 0
    best_indices: List[Optional[int]] = []
    current_path: List[Optional[int]] = []

    def upper_bound(used_mask: int, rem_time: int) -> int:
        cap = rem_time
        bound = 0
        for i in range(n):
            if not (used_mask & (1 << i)):
                d = durations[i]
                if d <= cap:
                    cap -= d
                    bound += values[i]
                    if cap == 0:
                        return bound
                else:
                    bound += int(cap * densities[i]) + 1
                    return bound
        return bound

    def dfs(t: int, h: int, used_mask: int, score: int) -> None:
        nonlocal best_score, best_indices

        if score > best_score:
            best_score = score
            best_indices = list(current_path)

        rem_time = T - t
        if rem_time <= 0:
            return

        min_d = rem_time + 1
        for i in range(n):
            if not (used_mask & (1 << i)) and durations[i] < min_d:
                min_d = durations[i]

        if min_d > rem_time:
            return

        if score + upper_bound(used_mask, rem_time) <= best_score:
            return

        t_row = trans[h]
        for i in range(n):
            if not (used_mask & (1 << i)):
                d = durations[i]
                if d <= rem_time:
                    nh = t_row[i]
                    if nh != -1:
                        current_path.append(i)
                        dfs(t + d, nh, used_mask | (1 << i), score + values[i])
                        current_path.pop()

        if h > h_ambient and (1 + min_d) <= rem_time:
            current_path.append(None)
            dfs(t + 1, cool_table[h], used_mask, score)
            current_path.pop()

    dfs(0, h_init, 0, 0)
    return [None if idx is None else ordered_jobs[idx] for idx in best_indices]


def solve_brute_force(
    jobs: List[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> SolveResponse:
    """Find the provably optimal schedule via branch-and-bound backtracking (N <= 10)."""
    n = len(jobs)
    if n > MAX_BRUTE_FORCE_N:
        raise SolverConstraintError(
            f"Brute_Force solver supports at most N={MAX_BRUTE_FORCE_N} jobs (received N={n})."
        )

    return profile_and_build(
        algorithm_name="Brute_Force",
        solve_fn=lambda: _brute_force_actions(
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
