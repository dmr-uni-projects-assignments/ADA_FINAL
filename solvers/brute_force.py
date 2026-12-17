"""Exact exhaustive backtracking solver with branch pruning (N <= 10)."""  # Module docstring: explains that this solver finds exact optimal schedules using backtracking + pruning, capped at N <= 10.

from __future__ import annotations  # Enables modern type annotations and forward references.

from typing import List, Optional  # Imports `List` and `Optional` type hints.

from models import Job, SolveResponse  # Imports `Job` and `SolveResponse` data models from `models.py`.
from physics import (  # Imports thermal constants, constraint exception, and temperature transition helper.
    DEFAULT_ALPHA,  # Default cooling rate (`0.15`).
    H_AMBIENT,  # Ambient minimum temperature floor (`40`).
    H_INIT,  # Starting temperature at `t = 0` (`40`).
    H_MAX,  # Maximum temperature ceiling (`100`).
    SolverConstraintError,  # Exception raised when input size `N` exceeds `MAX_BRUTE_FORCE_N`.
    next_temp,  # Function computing next temperature after cooling and adding `delta_h`.
)  # Closes import from `physics`.
from solvers._profile import profile_and_build  # Imports helper that times execution, measures memory, and builds a validated `SolveResponse`.

MAX_BRUTE_FORCE_N = 10  # Maximum job count (`N <= 10`) supported by this exact backtracking solver.


def _brute_force_actions(  # Core internal solver using recursive backtracking with branch-and-bound pruning.
    jobs: List[Job],  # List of candidate jobs to schedule.
    T: int,  # Total time budget (`0` to `T`).
    alpha: float,  # Cooling rate factor.
    h_init: int,  # Initial temperature at `t = 0`.
    h_ambient: int,  # Ambient floor temperature.
    h_max: int,  # Maximum temperature ceiling.
) -> List[Optional[Job]]:  # Returns the highest-scoring valid list of `Job` and `None` (`IDLE`) actions.
    n = len(jobs)  # Total number of input jobs (`N`).
    ordered_jobs = sorted(  # Sorts jobs so high-density (high value-per-duration) jobs are explored first.
        jobs,  # Input list of jobs.
        key=lambda j: (-(j.value / j.duration), -j.value, j.duration, j.id),  # Highest `value / duration` first, then highest `value`, shortest `duration`, smallest `id`.
    )  # Closes `sorted(...)`.
    durations = [j.duration for j in ordered_jobs]  # Array of job durations aligned with `ordered_jobs`.
    values = [j.value for j in ordered_jobs]  # Array of job values aligned with `ordered_jobs`.
    deltas = [j.delta_h for j in ordered_jobs]  # Array of job heat deltas aligned with `ordered_jobs`.
    densities = [j.value / j.duration for j in ordered_jobs]  # Array of value-per-time-unit ratios aligned with `ordered_jobs`.

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]  # Precomputed transition table `trans[h][i]`: next temp from `h` after job `i`, or `-1` if `> h_max`.
    cool_table: List[int] = [h_ambient] * (h_max + 1)  # Precomputed idle-cooling table `cool_table[h]`: next temp after 1 `IDLE` tick from `h`.
    for h in range(h_ambient, h_max + 1):  # Iterates over every possible temperature `h` from `h_ambient` to `h_max`.
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)  # Caches temperature after 1 idle step (`delta_h = 0`).
        for i in range(n):  # Loops over each job `i` in `ordered_jobs`.
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)  # Computes temperature after running job `i` from `h`.
            if nh <= h_max:  # Checks if the resulting temperature stays at or below `h_max`.
                trans[h][i] = nh  # Stores valid next temperature; invalid/overheating moves stay `-1`.

    best_score = 0  # Best total score found across all explored valid schedules so far.
    best_indices: List[Optional[int]] = []  # Action index sequence (`int` index into `ordered_jobs`, or `None` for `IDLE`) achieving `best_score`.
    current_path: List[Optional[int]] = []  # Current path of actions along the active recursion branch.

    def upper_bound(used_mask: int, rem_time: int) -> int:  # Fractional knapsack upper bound on extra score achievable in `rem_time` from unused jobs.
        cap = rem_time  # Remaining time capacity for the optimistic bound.
        bound = 0  # Accumulated optimistic value.
        for i in range(n):  # Iterates through `ordered_jobs`, which are already sorted by highest density first.
            if not (used_mask & (1 << i)):  # Only considers jobs not yet used (`bit i == 0`).
                d = durations[i]  # Duration of job `i`.
                if d <= cap:  # If the entire job fits within remaining optimistic capacity `cap`...
                    cap -= d  # ...subtract its duration...
                    bound += values[i]  # ...and add its full value.
                    if cap == 0:  # If time capacity is completely filled...
                        return bound  # ...return upper bound early.
                else:  # Fractional relaxation: take a fraction of job `i` equal to `cap / d`.
                    bound += int(cap * densities[i]) + 1  # Add fractional value plus `+ 1` safety margin so this upper bound never underestimates.
                    return bound  # Stop after fractional fill since capacity `cap` is now exhausted.
        return bound  # Return total bound if all remaining jobs fit within `cap`.

    def dfs(t: int, h: int, used_mask: int, score: int) -> None:  # Recursive depth-first backtracking function exploring valid schedules from `(t, h, used_mask, score)`.
        nonlocal best_score, best_indices  # Allows updating `best_score` and `best_indices` in the enclosing function.

        if score > best_score:  # If current valid partial/complete schedule beats `best_score`...
            best_score = score  # ...record the new highest score...
            best_indices = list(current_path)  # ...and save a copy of `current_path`.

        rem_time = T - t  # Remaining time units available before reaching horizon `T`.
        if rem_time <= 0:  # Base case / time limit reached: no further actions can fit.
            return  # Backtrack up the recursion tree.

        min_d = rem_time + 1  # Shortest duration among unused jobs; initialized above `rem_time`.
        for i in range(n):  # Scans all jobs to find shortest unused job duration.
            if not (used_mask & (1 << i)) and durations[i] < min_d:  # For unused jobs, updates minimum duration.
                min_d = durations[i]  # Sets new shortest remaining duration.

        if min_d > rem_time:  # Feasibility pruning: if not even the shortest remaining job can finish before `T`...
            return  # ...stop exploring this branch (idling wouldn't help either).

        if score + upper_bound(used_mask, rem_time) <= best_score:  # Branch-and-bound pruning: even an optimistic upper bound cannot beat `best_score`.
            return  # Prune this entire subtree immediately.

        t_row = trans[h]  # Precomputed valid next temperatures from current temperature `h`.
        for i in range(n):  # Branch 1..n: try scheduling each unused job `i` next.
            if not (used_mask & (1 << i)):  # Checks job `i` hasn't been scheduled yet in this branch.
                d = durations[i]  # Duration of job `i`.
                if d <= rem_time:  # Checks job `i` finishes within remaining time `rem_time`.
                    nh = t_row[i]  # Looks up next temperature after job `i`.
                    if nh != -1:  # Checks thermal safety (`nh <= h_max`).
                        current_path.append(i)  # Choose: append job index `i` to `current_path`.
                        dfs(t + d, nh, used_mask | (1 << i), score + values[i])  # Explore: recurse with updated time, heat, bitmask, and score.
                        current_path.pop()  # Unchoose (backtrack): remove `i` to restore state before trying the next option.

        if h > h_ambient and (1 + min_d) <= rem_time:  # Idle branch: only try 1 `IDLE` tick if above `h_ambient` and enough time remains afterward for at least one job (`1 + min_d <= rem_time`).
            current_path.append(None)  # Choose: append `None` (`IDLE`) to `current_path`.
            dfs(t + 1, cool_table[h], used_mask, score)  # Explore: advance time by 1, cool temperature via `cool_table[h]`, keep mask and score unchanged.
            current_path.pop()  # Unchoose (backtrack): remove `None`.

    dfs(0, h_init, 0, 0)  # Starts exhaustive search at `t = 0`, temperature `h_init`, empty mask `0`, score `0`.
    return [None if idx is None else ordered_jobs[idx] for idx in best_indices]  # Translates winning indices back into `Job` objects or `None` for idle steps.


def solve_brute_force(  # Public entry point for the `Brute_Force` solver.
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float = DEFAULT_ALPHA,  # Cooling rate factor.
    h_init: int = H_INIT,  # Initial temperature.
    h_ambient: int = H_AMBIENT,  # Ambient floor temperature.
    h_max: int = H_MAX,  # Maximum temperature ceiling.
) -> SolveResponse:  # Returns standardized `SolveResponse`.
    """Find the provably optimal schedule via branch-and-bound backtracking (N <= 10)."""  # Docstring noting optimality and input size limit.
    n = len(jobs)  # Number of jobs (`N`).
    if n > MAX_BRUTE_FORCE_N:  # Enforces the `N <= 10` constraint.
        raise SolverConstraintError(  # Raises `SolverConstraintError` if `N > 10`.
            f"Brute_Force solver supports at most N={MAX_BRUTE_FORCE_N} jobs (received N={n})."  # Informative error message.
        )  # Closes `raise`.

    return profile_and_build(  # Runs `_brute_force_actions` under timing/memory profiling and builds a validated `SolveResponse`.
        algorithm_name="Brute_Force",  # Sets algorithm name to `"Brute_Force"`.
        solve_fn=lambda: _brute_force_actions(  # Zero-arg callable invoking `_brute_force_actions`.
            jobs=jobs,  # Passes `jobs`.
            T=T,  # Passes `T`.
            alpha=alpha,  # Passes `alpha`.
            h_init=h_init,  # Passes `h_init`.
            h_ambient=h_ambient,  # Passes `h_ambient`.
            h_max=h_max,  # Passes `h_max`.
        ),  # Closes lambda.
        T=T,  # Passes `T` for timeline/validation.
        alpha=alpha,  # Passes `alpha` for thermal verification.
        h_init=h_init,  # Passes `h_init` for thermal verification.
        h_ambient=h_ambient,  # Passes `h_ambient` for thermal verification.
        h_max=h_max,  # Passes `h_max` for thermal verification.
    )  # Closes `profile_and_build(...)`.