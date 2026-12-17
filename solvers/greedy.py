"""Local heuristic Greedy baseline solver (scales to N = 1,000+)."""  # Module docstring: explains that this is a fast greedy baseline algorithm.

from __future__ import annotations  # Enables modern type annotations and forward references.

from typing import List, Optional  # Imports `List` and `Optional` type hints.

from models import Job, SolveResponse  # Imports `Job` and `SolveResponse` data structures from `models.py`.
from physics import (  # Imports thermal constants and transition helper from `physics.py`.
    DEFAULT_ALPHA,  # Default cooling rate (`0.15`).
    H_AMBIENT,  # Ambient temperature floor (`40`).
    H_INIT,  # Initial temperature (`40`).
    H_MAX,  # Maximum allowed temperature (`100`).
    next_temp,  # Function computing temperature after cooling and adding `delta_h`.
)  # Closes import from `physics`.
from solvers._profile import profile_and_build  # Imports helper that measures runtime/memory and builds a validated `SolveResponse`.


def greedy_actions(  # Defines the core greedy scheduling function returning a list of actions (`Job` or `None` for `IDLE`).
    jobs: List[Job],  # List of candidate jobs to schedule.
    T: int,  # Total time budget (`0` to `T`).
    alpha: float = DEFAULT_ALPHA,  # Cooling factor.
    h_init: int = H_INIT,  # Starting temperature.
    h_ambient: int = H_AMBIENT,  # Ambient floor temperature.
    h_max: int = H_MAX,  # Maximum safe temperature ceiling.
) -> List[Optional[Job]]:  # Returns ordered sequence of `Job` instances or `None` (representing 1 step of `IDLE`).
    """Compute Greedy action sequence (reusable as an initial lower bound)."""  # Docstring noting this can also seed other algorithms as a lower bound.
    n = len(jobs)  # Total number of jobs (`N`).
    unscheduled = set(range(n))  # Set of indices (`0..n-1`) for jobs that have not been scheduled yet.
    t = 0  # Current simulation time (`t` starts at `0`).
    h = h_init  # Current system temperature (`h` starts at `h_init`).
    actions: List[Optional[Job]] = []  # Accumulates the chosen actions (`Job` or `None`) in chronological order.

    while t < T:  # Repeats decision-making until current time `t` reaches the time limit `T`.
        rem_time = T - t  # Remaining time units available before hitting `T`.
        best_idx: Optional[int] = None  # Tracks index in `jobs` of the best feasible job found for the current moment; `None` means no job fits/is safe.
        best_key = None  # Tracks the comparison tuple ("key") of the best candidate so far (smaller tuple = better).

        for idx in unscheduled:  # Scans every job that hasn't been scheduled yet.
            job = jobs[idx]  # Gets the `Job` object at index `idx`.
            if job.duration > rem_time:  # Feasibility check 1 (time): skips if finishing this job would exceed `T`.
                continue  # Move to next unscheduled job.
            h_next = next_temp(h, job.delta_h, alpha=alpha, h_ambient=h_ambient)  # Simulates temperature if this job runs right now.
            if h_next > h_max:  # Feasibility check 2 (thermal): skips if this job would push temperature above `h_max`.
                continue  # Move to next unscheduled job.
            candidate_key = (  # Builds a tuple priority key; Python compares tuples element-by-element (lexicographically, smallest wins).
                -job.value,  # 1st priority: highest `job.value` first (negated because smaller tuple wins).
                -(job.value / job.duration),  # 2nd priority (tie-breaker): highest value-per-unit-time ratio (`value / duration`) first.
                job.delta_h,  # 3rd priority (tie-breaker): lowest `delta_h` (least heat / most cooling) first.
                job.id,  # 4th priority (deterministic tie-breaker): smallest `job.id` first.
            )  # Closes `candidate_key` tuple.
            if best_key is None or candidate_key < best_key:  # Checks if this is the first valid candidate or strictly beats the current best.
                best_key = candidate_key  # Updates `best_key` to this candidate's tuple.
                best_idx = idx  # Updates `best_idx` to this candidate's index.

        if best_idx is not None:  # Case 1: at least one valid, safe job can start at time `t`.
            chosen = jobs[best_idx]  # Retrieves the chosen `Job`.
            unscheduled.remove(best_idx)  # Removes the job from `unscheduled` so it can never be scheduled again.
            actions.append(chosen)  # Appends the chosen job to the action sequence.
            h = next_temp(h, chosen.delta_h, alpha=alpha, h_ambient=h_ambient)  # Updates current temperature after running `chosen`.
            t += chosen.duration  # Advances current time `t` by `chosen.duration`.
        else:  # Case 2: no unscheduled job fits in `rem_time` without exceeding `h_max` (so the system idles for 1 tick).
            actions.append(None)  # Appends `None` to represent one `IDLE` time step.
            h = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)  # Updates temperature with `delta_h = 0` (allows natural cooling).
            t += 1  # Advances time by 1 unit for the `IDLE` step.

    return actions  # Returns the full list of `Job` and `None` actions.


def solve_greedy(  # Public entry point that runs `greedy_actions` and wraps the result in a `SolveResponse`.
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float = DEFAULT_ALPHA,  # Cooling rate.
    h_init: int = H_INIT,  # Initial temperature.
    h_ambient: int = H_AMBIENT,  # Ambient temperature floor.
    h_max: int = H_MAX,  # Maximum temperature limit.
) -> SolveResponse:  # Returns a standardized `SolveResponse` with score, timing, memory, and timeline.
    """Select the highest-value thermally feasible job at each step, emitting IDLE otherwise."""  # Docstring summarizing greedy selection policy.
    return profile_and_build(  # Delegates profiling, timeline construction, validation, and response packaging to `_profile.py`.
        algorithm_name="Greedy",  # Labels the solver output as `"Greedy"`.
        solve_fn=lambda: greedy_actions(  # Zero-argument lambda wrapping `greedy_actions` so `profile_and_build` can time/profile it.
            jobs=jobs,  # Passes `jobs`.
            T=T,  # Passes `T`.
            alpha=alpha,  # Passes `alpha`.
            h_init=h_init,  # Passes `h_init`.
            h_ambient=h_ambient,  # Passes `h_ambient`.
            h_max=h_max,  # Passes `h_max`.
        ),  # Closes lambda.
        T=T,  # Passes `T` for timeline/validation checks.
        alpha=alpha,  # Passes `alpha` for thermal verification.
        h_init=h_init,  # Passes `h_init` for thermal verification.
        h_ambient=h_ambient,  # Passes `h_ambient` for thermal verification.
        h_max=h_max,  # Passes `h_max` for thermal verification.
    )  # Closes `profile_and_build(...)`.