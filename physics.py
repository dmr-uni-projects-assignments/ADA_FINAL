"""Thermal state transition physics and schedule invariant verification."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from models import Job, SolveResponse, TimelineStep

H_AMBIENT: int = 40
H_INIT: int = 40
H_MAX: int = 100
DEFAULT_ALPHA: float = 0.15


class SolverConstraintError(ValueError):
    """Raised when a solver is invoked outside its supported domain (e.g., Brute-Force N > 10)."""


class ScheduleInvariantError(AssertionError):
    """Raised when a generated schedule violates a mandatory mathematical invariant."""


def next_temp(
    h_prev: int,
    delta_h: int,
    alpha: float = DEFAULT_ALPHA,
    h_ambient: int = H_AMBIENT,
) -> int:
    """Compute Newton's cooling thermal transition:

    h_m = max(H_ambient, floor(h_{m-1} * (1 - alpha)) + delta_h)
    """
    cooled = math.floor(round(h_prev * (1.0 - alpha), 9))
    return max(h_ambient, cooled + delta_h)


def build_timeline(
    actions: Sequence[Optional[Job]],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> Tuple[int, List[TimelineStep]]:
    """Convert an ordered sequence of Job / None (IDLE) actions into a verified timeline."""
    t = 0
    h = h_init
    total_score = 0
    seen_ids = set()
    timeline: List[TimelineStep] = []

    for idx, item in enumerate(actions, start=1):
        if item is None:
            duration = 1
            value = 0
            delta_h = 0
            action_label = "IDLE"
        else:
            if item.id in seen_ids:
                raise ScheduleInvariantError(f"Duplicate job in schedule: JOB_{item.id}")
            seen_ids.add(item.id)
            duration = item.duration
            value = item.value
            delta_h = item.delta_h
            action_label = f"JOB_{item.id}"

        if t + duration > T:
            raise ScheduleInvariantError(
                f"Time invariant violated at step {idx}: {t} + {duration} > {T}"
            )

        h_after = next_temp(h, delta_h, alpha=alpha, h_ambient=h_ambient)
        if h_after > h_max:
            raise ScheduleInvariantError(
                f"Thermal invariant violated at step {idx} ({action_label}): {h_after} > {h_max}"
            )

        timeline.append(
            TimelineStep(
                step=idx,
                start_t=t,
                end_t=t + duration,
                action=action_label,
                value=value,
                heat_before=h,
                heat_after=h_after,
            )
        )
        t += duration
        h = h_after
        total_score += value

    return total_score, timeline


def validate_schedule(
    response: SolveResponse,
    jobs: Sequence[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> None:
    """Strictly verify all state invariants and JSON contract fields on a SolveResponse."""
    job_map: Dict[int, Job] = {j.id: j for j in jobs}
    seen_job_ids = set()
    expected_t = 0
    expected_h = h_init
    computed_score = 0

    for idx, step in enumerate(response.timeline, start=1):
        if step.step != idx:
            raise ScheduleInvariantError(f"Expected step={idx}, got step={step.step}")
        if step.start_t != expected_t:
            raise ScheduleInvariantError(
                f"Non-contiguous start_t at step {idx}: expected {expected_t}, got {step.start_t}"
            )
        if step.heat_before != expected_h:
            raise ScheduleInvariantError(
                f"Thermal continuity mismatch at step {idx}: expected heat_before={expected_h}, got {step.heat_before}"
            )

        if step.action == "IDLE":
            duration = 1
            value = 0
            delta_h = 0
        elif step.action.startswith("JOB_"):
            try:
                job_id = int(step.action.split("_", 1)[1])
            except ValueError as exc:
                raise ScheduleInvariantError(f"Malformed action label: {step.action}") from exc
            if job_id not in job_map:
                raise ScheduleInvariantError(f"Unknown job ID referenced: {step.action}")
            if job_id in seen_job_ids:
                raise ScheduleInvariantError(f"No-Duplicate invariant violated: {step.action}")
            seen_job_ids.add(job_id)
            job = job_map[job_id]
            duration = job.duration
            value = job.value
            delta_h = job.delta_h
        else:
            raise ScheduleInvariantError(f"Invalid action label: {step.action}")

        if step.end_t != step.start_t + duration:
            raise ScheduleInvariantError(
                f"Duration mismatch at step {idx}: expected end_t={step.start_t + duration}, got {step.end_t}"
            )
        if step.end_t > T:
            raise ScheduleInvariantError(
                f"Time invariant violated at step {idx}: end_t={step.end_t} > T={T}"
            )
        if step.value != value:
            raise ScheduleInvariantError(
                f"Value mismatch at step {idx}: expected {value}, got {step.value}"
            )

        expected_after = next_temp(expected_h, delta_h, alpha=alpha, h_ambient=h_ambient)
        if step.heat_after != expected_after:
            raise ScheduleInvariantError(
                f"Thermal transition mismatch at step {idx}: expected {expected_after}, got {step.heat_after}"
            )
        if step.heat_after > h_max:
            raise ScheduleInvariantError(
                f"Thermal ceiling exceeded at step {idx}: {step.heat_after} > {h_max}"
            )

        expected_t = step.end_t
        expected_h = step.heat_after
        computed_score += step.value

    if response.total_score != computed_score:
        raise ScheduleInvariantError(
            f"Total score mismatch: response={response.total_score}, timeline_sum={computed_score}"
        )
