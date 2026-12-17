"""Pure Python data models and strict JSON contract validation for WindJob."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class RequestValidationError(ValueError):
    """Raised when an incoming JSON payload violates WindJob contract constraints."""


@dataclass
class Job:
    """Represents a single schedulable compute workload unit."""

    id: int
    duration: int
    value: int
    delta_h: int
    name: Optional[str] = None

    @classmethod
    def from_dict(cls, raw: Any, index: int = 0) -> "Job":
        if not isinstance(raw, dict):
            raise RequestValidationError(f"Job at index {index} must be an object.")
        try:
            job_id = int(raw["id"])
            duration = int(raw["duration"])
            value = int(raw["value"])
            delta_h = int(raw["delta_h"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RequestValidationError(f"Invalid job fields at index {index}: {exc}") from exc

        if job_id < 0:
            raise RequestValidationError(f"Job id must be >= 0 (got {job_id}).")
        if duration < 1:
            raise RequestValidationError(f"Job {job_id} duration must be >= 1 (got {duration}).")
        if value <= 0:
            raise RequestValidationError(f"Job {job_id} value must be > 0 (got {value}).")
        if delta_h < -25 or delta_h > 40:
            raise RequestValidationError(
                f"Job {job_id} delta_h must be in [-25, +40] (got {delta_h})."
            )
        name = raw.get("name")
        return cls(
            id=job_id,
            duration=duration,
            value=value,
            delta_h=delta_h,
            name=str(name) if name is not None else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SolveRequest:
    """Validated input payload for POST /api/solve."""

    algorithm: str
    T: int
    alpha: float
    jobs: List[Job]

    @classmethod
    def from_dict(cls, raw: Any) -> "SolveRequest":
        if not isinstance(raw, dict):
            raise RequestValidationError("Request body must be a JSON object.")

        algorithm = str(raw.get("algorithm", "Bitmask_DP"))
        try:
            T = int(raw["T"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RequestValidationError("Field 'T' must be an integer >= 1.") from exc
        if T < 1:
            raise RequestValidationError("Field 'T' must be >= 1.")

        try:
            alpha = float(raw.get("alpha", 0.15))
        except (TypeError, ValueError) as exc:
            raise RequestValidationError("Field 'alpha' must be a number in (0, 1).") from exc
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            raise RequestValidationError("Field 'alpha' must be strictly in (0, 1).")

        raw_jobs = raw.get("jobs", [])
        if not isinstance(raw_jobs, list):
            raise RequestValidationError("Field 'jobs' must be a list.")

        jobs = [Job.from_dict(item, idx) for idx, item in enumerate(raw_jobs)]
        seen = set()
        for job in jobs:
            if job.id in seen:
                raise RequestValidationError(f"Duplicate job id detected: {job.id}")
            seen.add(job.id)

        return cls(algorithm=algorithm, T=T, alpha=alpha, jobs=jobs)


@dataclass
class TimelineStep:
    """Single step in the standardized visualizer timeline output."""

    step: int
    start_t: int
    end_t: int
    action: str
    value: int
    heat_before: int
    heat_after: int


@dataclass
class SolveResponse:
    """Standardized output JSON contract returned by every solver."""

    algorithm: str
    total_score: int
    execution_time_ms: float
    peak_memory_mb: float
    timeline: List[TimelineStep] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkloadPreset:
    """Metadata and job specification for a built-in benchmark workload."""

    id: str
    name: str
    description: str
    T: int
    alpha: float
    jobs: List[Job]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
