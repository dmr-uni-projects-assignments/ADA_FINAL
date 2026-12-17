"""Pure Python data models and strict JSON contract validation for WindJob."""  # Module docstring describing the file's purpose in the project (named WindJob).

from __future__ import annotations  # Enables modern type annotations and postponed evaluation of type hints.

import math  # Imports Python's math module (used here to check `math.isfinite`).
from dataclasses import asdict, dataclass, field  # Imports helpers to quickly build structured data classes and convert them to dicts.
from typing import Any, Dict, List, Optional  # Imports standard typing constructs for clearer function/class signatures.


class RequestValidationError(ValueError):  # Custom exception inheriting from `ValueError` for bad incoming request data.
    """Raised when an incoming JSON payload violates WindJob contract constraints."""  # Docstring explaining when this error is raised.


@dataclass  # Decorator that auto-generates `__init__`, `__repr__`, and `__eq__` for `Job`.
class Job:  # Defines a data model representing a single schedulable job/task.
    """Represents a single schedulable compute workload unit."""  # Docstring describing a `Job`.

    id: int  # Unique non-negative integer identifier for the job.
    duration: int  # How many time units the job takes to run once started.
    value: int  # Reward/score gained if this job completes within the time horizon `T`.
    delta_h: int  # Change in temperature (`h`) caused by running this job (can be positive or negative).
    name: Optional[str] = None  # Optional human-readable label for the job (defaults to `None`).

    @classmethod  # Marks `from_dict` as a class method (called on `Job`, receiving `cls` rather than an existing instance).
    def from_dict(cls, raw: Any, index: int = 0) -> "Job":  # Parses and validates a raw dictionary into a `Job` instance.
        if not isinstance(raw, dict):  # Ensures the raw job entry is actually a dictionary/JSON object.
            raise RequestValidationError(f"Job at index {index} must be an object.")  # Rejects non-dict job entries early.
        try:  # Wraps type conversion and required-key lookups in a `try` block.
            job_id = int(raw["id"])  # Extracts `"id"` and converts it to an `int`.
            duration = int(raw["duration"])  # Extracts `"duration"` and converts it to an `int`.
            value = int(raw["value"])  # Extracts `"value"` and converts it to an `int`.
            delta_h = int(raw["delta_h"])  # Extracts `"delta_h"` and converts it to an `int`.
        except (KeyError, TypeError, ValueError) as exc:  # Catches missing keys or values that cannot be cast to `int`.
            raise RequestValidationError(f"Invalid job fields at index {index}: {exc}") from exc  # Raises a clean validation error chaining the original cause.

        if job_id < 0:  # Enforces non-negative job IDs.
            raise RequestValidationError(f"Job id must be >= 0 (got {job_id}).")  # Rejects negative IDs.
        if duration < 1:  # Enforces positive duration (every job takes at least 1 time unit).
            raise RequestValidationError(f"Job {job_id} duration must be >= 1 (got {duration}).")  # Rejects zero or negative durations.
        if value <= 0:  # Enforces strictly positive value/score for jobs.
            raise RequestValidationError(f"Job {job_id} value must be > 0 (got {value}).")  # Rejects zero or negative job values.
        if delta_h < -25 or delta_h > 40:  # Enforces a bounded range for heat change per job (`[-25, +40]`).
            raise RequestValidationError(  # Rejects unrealistic or out-of-range `delta_h` values.
                f"Job {job_id} delta_h must be in [-25, +40] (got {delta_h})."  # Error message showing valid bounds and actual value.
            )
        name = raw.get("name")  # Safely reads optional `"name"` (returns `None` if absent).
        return cls(  # Constructs and returns a validated `Job` instance.
            id=job_id,  # Sets `id`.
            duration=duration,  # Sets `duration`.
            value=value,  # Sets `value`.
            delta_h=delta_h,  # Sets `delta_h`.
            name=str(name) if name is not None else None,  # Converts `name` to `str` if present, otherwise keeps `None`.
        )  # Closes `cls(...)`.

    def to_dict(self) -> Dict[str, Any]:  # Converts a `Job` instance back into a plain dictionary (useful for JSON serialization).
        return asdict(self)  # Uses `dataclasses.asdict` to serialize all fields into a `dict`.


@dataclass  # Auto-generates `__init__`, `__repr__`, and `__eq__` for `SolveRequest`.
class SolveRequest:  # Defines the input structure sent when asking a solver to schedule jobs.
    """Validated input payload for POST /api/solve."""  # Docstring noting this is used by the `/api/solve` endpoint.

    algorithm: str  # Name of the algorithm to run (e.g., `"Bitmask_DP"`).
    T: int  # Total available time horizon (`1` to `T`).
    alpha: float  # Cooling factor in the thermal model.
    jobs: List[Job]  # List of validated `Job` objects to schedule.

    @classmethod  # Class method for parsing and validating a raw request payload dictionary.
    def from_dict(cls, raw: Any) -> "SolveRequest":  # Builds a `SolveRequest` from raw input data.
        if not isinstance(raw, dict):  # Verifies the top-level request payload is a dictionary.
            raise RequestValidationError("Request body must be a JSON object.")  # Rejects non-object payloads.

        algorithm = str(raw.get("algorithm", "Bitmask_DP"))  # Gets `"algorithm"` (defaulting to `"Bitmask_DP"`) and converts to `str`.
        try:  # Attempts to parse required integer field `"T"`.
            T = int(raw["T"])  # Converts `raw["T"]` to `int`.
        except (KeyError, TypeError, ValueError) as exc:  # Catches missing `"T"` or invalid non-integer values.
            raise RequestValidationError("Field 'T' must be an integer >= 1.") from exc  # Raises a clear validation error.
        if T < 1:  # Ensures the time horizon has at least 1 unit of time.
            raise RequestValidationError("Field 'T' must be >= 1.")  # Rejects non-positive time horizons.

        try:  # Attempts to parse optional `"alpha"` (defaulting to `0.15`) as a float.
            alpha = float(raw.get("alpha", 0.15))  # Converts `"alpha"` to `float`.
        except (TypeError, ValueError) as exc:  # Catches non-numeric values for `"alpha"`.
            raise RequestValidationError("Field 'alpha' must be a number in (0, 1).") from exc  # Raises a validation error.
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:  # Rejects `NaN`/`inf` and ensures `0 < alpha < 1` (open interval).
            raise RequestValidationError("Field 'alpha' must be strictly in (0, 1).")  # Explains the valid open-interval constraint `(0, 1)`.

        raw_jobs = raw.get("jobs", [])  # Gets `"jobs"` list (defaults to empty list `[]` if omitted).
        if not isinstance(raw_jobs, list):  # Ensures `"jobs"` is a list rather than a dict, string, or number.
            raise RequestValidationError("Field 'jobs' must be a list.")  # Rejects invalid `"jobs"` container types.

        jobs = [Job.from_dict(item, idx) for idx, item in enumerate(raw_jobs)]  # Validates each raw job item into a `Job` object.
        seen = set()  # Set used to detect duplicate job IDs in `O(1)` average lookup time.
        for job in jobs:  # Loops through all parsed `Job` objects.
            if job.id in seen:  # Checks if `job.id` was already seen earlier in `jobs`.
                raise RequestValidationError(f"Duplicate job id detected: {job.id}")  # Rejects duplicate job IDs in the input.
            seen.add(job.id)  # Adds the current `job.id` to `seen`.

        return cls(algorithm=algorithm, T=T, alpha=alpha, jobs=jobs)  # Returns the validated `SolveRequest` instance.


@dataclass  # Auto-generates boilerplate methods for `TimelineStep`.
class TimelineStep:  # Represents one step in the output schedule timeline.
    """Single step in the standardized visualizer timeline output."""  # Docstring describing a timeline step.

    step: int  # 1-based sequence number of this step in the schedule.
    start_t: int  # Time when this step starts.
    end_t: int  # Time when this step ends.
    action: str  # Action taken (`"IDLE"` or `"JOB_<id>"`).
    value: int  # Score earned during this step.
    heat_before: int  # Temperature at the start of this step.
    heat_after: int  # Temperature at the end of this step.


@dataclass  # Auto-generates boilerplate methods for `SolveResponse`.
class SolveResponse:  # Represents the standardized result returned after running a scheduling algorithm.
    """Standardized output JSON contract returned by every solver."""  # Docstring noting all solvers return this same structure.

    algorithm: str  # Name of the algorithm that produced this solution.
    total_score: int  # Total value/score achieved by the schedule.
    execution_time_ms: float  # How long the solver took to run, in milliseconds.
    peak_memory_mb: float  # Peak memory usage observed/recorded during solving, in megabytes.
    timeline: List[TimelineStep] = field(default_factory=list)  # Ordered list of `TimelineStep` items (defaults to a fresh empty list).

    def to_dict(self) -> Dict[str, Any]:  # Serializes `SolveResponse` (including nested `TimelineStep`s) to a plain dictionary.
        return asdict(self)  # Recursively converts dataclass fields into a dictionary.


@dataclass  # Auto-generates boilerplate methods for `WorkloadPreset`.
class WorkloadPreset:  # Represents a pre-configured benchmark test case/scenario.
    """Metadata and job specification for a built-in benchmark workload."""  # Docstring explaining a preset workload.

    id: str  # Unique string identifier for the preset.
    name: str  # Human-readable title of the preset.
    description: str  # Short explanation of what scenario or edge case this preset tests.
    T: int  # Time budget `T` for this preset.
    alpha: float  # Cooling rate `alpha` for this preset.
    jobs: List[Job]  # List of jobs included in this preset.

    def to_dict(self) -> Dict[str, Any]:  # Converts `WorkloadPreset` into a dictionary for JSON responses.
        return asdict(self)  # Recursively converts fields to a dict.