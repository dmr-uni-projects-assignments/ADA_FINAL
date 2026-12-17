"""Solver implementations for WindJob thermal-aware job scheduling."""

import threading

from models import Job, SolveResponse
from physics import DEFAULT_ALPHA, SolverConstraintError
from solvers.bitmask_dp import solve_bitmask_dp
from solvers.brute_force import solve_brute_force
from solvers.divide_conquer import solve_divide_conquer
from solvers.greedy import solve_greedy
from solvers.pure_dc import solve_pure_dc

SOLVER_LOCK = threading.Lock()

SOLVER_ALIASES = {
    "brute_force": "Brute_Force",
    "greedy": "Greedy",
    "pure_dc": "Pure_DC",
    "divide_conquer": "Pure_DC",
    "bitmask_dp": "Bitmask_DP",
    "hybrid_dc_dp": "Hybrid_DC_DP",
    "job_pool_dc": "Hybrid_DC_DP",
}


def run_solver(
    algorithm: str,
    jobs: list[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
) -> SolveResponse:
    """Dispatch a scheduling request to the requested solver algorithm under lock."""
    normalized = SOLVER_ALIASES.get(algorithm.strip().lower(), algorithm.strip())
    with SOLVER_LOCK:
        if normalized == "Brute_Force":
            return solve_brute_force(jobs=jobs, T=T, alpha=alpha)
        if normalized == "Greedy":
            return solve_greedy(jobs=jobs, T=T, alpha=alpha)
        if normalized == "Pure_DC":
            return solve_pure_dc(jobs=jobs, T=T, alpha=alpha)
        if normalized == "Bitmask_DP":
            return solve_bitmask_dp(jobs=jobs, T=T, alpha=alpha)
        if normalized == "Hybrid_DC_DP":
            return solve_divide_conquer(jobs=jobs, T=T, alpha=alpha)
    raise SolverConstraintError(
        f"Unknown algorithm '{algorithm}'. Supported: Brute_Force, Greedy, Pure_DC, Bitmask_DP, Hybrid_DC_DP."
    )


__all__ = [
    "run_solver",
    "solve_brute_force",
    "solve_greedy",
    "solve_pure_dc",
    "solve_bitmask_dp",
    "solve_divide_conquer",
]
