"""Unittest suite verifying WindJob schedule invariants, optimality, and JSON contracts."""

from __future__ import annotations

import random
import unittest

from app import app
from models import Job, SolveResponse, TimelineStep
from physics import (
    H_AMBIENT,
    H_MAX,
    SolverConstraintError,
    next_temp,
    validate_schedule,
)
from solvers import (
    run_solver,
    solve_bitmask_dp,
    solve_brute_force,
    solve_divide_conquer,
    solve_greedy,
    solve_pure_dc,
)
from workloads import WORKLOAD_PRESETS


def _generate_random_workload(seed: int, n: int) -> tuple[list[Job], int, float]:
    rng = random.Random(seed)
    jobs = [
        Job(
            id=i,
            duration=rng.randint(1, 4),
            value=rng.randint(20, 200),
            delta_h=rng.randint(-20, 38),
        )
        for i in range(n)
    ]
    T = rng.randint(max(6, n), max(12, 2 * n + 4))
    return jobs, T, 0.15


class TestWindJobSolvers(unittest.TestCase):
    """Verify Newton cooling physics, optimality, bounds, and Flask endpoints."""

    def setUp(self) -> None:
        self.client = app.test_client()

    def test_newton_cooling_physics(self) -> None:
        """Verify exact Newton cooling floor transition and ambient clamp."""
        self.assertEqual(next_temp(40, 35, alpha=0.15), 69)
        self.assertEqual(next_temp(69, 0, alpha=0.15), 58)
        self.assertEqual(next_temp(40, -20, alpha=0.15), H_AMBIENT)
        self.assertEqual(next_temp(100, 0, alpha=0.15), 85)

    def test_bitmask_dp_matches_brute_force_exact_optimality(self) -> None:
        """Assert Bitmask_DP matches Brute_Force exact optimal score across 20 random workloads."""
        for seed in range(100, 120):
            with self.subTest(seed=seed):
                n = 5 + (seed % 5)  # N in [5, 9]
                jobs, T, alpha = _generate_random_workload(seed, n)

                bf_res = solve_brute_force(jobs, T=T, alpha=alpha)
                dp_res = solve_bitmask_dp(jobs, T=T, alpha=alpha)
                pdc_res = solve_pure_dc(jobs, T=T, alpha=alpha)
                hdc_res = solve_divide_conquer(jobs, T=T, alpha=alpha)
                gr_res = solve_greedy(jobs, T=T, alpha=alpha)

                for res in (bf_res, dp_res, pdc_res, hdc_res, gr_res):
                    validate_schedule(res, jobs, T=T, alpha=alpha)

                self.assertEqual(bf_res.algorithm, "Brute_Force")
                self.assertEqual(dp_res.algorithm, "Bitmask_DP")
                self.assertEqual(pdc_res.algorithm, "Pure_DC")
                self.assertEqual(hdc_res.algorithm, "Hybrid_DC_DP")
                self.assertEqual(dp_res.total_score, bf_res.total_score)
                self.assertEqual(pdc_res.total_score, hdc_res.total_score)
                self.assertLessEqual(hdc_res.total_score, bf_res.total_score)
                self.assertLessEqual(gr_res.total_score, bf_res.total_score)

    def test_thermal_trap_preset_beats_greedy(self) -> None:
        """Verify Bitmask_DP, Pure_DC, and Hybrid_DC_DP outperform Greedy on the Thermal Trap."""
        preset = WORKLOAD_PRESETS["thermal_trap"]
        greedy_res = solve_greedy(preset.jobs, T=preset.T, alpha=preset.alpha)
        dp_res = solve_bitmask_dp(preset.jobs, T=preset.T, alpha=preset.alpha)
        pdc_res = solve_pure_dc(preset.jobs, T=preset.T, alpha=preset.alpha)
        hdc_res = solve_divide_conquer(preset.jobs, T=preset.T, alpha=preset.alpha)

        validate_schedule(greedy_res, preset.jobs, T=preset.T, alpha=preset.alpha)
        validate_schedule(dp_res, preset.jobs, T=preset.T, alpha=preset.alpha)
        validate_schedule(pdc_res, preset.jobs, T=preset.T, alpha=preset.alpha)
        validate_schedule(hdc_res, preset.jobs, T=preset.T, alpha=preset.alpha)

        self.assertGreater(dp_res.total_score, greedy_res.total_score)
        self.assertGreater(pdc_res.total_score, greedy_res.total_score)
        self.assertEqual(pdc_res.total_score, hdc_res.total_score)

    def test_brute_force_rejects_large_n_with_http_400(self) -> None:
        """Brute-Force must reject N > 10 with HTTP 400."""
        jobs, T, alpha = _generate_random_workload(7, n=11)
        with self.assertRaises(SolverConstraintError):
            solve_brute_force(jobs, T=T, alpha=alpha)

        resp = self.client.post(
            "/api/solve",
            json={
                "algorithm": "Brute_Force",
                "T": T,
                "alpha": alpha,
                "jobs": [j.to_dict() for j in jobs],
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("N=10", resp.get_json()["detail"])

    def test_pure_dc_rejects_large_n_with_http_400(self) -> None:
        """Pure_DC must reject N > 16 with HTTP 400."""
        jobs, T, alpha = _generate_random_workload(19, n=17)
        with self.assertRaises(SolverConstraintError):
            solve_pure_dc(jobs, T=T, alpha=alpha)

        resp = self.client.post(
            "/api/solve",
            json={
                "algorithm": "Pure_DC",
                "T": T,
                "alpha": alpha,
                "jobs": [j.to_dict() for j in jobs],
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("N=16", resp.get_json()["detail"])

    def test_beam_search_fallback_and_strict_json_contract_at_n50(self) -> None:
        """Verify strict JSON contract compliance across solvers including Beam Search at N=50."""
        jobs, T, alpha = _generate_random_workload(5050, n=50)
        T = 65

        for algo, expected_name in [
            ("Greedy", "Greedy"),
            ("Bitmask_DP", "Bitmask_DP_Beam"),
            ("Hybrid_DC_DP", "Hybrid_DC_Beam"),
        ]:
            resp = self.client.post(
                "/api/solve",
                json={
                    "algorithm": algo,
                    "T": T,
                    "alpha": alpha,
                    "jobs": [j.to_dict() for j in jobs],
                },
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()

            self.assertEqual(
                set(payload.keys()),
                {"algorithm", "total_score", "execution_time_ms", "peak_memory_mb", "timeline"},
            )
            self.assertEqual(payload["algorithm"], expected_name)
            self.assertIsInstance(payload["total_score"], int)
            self.assertIsInstance(payload["execution_time_ms"], (int, float))
            self.assertIsInstance(payload["peak_memory_mb"], (int, float))

            for step in payload["timeline"]:
                self.assertEqual(
                    set(step.keys()),
                    {"step", "start_t", "end_t", "action", "value", "heat_before", "heat_after"},
                )
                self.assertLessEqual(step["heat_after"], H_MAX)
                self.assertGreaterEqual(step["heat_before"], H_AMBIENT)

            parsed = SolveResponse(
                algorithm=payload["algorithm"],
                total_score=payload["total_score"],
                execution_time_ms=payload["execution_time_ms"],
                peak_memory_mb=payload["peak_memory_mb"],
                timeline=[TimelineStep(**s) for s in payload["timeline"]],
            )
            validate_schedule(parsed, jobs, T=T, alpha=alpha)

    def test_dc_exact_mode_at_n26(self) -> None:
        """Verify Hybrid_DC_DP runs in exact mode for N <= 32 on D&C Scale Showcase."""
        preset = WORKLOAD_PRESETS["dc_showcase"]
        dc_res = run_solver("Hybrid_DC_DP", preset.jobs, T=preset.T, alpha=preset.alpha)
        gr_res = run_solver("Greedy", preset.jobs, T=preset.T, alpha=preset.alpha)

        validate_schedule(dc_res, preset.jobs, T=preset.T, alpha=preset.alpha)
        validate_schedule(gr_res, preset.jobs, T=preset.T, alpha=preset.alpha)

        self.assertEqual(dc_res.algorithm, "Hybrid_DC_DP")
        self.assertGreaterEqual(dc_res.total_score, gr_res.total_score)

    def test_routes_serve_dashboard_and_workloads(self) -> None:
        """Verify GET /, GET /api/health, and GET /api/workloads."""
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/health").get_json(), {"status": "ok"})
        presets = self.client.get("/api/workloads").get_json()
        self.assertEqual(len(presets), 4)


if __name__ == "__main__":
    unittest.main()
