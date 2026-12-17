"""Flask entrypoint, static dashboard serving, and WindJob solver REST endpoints."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from models import RequestValidationError, SolveRequest
from physics import SolverConstraintError, validate_schedule
from solvers import run_solver
from workloads import get_all_presets

app = Flask(__name__)


@app.get("/")
def serve_dashboard():
    """Serve the interactive WindJob engineering dashboard."""
    return render_template("index.html")


@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok"})


@app.get("/api/workloads")
def list_workloads():
    """Return built-in benchmark workloads."""
    return jsonify([preset.to_dict() for preset in get_all_presets()])


@app.post("/api/solve")
def solve_workload():
    """Execute the requested scheduling algorithm and return standardized timeline JSON."""
    payload = request.get_json(silent=True)
    try:
        req = SolveRequest.from_dict(payload)
        result = run_solver(
            algorithm=req.algorithm,
            jobs=req.jobs,
            T=req.T,
            alpha=req.alpha,
        )
        validate_schedule(result, req.jobs, T=req.T, alpha=req.alpha)
        return jsonify(result.to_dict())
    except (RequestValidationError, SolverConstraintError) as exc:
        return jsonify({"detail": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
