# WindJob: Thermal-Aware Job Scheduler (Flask Edition)

**WindJob** is an offline, locally runnable thermal-aware compute job scheduler and algorithm benchmark suite built with **Python (Flask)** and plain **HTML5, CSS3, ES6+ JavaScript, and inline SVG**. It models Newton's Law of Cooling ($h_m = \max(40, \lfloor h_{m-1}(1 - \alpha) \rfloor + \Delta h_m) \le 100^\circ\text{C}$) with both heating ($\Delta h > 0$) and cooling ($\Delta h < 0$) jobs plus `IDLE` cooldown ticks.

## Solvers & Complexity Comparison

| Solver | Mode / Paradigm | Time Complexity | Space Complexity | Operating Regime |
| :--- | :--- | :--- | :--- | :--- |
| `Greedy` | Pure Local Heuristic | $O(N^2 + T)$ | $O(N + T)$ | Fast baseline ($N$ up to $1{,}000+$) |
| `Pure_DC` | Pure Divide & Conquer (No DP) | $O((N/2)! \cdot T \cdot H)$ | $O(N + T + H)$ | Exact pool-split without DP ($N \le 16$) |
| `Bitmask_DP` | Pure Dynamic Programming | $O(2^N \cdot N \cdot T \cdot H)$ | $O(2^N \cdot T \cdot H)$ | Exact ($N \le 16$), Beam $B=200$ ($N > 16$) |
| `Hybrid_DC_DP` | **Hybrid** D&C Pool-Split + DP | $O(2^{N/2} \cdot N \cdot T \cdot H^2)$ | $O(2^{N/2} \cdot T \cdot H)$ | Exact split ($N \le 32$), Beam $B=200$ ($N > 32$) |
| `Brute_Force` | Branch-and-Bound Backtracking | $O(N! \cdot T)$ | $O(N + T + N \cdot H)$ | Exact ground truth ($N \le 10$) |

## Setup & Run

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Run Automated Tests
```bash
python -m unittest discover -s tests -v
```
