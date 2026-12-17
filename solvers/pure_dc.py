"""Pure Divide & Conquer solver without Dynamic Programming (N <= 16)."""  # Module docstring: explains that this solver uses Divide & Conquer + backtracking without a DP memo table, capped at N <= 16.

from __future__ import annotations  # Enables modern type annotations and forward references.

from typing import Dict, List, Optional, Tuple  # Imports standard typing helpers for dicts, lists, optional values, and tuples.

from models import Job, SolveResponse  # Imports `Job` and `SolveResponse` models from `models.py`.
from physics import (  # Imports thermal constants, constraint error, and cooling/heating transition helper.
    DEFAULT_ALPHA,  # Default cooling rate (`0.15`).
    H_AMBIENT,  # Minimum ambient temperature floor (`40`).
    H_INIT,  # Initial temperature at time `0` (`40`).
    H_MAX,  # Maximum allowed temperature ceiling (`100`).
    SolverConstraintError,  # Error raised when input size exceeds supported limit (`MAX_PURE_DC_N`).
    next_temp,  # Function computing temperature after cooling and adding `delta_h`.
)  # Closes import from `physics`.
from solvers._profile import profile_and_build  # Imports runner/profiler that times execution, measures memory, and builds a validated `SolveResponse`.

MAX_PURE_DC_N = 16  # Hard upper limit on number of jobs (`N <= 16`) for this pure D&C solver.


def _partition_balanced_pools(jobs: List[Job]) -> Tuple[List[Job], List[Job]]:  # Helper that divides `jobs` into two job subsets ("left" and "right" pools).
    """Split jobs into two thermally balanced halves without DP."""  # Docstring explaining the alternating split strategy.
    sorted_jobs = sorted(  # Sorts a copy of `jobs` without mutating the original list.
        jobs,  # Input list of jobs.
        key=lambda j: (j.delta_h, -j.value, j.duration, j.id),  # Orders by heat change ascending, then value descending, duration ascending, and ID ascending.
    )  # Closes `sorted(...)`.
    return sorted_jobs[0::2], sorted_jobs[1::2]  # Alternating slice (`even` indices vs `odd` indices) distributes cooler/hotter jobs evenly across both pools.


def _pure_dc_actions(  # Core internal function that computes an action sequence (`Job` or `None` for idle) via Divide & Conquer.
    jobs: List[Job],  # List of input jobs.
    T: int,  # Total time horizon (`0` to `T`).
    alpha: float,  # Cooling rate factor.
    h_init: int,  # Starting temperature at `t = 0`.
    h_ambient: int,  # Ambient temperature floor.
    h_max: int,  # Maximum allowed temperature.
) -> List[Optional[Job]]:  # Returns ordered list of `Job` or `None` (1-step `IDLE`).
    """Solve via pure job-pool Divide & Conquer + recursive backtracking (no DP table)."""  # Docstring summarizing the approach.
    n = len(jobs)  # Total number of jobs (`N`).
    if n == 0:  # Base case: if there are no jobs to schedule...
        return []  # ...return an empty action list immediately.

    left_pool, right_pool = _partition_balanced_pools(jobs)  # Divides the job set into two disjoint pools (`left_pool` and `right_pool`).

    def build_tables(pool: List[Job]):  # Inner helper that precomputes sorted order and lookup tables for a given job pool.
        m = len(pool)  # Number of jobs in this pool.
        durs = [j.duration for j in pool]  # List of job durations.
        vals = [j.value for j in pool]  # List of job values.
        dens = [j.value / j.duration for j in pool]  # Value density (value per unit duration) for each job.
        order = sorted(range(m), key=lambda i: (-dens[i], -vals[i], durs[i], pool[i].id))  # Index ordering by highest density, then value, shortest duration, smallest ID.
        ordered_pool = [pool[i] for i in order]  # Reorders `pool` according to `order`.
        o_durs = [j.duration for j in ordered_pool]  # Durations aligned with `ordered_pool`.
        o_vals = [j.value for j in ordered_pool]  # Values aligned with `ordered_pool`.
        o_dens = [j.value / j.duration for j in ordered_pool]  # Densities aligned with `ordered_pool`.
        trans: List[List[int]] = [[-1] * m for _ in range(h_max + 1)]  # Precomputed transition table `trans[h][i]`: next temp if job `i` runs at temp `h`, or `-1` if `> h_max`.
        cool = [h_ambient] * (h_max + 1)  # Precomputed cooling table `cool[h]`: next temp after 1 `IDLE` step (`delta_h = 0`) from temp `h`.
        for h in range(h_ambient, h_max + 1):  # Loops over every possible integer temperature `h` from `h_ambient` to `h_max`.
            cool[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)  # Stores cooled temperature for an `IDLE` step from `h`.
            for i, job in enumerate(ordered_pool):  # Loops over each job `i` in `ordered_pool`.
                nh = next_temp(h, job.delta_h, alpha=alpha, h_ambient=h_ambient)  # Computes resulting temperature if job `i` runs from `h`.
                if nh <= h_max:  # Checks if the resulting temperature stays within the thermal ceiling `h_max`.
                    trans[h][i] = nh  # Records valid next temperature `nh` (otherwise stays `-1`).
        return ordered_pool, o_durs, o_vals, o_dens, trans, cool  # Returns all precomputed arrays/tables for this pool.

    l_pool, l_durs, l_vals, l_dens, l_trans, l_cool = build_tables(left_pool)  # Builds precomputed tables for the left job pool.
    r_pool, r_durs, r_vals, r_dens, r_trans, r_cool = build_tables(right_pool)  # Builds precomputed tables for the right job pool.
    nl = len(l_pool)  # Size of left pool (`<= N`).
    nr = len(r_pool)  # Size of right pool (`<= N`).

    # Combined density-sorted list for tight fractional upper-bound pruning  # Comment explaining the combined list used for upper-bound estimation.
    joint_items: List[Tuple[int, int, int, int, float]] = []  # Stores tuples `(pool_flag, idx_in_pool, duration, value, density)` across both pools.
    for i in range(nl):  # Adds all left-pool jobs into `joint_items`.
        joint_items.append((0, i, l_durs[i], l_vals[i], l_dens[i]))  # `0` marks left pool; `i` is index in `l_pool`.
    for i in range(nr):  # Adds all right-pool jobs into `joint_items`.
        joint_items.append((1, i, r_durs[i], r_vals[i], r_dens[i]))  # `1` marks right pool; `i` is index in `r_pool`.
    joint_items.sort(key=lambda x: (-x[4], -x[3]))  # Sorts combined items by highest density (`x[4]`) first, then highest value (`x[3]`).

    def joint_ub(left_mask: int, rem: int) -> int:  # Fractional knapsack-style upper bound over remaining jobs in both pools given remaining time `rem`.
        if rem <= 0:  # If no time remains...
            return 0  # ...no more value can be gained.
        cap = rem  # Remaining time capacity to fill in the optimistic upper bound.
        bound = 0  # Accumulated optimistic score upper bound.
        for pflag, idx, d, v, dens in joint_items:  # Iterates from highest density to lowest density.
            if pflag == 0 and (left_mask & (1 << idx)):  # If item is from left pool and already used in `left_mask` (bit `idx` is 1)...
                continue  # ...skip it because each job can be used at most once.
            if d <= cap:  # If the whole job fits into remaining optimistic capacity `cap`...
                cap -= d  # ...consume `d` time units...
                bound += v  # ...and add its full value `v`.
                if cap == 0:  # If capacity is completely full...
                    return bound  # ...return the upper bound early.
            else:  # Otherwise, job is split fractionally ("fractional relaxation") to form a valid upper bound.
                return bound + int(cap * dens) + 1  # Adds fractional value `cap * dens` plus `+ 1` ceiling margin to guarantee it never underestimates.
        return bound  # Returns total bound if all remaining jobs fit within `cap`.

    # Pure D&C quick first-path lower bound: execute density-ordered left then right  # Comment explaining fast initial feasible solution ("incumbent" / lower bound).
    def quick_pool_pass(pool, durs, vals, trans, cool, start_t, start_h):  # Greedily simulates one pool from `(start_t, start_h)` in density order.
        t_cur = start_t  # Current time in this pool pass.
        h_cur = start_h  # Current temperature in this pool pass.
        used = 0  # Bitmask tracking which jobs in `pool` have already been scheduled (`bit i == 1` means job `i` used).
        sc = 0  # Accumulated score in this pass.
        acts: List[Optional[int]] = []  # Recorded pool indices (or `None` for idle) in this pass.
        while t_cur < T:  # Continues until time reaches `T`.
            picked = -1  # Selected job index in `pool` (`-1` if none chosen this step).
            rem = T - t_cur  # Remaining time before `T`.
            for i in range(len(pool)):  # Scans pool in pre-sorted density order.
                if not (used & (1 << i)) and durs[i] <= rem and trans[h_cur][i] != -1:  # Checks unused, fits in `rem`, and thermally safe (`trans != -1`).
                    picked = i  # Picks first (highest-density) feasible job.
                    break  # Stop scanning for this step.
            if picked != -1:  # If a valid job was found...
                used |= 1 << picked  # ...mark job `picked` as used in bitmask `used`...
                acts.append(picked)  # ...append job index to `acts`...
                sc += vals[picked]  # ...add job's value to `sc`...
                h_cur = trans[h_cur][picked]  # ...update temperature via precomputed table...
                t_cur += durs[picked]  # ...and advance time by job duration.
            elif h_cur > h_ambient:  # Otherwise, if no job fits/is safe and temperature is above ambient...
                acts.append(None)  # ...emit one `IDLE` step (`None`)...
                h_cur = cool[h_cur]  # ...cool down using precomputed `cool` table...
                t_cur += 1  # ...and advance time by 1.
            else:  # If no job is feasible and temperature is already at `h_ambient`, idling won't cool further.
                break  # Exit loop early since further idling cannot help.
        return sc, t_cur, h_cur, acts  # Returns score, ending time, ending temperature, and action indices.

    q_sc_l, q_t, q_h, q_act_l = quick_pool_pass(l_pool, l_durs, l_vals, l_trans, l_cool, 0, h_init)  # Runs quick greedy pass on `left_pool` starting at `(0, h_init)`.
    q_sc_r, _, _, q_act_r = quick_pool_pass(r_pool, r_durs, r_vals, r_trans, r_cool, q_t, q_h)  # Continues quick greedy pass on `right_pool` from `(q_t, q_h)`.
    best_total = q_sc_l + q_sc_r  # Initializes best-known total score (`best_total`, our lower bound) using this quick pass.
    win_left_idx: List[Optional[int]] = q_act_l  # Stores winning left-pool action indices so far.
    win_right_idx: List[Optional[int]] = q_act_r  # Stores winning right-pool action indices so far.

    # Phase 1: Pure recursive exploration of left pool (no DP table)  # Comment marking Phase 1 (exploring the left subproblem).
    best_left: Dict[Tuple[int, int], Tuple[int, List[Optional[int]]]] = {(0, h_init): (0, [])}  # Maps `(t, h) -> (best_score_reaching_state, action_list)` (keeps best per `(t, h)`, not a full DP table).
    l_path: List[Optional[int]] = []  # Current recursion stack of actions in the left pool.

    def dfs_left(t: int, h: int, mask: int, score: int) -> None:  # Recursive depth-first search over left-pool schedules.
        prev = best_left.get((t, h))  # Checks if `(t, h)` was already reached before.
        if prev is None or score > prev[0]:  # If first time at `(t, h)` or strictly higher score...
            best_left[(t, h)] = (score, list(l_path))  # ...save a copy of `l_path` with its `score` at state `(t, h)`.

        rem = T - t  # Remaining time budget.
        if rem <= 0:  # If no time remains...
            return  # ...prune/return from recursion.

        if score + joint_ub(mask, rem) <= best_total:  # Branch-and-bound pruning: even an optimistic upper bound can't beat `best_total`.
            return  # Prune this branch immediately.

        min_d = rem + 1  # Initializes shortest remaining job duration to a value larger than `rem`.
        for i in range(nl):  # Checks all left-pool jobs.
            if not (mask & (1 << i)) and l_durs[i] < min_d:  # For unused jobs, tracks minimum duration.
                min_d = l_durs[i]  # Updates `min_d`.
        if min_d > rem:  # If not even the shortest remaining job can fit in `rem`...
            return  # ...stop exploring this branch.

        t_row = l_trans[h]  # Row of valid next temperatures from current heat `h` in left pool.
        for i in range(nl):  # Tries scheduling each unused left-pool job `i`.
            if not (mask & (1 << i)):  # Checks job `i` is not already scheduled.
                d = l_durs[i]  # Duration of job `i`.
                if d <= rem:  # Checks job `i` fits in remaining time `rem`.
                    nh = t_row[i]  # Looks up next temperature after job `i`.
                    if nh != -1:  # Checks thermal feasibility (`nh <= h_max`).
                        l_path.append(i)  # Choose: push job `i` onto current path.
                        dfs_left(t + d, nh, mask | (1 << i), score + l_vals[i])  # Explore: recurse with updated time, heat, bitmask, and score.
                        l_path.pop()  # Unchoose (backtrack): pop job `i` to try other choices.

        if h > h_ambient and (1 + min_d) <= rem:  # Only tries idling if above ambient temp and enough time remains after 1 idle step for at least one job.
            l_path.append(None)  # Choose: push `None` (`IDLE`) onto current path.
            dfs_left(t + 1, l_cool[h], mask, score)  # Explore: advance 1 time unit and cool to `l_cool[h]`.
            l_path.pop()  # Unchoose (backtrack): pop `None`.

    dfs_left(0, h_init, 0, 0)  # Starts left-pool DFS from time `0`, heat `h_init`, empty mask `0`, score `0`.

    # Keep only non-dominated (t_mid, h_mid) handoff states  # Comment explaining Pareto/dominance pruning of handoff states between left and right pools.
    dom_by_h: Dict[int, int] = {}  # Tracks highest score seen at or below a given temperature (used to filter dominated states).
    pruned_left: List[Tuple[int, int, int, List[Optional[int]]]] = []  # Stores non-dominated left handoff states `(t_mid, h_mid, sc_l, act_l)`.
    for (t_mid, h_mid), (sc_l, act_l) in sorted(best_left.items(), key=lambda kv: (kv[0][0], kv[0][1])):  # Iterates left states sorted by `t_mid`, then `h_mid`.
        dominated = False  # Flag indicating whether this handoff state is dominated by an earlier one.
        for ph, psc in dom_by_h.items():  # Checks previously accepted states `(ph, psc)`.
            if ph <= h_mid and psc >= sc_l:  # If an earlier state has `<=` heat (more thermal room) and `>=` score (and `<=` `t_mid` due to sort order)...
                dominated = True  # ...then the current state is dominated and unnecessary.
                break  # Stop checking further dominators.
        if dominated:  # If dominated...
            continue  # ...skip adding it to `pruned_left`.
        dom_by_h[h_mid] = sc_l  # Records this non-dominated state's score at `h_mid`.
        pruned_left.append((t_mid, h_mid, sc_l, act_l))  # Keeps this non-dominated handoff state.

    def right_ub(mask: int, rem: int) -> int:  # Fractional upper bound for the right pool over remaining time `rem`.
        if rem <= 0:  # No time left means 0 additional score.
            return 0  # Return 0.
        cap = rem  # Remaining time capacity.
        bound = 0  # Accumulator for optimistic right-pool score.
        for i in range(nr):  # Iterates through right-pool jobs already sorted by highest density first.
            if not (mask & (1 << i)):  # Only considers unused right-pool jobs.
                d = r_durs[i]  # Duration of right job `i`.
                if d <= cap:  # If full job fits in `cap`...
                    cap -= d  # ...subtract duration...
                    bound += r_vals[i]  # ...add full value...
                    if cap == 0:  # If time capacity is exhausted...
                        return bound  # ...return upper bound early.
                else:  # Fractional relaxation when job doesn't completely fit.
                    return bound + int(cap * r_dens[i]) + 1  # Add fractional value plus `+ 1` safety margin.
        return bound  # Return accumulated bound.

    right_ub_by_rem = [right_ub(0, r) for r in range(T + 1)]  # Precomputes right-pool upper bound for every possible remaining time `r` in `0..T`.
    by_h: Dict[int, List[Tuple[int, int, List[Optional[int]]]]] = {}  # Groups `pruned_left` handoff states by their boundary temperature `h_mid`.
    for t_mid, h_mid, sc_l, act_l in pruned_left:  # Loops over non-dominated left handoff states.
        by_h.setdefault(h_mid, []).append((t_mid, sc_l, act_l))  # Appends `(t_mid, sc_l, act_l)` under key `h_mid`.

    ordered_hs = sorted(  # Sorts boundary temperatures `h_mid` so the most promising handoffs are explored first.
        by_h.keys(),  # Candidate boundary temperatures.
        key=lambda hm: -max(sc_l + right_ub_by_rem[T - t_mid] for t_mid, sc_l, _ in by_h[hm]),  # Highest optimistic total score (`left_score + right_ub`) first.
    )  # Closes `sorted(...)`.

    # Phase 2: Pure recursive exploration of right pool from each viable handoff  # Comment marking Phase 2 (solving right subproblem for each viable handoff temperature).
    for h_mid in ordered_hs:  # Iterates through each boundary temperature `h_mid`.
        viable = [  # Filters handoffs at `h_mid` whose optimistic upper bound can still beat `best_total`.
            (t_mid, sc_l, act_l)  # Tuple kept for viable handoffs.
            for (t_mid, sc_l, act_l) in by_h[h_mid]  # Checks each handoff at temperature `h_mid`.
            if sc_l + right_ub_by_rem[T - t_mid] > best_total  # Prunes handoffs that cannot possibly improve upon `best_total`.
        ]  # Closes list comprehension.
        if not viable:  # If no handoff at this `h_mid` can beat `best_total`...
            continue  # ...skip exploring the right pool for `h_mid`.

        max_rem = max(T - t_mid for t_mid, _, _ in viable)  # Longest remaining time window `T - t_mid` among viable handoffs at `h_mid`.
        min_rem_for_all = min(T - t_mid for t_mid, _, _ in viable)  # Shortest remaining time window among viable handoffs at `h_mid`.
        max_sc_l = max(sc_l for _, sc_l, _ in viable)  # Highest left-pool score among viable handoffs at `h_mid`.
        best_r_at_dt: List[Tuple[int, List[Optional[int]]]] = [(0, []) for _ in range(max_rem + 1)]  # Best right-pool `(score, actions)` after elapsed right-time `dt`.
        best_r_overall = max(0, best_total - max_sc_l)  # Minimum right-pool score needed to beat `best_total` even from the best left score `max_sc_l`.
        r_path: List[Optional[int]] = []  # Current recursion stack of right-pool actions.

        def dfs_right(dt: int, h: int, mask: int, score: int) -> None:  # Recursive DFS over right-pool schedules starting from `h_mid` with elapsed time `dt`.
            nonlocal best_r_overall  # Allows updating `best_r_overall` defined in the enclosing scope.
            if score > best_r_at_dt[dt][0]:  # If `score` beats best right-pool score recorded at elapsed time `dt`...
                best_r_at_dt[dt] = (score, list(r_path))  # ...record this better right-pool solution at `dt`.
            if dt <= min_rem_for_all and score > best_r_overall:  # If valid across all viable handoffs and beats `best_r_overall`...
                best_r_overall = score  # ...raise the pruning threshold `best_r_overall`.

            rem = max_rem - dt  # Remaining time relative to `max_rem`.
            if rem <= 0:  # If no time left in `max_rem` window...
                return  # ...return from recursion.

            min_d = rem + 1  # Shortest duration among still-unused right-pool jobs.
            for i in range(nr):  # Scans right-pool jobs.
                if not (mask & (1 << i)) and r_durs[i] < min_d:  # Checks unused jobs for smaller duration.
                    min_d = r_durs[i]  # Updates `min_d`.
            if min_d > rem:  # If no unused right job can fit within `rem`...
                return  # ...prune this branch.

            if score + right_ub(mask, rem) <= best_r_overall:  # Upper-bound pruning: even optimistic right-pool gain cannot beat `best_r_overall`.
                return  # Prune this branch.

            t_row = r_trans[h]  # Precomputed valid next temperatures from heat `h` in right pool.
            for i in range(nr):  # Tries scheduling each unused right-pool job `i`.
                if not (mask & (1 << i)):  # Checks job `i` is unused in right pool.
                    d = r_durs[i]  # Duration of job `i`.
                    if d <= rem:  # Checks job `i` fits in `rem`.
                        nh = t_row[i]  # Next temperature after job `i`.
                        if nh != -1:  # Checks thermal feasibility (`nh <= h_max`).
                            r_path.append(i)  # Choose: append right job `i`.
                            dfs_right(dt + d, nh, mask | (1 << i), score + r_vals[i])  # Explore: recurse with updated elapsed time, heat, mask, and score.
                            r_path.pop()  # Unchoose (backtrack): pop right job `i`.

            if h > h_ambient and (1 + min_d) <= rem:  # Tries idling if above ambient and enough time remains after 1 idle step for at least one job.
                r_path.append(None)  # Choose: append `None` (`IDLE`).
                dfs_right(dt + 1, r_cool[h], mask, score)  # Explore: advance 1 time unit and cool to `r_cool[h]`.
                r_path.pop()  # Unchoose (backtrack): pop `None`.

        dfs_right(0, h_mid, 0, 0)  # Runs right-pool DFS starting at elapsed time `0`, temperature `h_mid`, mask `0`, score `0`.

        pref_r: List[Tuple[int, List[Optional[int]]]] = [(0, []) for _ in range(max_rem + 1)]  # Prefix-max array: best right-pool result achievable within *at most* `dt` time units.
        cur = best_r_at_dt[0]  # Starts prefix tracker at `dt = 0`.
        pref_r[0] = cur  # Sets entry `0`.
        for dt in range(1, max_rem + 1):  # Sweeps `dt` from `1` to `max_rem`.
            if best_r_at_dt[dt][0] > cur[0]:  # Because finishing earlier gives strictly more remaining time for the same or better score...
                cur = best_r_at_dt[dt]  # ...promote the higher-scoring earlier finish.
            pref_r[dt] = cur  # Stores best right-pool option usable within `<= dt` time units.

        for t_mid, sc_l, act_l in viable:  # Evaluates each viable left handoff at boundary temperature `h_mid`.
            sc_r, act_r = pref_r[T - t_mid]  # Looks up best right-pool solution fitting in remaining budget `T - t_mid`.
            if sc_l + sc_r > best_total:  # Checks if combining this left and right schedule improves the global best score.
                best_total = sc_l + sc_r  # Updates global best score (`best_total`).
                win_left_idx = act_l  # Saves winning left action sequence.
                win_right_idx = act_r  # Saves winning right action sequence.

    left_actions: List[Optional[Job]] = [None if idx is None else l_pool[idx] for idx in win_left_idx]  # Converts winning left pool indices back to `Job` / `None`.
    right_actions: List[Optional[Job]] = [None if idx is None else r_pool[idx] for idx in win_right_idx]  # Converts winning right pool indices back to `Job` / `None`.
    return left_actions + right_actions  # Concatenates left and right action sequences into one combined schedule.


def solve_pure_dc(  # Public entry point for the `Pure_DC` solver.
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float = DEFAULT_ALPHA,  # Cooling factor.
    h_init: int = H_INIT,  # Initial temperature.
    h_ambient: int = H_AMBIENT,  # Ambient floor temperature.
    h_max: int = H_MAX,  # Maximum temperature ceiling.
) -> SolveResponse:  # Returns standardized `SolveResponse`.
    """Solve via pure Divide & Conquer without Dynamic Programming (N <= 16)."""  # Docstring describing constraint and approach.
    n = len(jobs)  # Number of input jobs.
    if n > MAX_PURE_DC_N:  # Enforces the `N <= 16` domain guard for this solver.
        raise SolverConstraintError(  # Raises `SolverConstraintError` if `N > 16`.
            f"Pure_DC solver supports at most N={MAX_PURE_DC_N} jobs (received N={n})."  # Informative error message.
        )  # Closes `raise`.

    return profile_and_build(  # Runs `_pure_dc_actions` under timing/memory profiling and builds a validated `SolveResponse`.
        algorithm_name="Pure_DC",  # Sets algorithm name to `"Pure_DC"`.
        solve_fn=lambda: _pure_dc_actions(  # Wraps `_pure_dc_actions` in a zero-arg callable for `profile_and_build`.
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