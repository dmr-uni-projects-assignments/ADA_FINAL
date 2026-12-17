"""Hybrid Job-Pool Divide & Conquer + DP Merge solver (N <= 32) with Beam fallback (B = 200)."""  # Module docstring: describes splitting jobs into two pools, solving with DP (N <= 32) or Beam Search (N > 32), and merging.

from __future__ import annotations  # Enables modern type annotations and forward references.

from dataclasses import dataclass  # Imports `@dataclass` decorator for clean structured containers.
import heapq  # Imports heap utilities (used by Beam Search to take top-ranked states).
from typing import Dict, List, Optional, Tuple  # Imports standard typing helpers.

from models import Job, SolveResponse  # Imports `Job` and `SolveResponse` models from `models.py`.
from physics import (  # Imports thermal constants and transition math from `physics.py`.
    DEFAULT_ALPHA,  # Default cooling rate (`0.15`).
    H_AMBIENT,  # Ambient minimum temperature floor (`40`).
    H_INIT,  # Initial temperature (`40`).
    H_MAX,  # Maximum temperature ceiling (`100`).
    next_temp,  # Function computing next temperature after cooling and adding `delta_h`.
)  # Closes import from `physics`.
from solvers._profile import profile_and_build  # Imports runner that profiles runtime/memory and builds a validated `SolveResponse`.
from solvers.bitmask_dp import _merge_pareto_frontier, _solve_beam_search  # Reuses Pareto frontier merging and Beam Search from `bitmask_dp.py`.
from solvers.greedy import greedy_actions  # Reuses Greedy baseline to generate initial lower-bound ("seed") schedules.

EXACT_DC_LIMIT = 32  # Threshold for number of jobs `N`: uses exact Bitmask DP per pool when `N <= 32`, and Beam Search when `N > 32`.
BEAM_WIDTH = 200  # Default beam width (`B = 200`) for Beam Search fallback.


@dataclass  # Auto-generates boilerplate `__init__`, `__repr__`, and `__eq__` for `_PoolMeta`.
class _PoolMeta:  # Bundles precomputed tables and bounds for a single job pool (`left` or `right`).
    """Precomputed transition tables and mask bounds shared across DP calls on one pool."""  # Docstring explaining purpose of `_PoolMeta`.

    pool: List[Job]  # Jobs belonging to this pool.
    n: int  # Number of jobs in this pool.
    durations: List[int]  # Duration of each job in `pool`.
    values: List[int]  # Value/score of each job in `pool`.
    trans: List[List[int]]  # `trans[h][i]`: next temperature from heat `h` after job `i`, or `-1` if `> h_max`.
    cool_table: List[int]  # `cool_table[h]`: next temperature after 1 `IDLE` step (`delta_h = 0`) from heat `h`.
    min_rem_dur: List[int]  # `min_rem_dur[mask]`: shortest duration among jobs not yet scheduled in `mask`.
    rem_val_sum: List[int]  # `rem_val_sum[mask]`: total value of jobs not yet scheduled in `mask`.
    density_order: List[int]  # Job indices sorted by descending `value / duration` ratio (then descending `value`).
    densities: List[float]  # Value per unit time (`value / duration`) for each job in `pool`.


def _build_pool_meta(  # Precomputes lookup tables and optional bitmask summaries for a job pool.
    pool: List[Job],  # Job subset for this pool.
    alpha: float,  # Cooling rate factor.
    h_ambient: int,  # Ambient floor temperature.
    h_max: int,  # Maximum temperature ceiling.
    compute_masks: bool,  # Whether to precompute `2^n` bitmask arrays (`min_rem_dur`, `rem_val_sum`); `False` saves memory for large `n`.
) -> _PoolMeta:  # Returns populated `_PoolMeta` instance.
    n = len(pool)  # Number of jobs in `pool`.
    durations = [j.duration for j in pool]  # Extracts durations into a list.
    values = [j.value for j in pool]  # Extracts values into a list.
    deltas = [j.delta_h for j in pool]  # Extracts thermal deltas into a list.

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]  # Initializes `trans[h][i] = -1` (meaning invalid/overheating) for every `h` and job `i`.
    cool_table: List[int] = [h_ambient] * (h_max + 1)  # Initializes cooling lookup table for temperatures `0..h_max`.
    for h in range(h_ambient, h_max + 1):  # Loops over every temperature `h` in `[h_ambient, h_max]`.
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)  # Precomputes cooled temperature after 1 `IDLE` step.
        for i in range(n):  # Loops over each job `i` in `pool`.
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)  # Computes temperature after running job `i` from heat `h`.
            if nh <= h_max:  # Only valid if within thermal ceiling `h_max`.
                trans[h][i] = nh  # Records valid next temperature `nh`.

    min_rem_dur: List[int] = []  # Will hold shortest remaining duration per subset mask if `compute_masks` is `True`.
    rem_val_sum: List[int] = []  # Will hold total remaining value per subset mask if `compute_masks` is `True`.
    if compute_masks:  # Only build full `2^n` mask tables when `n` is small enough for exact bitmask DP.
        num_masks = 1 << n  # Total number of subsets (`2^n`).
        min_rem_dur = [10**6] * num_masks  # Initializes min remaining duration to a large sentinel (`10^6`).
        rem_val_sum = [0] * num_masks  # Initializes remaining value sum to `0`.
        for mask in range(num_masks - 1):  # Iterates through subsets `0` to `(2^n) - 2` (since `full_mask` has 0 remaining jobs).
            md = 10**6  # Tracks shortest duration among unscheduled jobs in `mask`.
            vs = 0  # Tracks sum of values among unscheduled jobs in `mask`.
            for i in range(n):  # Inspects each job bit `i`.
                if not (mask & (1 << i)):  # If bit `i` is `0`, job `i` is still available to schedule.
                    if durations[i] < md:  # Updates shortest remaining duration.
                        md = durations[i]  # Sets new minimum duration.
                    vs += values[i]  # Adds job `i`'s value to remaining value sum.
            min_rem_dur[mask] = md  # Saves `md` for `mask`.
            rem_val_sum[mask] = vs  # Saves `vs` for `mask`.

    density_order = sorted(range(n), key=lambda idx: (-(values[idx] / durations[idx]), -values[idx]))  # Orders job indices by highest efficiency (`value / duration`), breaking ties by higher `value`.
    densities = [values[i] / durations[i] for i in range(n)]  # Stores each job's `value / duration` float.

    return _PoolMeta(  # Constructs and returns `_PoolMeta`.
        pool=pool,  # Original pool list.
        n=n,  # Pool size.
        durations=durations,  # Durations list.
        values=values,  # Values list.
        trans=trans,  # Transition table.
        cool_table=cool_table,  # Cooling table.
        min_rem_dur=min_rem_dur,  # Mask minimum-duration array.
        rem_val_sum=rem_val_sum,  # Mask remaining-value array.
        density_order=density_order,  # Density-sorted index order.
        densities=densities,  # Per-job densities.
    )  # Closes `_PoolMeta(...)`.


def _pool_ub(meta: _PoolMeta, mask: int, rem_time: int) -> int:  # Computes a fractional knapsack upper bound on additional score from `meta` in `rem_time`.
    if rem_time <= 0:  # If no remaining time exists...
        return 0  # ...no extra score can be earned.
    cap = rem_time  # Remaining time budget for the optimistic bound.
    bound = 0  # Accumulated optimistic score.
    for i in meta.density_order:  # Iterates jobs from highest value-per-time density to lowest.
        if not (mask & (1 << i)):  # Considers only jobs not yet scheduled in `mask`.
            d = meta.durations[i]  # Duration of job `i`.
            if d <= cap:  # If full job fits in remaining `cap`...
                cap -= d  # ...deduct `d` from `cap`...
                bound += meta.values[i]  # ...and add full value `meta.values[i]`.
                if cap == 0:  # If capacity is completely filled...
                    return bound  # ...return upper bound early.
            else:  # Fractional relaxation: take a partial slice `cap` of job `i`.
                return bound + int(cap * meta.densities[i]) + 1  # Add fractional score plus `+ 1` safety margin so the bound never underestimates.
    return bound  # Return total bound if all remaining jobs fit within `cap`.


def _build_joint_sorted(  # Combines left and right pool items into a single density-sorted list for joint upper-bound pruning.
    left_meta: _PoolMeta,  # Precomputed metadata for left pool.
    right_meta: _PoolMeta,  # Precomputed metadata for right pool.
) -> List[Tuple[int, int, int, int, float]]:  # Returns list of `(pool_flag, idx, duration, value, density)`.
    """Combine left (flag=0) and right (flag=1) items sorted by value/duration descending."""  # Docstring explaining tuple layout and ordering.
    combined: List[Tuple[int, int, int, int, float]] = []  # List collecting items from both pools.
    for i in left_meta.density_order:  # Adds left-pool jobs with `pool_flag = 0`.
        combined.append((0, i, left_meta.durations[i], left_meta.values[i], left_meta.densities[i]))  # Appends left item tuple.
    for i in right_meta.density_order:  # Adds right-pool jobs with `pool_flag = 1`.
        combined.append((1, i, right_meta.durations[i], right_meta.values[i], right_meta.densities[i]))  # Appends right item tuple.
    combined.sort(key=lambda item: (-item[4], -item[3]))  # Sorts all items globally by descending density (`item[4]`), then descending value (`item[3]`).
    return combined  # Returns combined sorted list.


def _joint_ub(  # Computes an optimistic upper bound over remaining left jobs + all right jobs within `rem_time`.
    joint_sorted: List[Tuple[int, int, int, int, float]],  # Joint density-sorted items from both pools.
    left_mask: int,  # Bitmask of jobs already scheduled in the left pool.
    rem_time: int,  # Remaining time before horizon `T`.
) -> int:  # Returns optimistic upper bound on remaining score.
    """Single fractional knapsack UB over remaining left jobs + all right jobs in `rem_time`."""  # Docstring describing joint fractional knapsack bound.
    if rem_time <= 0:  # No remaining time means 0 additional score.
        return 0  # Return 0.
    cap = rem_time  # Remaining time capacity.
    bound = 0  # Accumulated optimistic score.
    for pool_flag, idx, d, v, dens in joint_sorted:  # Scans items in decreasing order of density.
        if pool_flag == 0 and (left_mask & (1 << idx)):  # If item belongs to left pool and bit `idx` is already set in `left_mask`...
            continue  # ...skip it because that left job has already been used.
        if d <= cap:  # If full item fits into remaining `cap`...
            cap -= d  # ...subtract duration `d`...
            bound += v  # ...add full value `v`...
            if cap == 0:  # ...and return early if capacity is now 0.
                return bound  # Early exit when full.
        else:  # Fractional relaxation of next item when it exceeds remaining `cap`.
            return bound + int(cap * dens) + 1  # Add fractional value plus `+ 1` ceiling margin.
    return bound  # Return bound if all eligible items fit.


def _partition_balanced_pools(jobs: List[Job]) -> Tuple[List[Job], List[Job]]:  # Splits `jobs` into two interleaved halves (`left` and `right`).
    """Sort jobs by thermal delta and interleave evens/odds for balanced thermal profiles."""  # Docstring explaining alternating partition after sorting by `delta_h`.
    sorted_jobs = sorted(  # Sorts jobs without mutating input list.
        jobs,  # Input job list.
        key=lambda j: (j.delta_h, -j.value, j.duration, j.id),  # Orders by heat delta ascending (coolest first), then value descending, duration ascending, ID ascending.
    )  # Closes `sorted(...)`.
    return sorted_jobs[0::2], sorted_jobs[1::2]  # Even indices go to left pool, odd indices go to right pool—balancing heat deltas across both halves.


def _reconstruct_dp_actions(  # Reconstructs chronological action list from a DP `parent` table.
    pool: List[Job],  # Job pool corresponding to `parent`.
    durations: List[int],  # Job durations in `pool`.
    parent: List[Dict[int, int]],  # `parent[t][(mask << 7) | h] = (act_code << 7) | prev_h`.
    t_end: int,  # Ending time `t` of the chosen DP state.
    mask_end: int,  # Ending bitmask of the chosen DP state.
    h_end: int,  # Ending temperature `h` of the chosen DP state.
) -> List[Optional[Job]]:  # Returns forward-ordered list of `Job` or `None` (`IDLE`).
    rev: List[Optional[Job]] = []  # Collects actions backward from `t_end` down to `0`.
    ct, cm, ch = t_end, mask_end, h_end  # Initializes backward traversal state.
    while ct > 0:  # Steps backward until `ct == 0`.
        packed = parent[ct][(cm << 7) | ch]  # Looks up packed backpointer at `(ct, cm, ch)`.
        act_code = packed >> 7  # Extracts action code (`0` = `IDLE`, `i + 1` = job index `i`).
        ph = packed & 127  # Extracts previous temperature `ph` (`0..127`).
        if act_code == 0:  # Idle action...
            rev.append(None)  # ...append `None`...
            ct -= 1  # ...and move back 1 time step.
        else:  # Job action...
            job_idx = act_code - 1  # ...convert to 0-based job index...
            rev.append(pool[job_idx])  # ...append `Job`...
            ct -= durations[job_idx]  # ...move back by job duration...
            cm ^= 1 << job_idx  # ...and clear bit `job_idx` in `cm` via XOR.
        ch = ph  # Update temperature cursor `ch` to previous temperature `ph`.
    rev.reverse()  # Reverses backward-collected actions into chronological order.
    return rev  # Returns reconstructed schedule for this pool.


def _dp_pool_states(  # Runs Pareto-pruned forward Bitmask DP on a single pool starting at `start_h` up to `max_time`.
    meta: _PoolMeta,  # Precomputed metadata for the pool.
    max_time: int,  # Maximum time window allowed for this DP run.
    start_h: int,  # Initial temperature at start of this DP run (`t = 0` or `dt = 0`).
    h_ambient: int,  # Ambient floor temperature.
    collect_all_th: bool,  # `True` for left pool (collect best state at each `(t, h)`), `False` for right pool (collect best state per elapsed time `dt`).
    min_target_score: int = 0,  # Target score threshold used for upper-bound pruning.
    joint_sorted: Optional[List[Tuple[int, int, int, int, float]]] = None,  # Joint density list used for left-pool upper-bound pruning.
    min_rem_for_all: Optional[int] = None,  # Minimum remaining time across viable left handoffs (used when pruning right pool).
):  # Returns `(best_state_at_th, parent)` if `collect_all_th` is `True`, else `(best_at_dt, parent)`.
    """Run Pareto-pruned forward Bitmask DP without eagerly building path lists.

    When `collect_all_th` is True (left pool), returns
    `(best_state_at_th, parent)` where `best_state_at_th[(t, h)] = (score, mask)`.
    When False (right pool), returns `(best_at_dt, parent)` where
    `best_at_dt[dt] = (score, dt, mask, h_end)`.
    """  # Docstring specifying both modes and return shapes.
    n = meta.n  # Number of jobs in this pool.
    if max_time <= 0 or n == 0:  # Trivial base case: no time or no jobs.
        if collect_all_th:  # Left-pool return shape.
            return {(0, start_h): (0, 0)}, [dict()]  # Empty schedule at `(0, start_h)` with score `0`, mask `0`.
        return [(0, 0, 0, start_h)], [dict()]  # Right-pool return shape.

    durations = meta.durations  # Job durations.
    values = meta.values  # Job values.
    trans = meta.trans  # Transition table `trans[h][i]`.
    cool_table = meta.cool_table  # Cooling table `cool_table[h]`.
    min_rem_dur = meta.min_rem_dur  # Minimum remaining duration per mask.
    rem_val_sum = meta.rem_val_sum  # Remaining value sum per mask.

    dp: List[Dict[int, Dict[int, int]]] = [dict() for _ in range(max_time + 1)]  # `dp[t][mask][h] = max_score`.
    parent: List[Dict[int, int]] = [dict() for _ in range(max_time + 1)]  # `parent[t][(mask << 7) | h] = packed_backpointer`.
    dom_frontier: Dict[int, List[Tuple[int, int]]] = {}  # Tracks non-dominated `(h, score)` frontier per `mask`.

    dp[0][0] = {start_h: 0}  # Base state at time `0`, empty mask `0`, heat `start_h`, score `0`.
    best_state_at_th: Dict[Tuple[int, int], Tuple[int, int]] = {(0, start_h): (0, 0)}  # Maps `(t, h) -> (best_score, mask)` for left pool.
    best_at_dt: List[Tuple[int, int, int, int]] = [(0, 0, 0, start_h) for _ in range(max_time + 1)]  # Best `(score, dt, mask, h_end)` reaching exact elapsed time `dt` for right pool.
    best_overall = min_target_score  # Threshold score used to prune branches that cannot improve on target.

    for t in range(max_time):  # Steps time `t` from `0` to `max_time - 1`.
        layer = dp[t]  # States active at time `t`.
        if not layer:  # Skip empty time layers.
            continue  # Continue to next `t`.
        rem_time = max_time - t  # Remaining time budget from `t`.

        for mask, h_scores in layer.items():  # Loops over each subset `mask` at time `t` and its `{h: score}` dictionary.
            cands: List[Tuple[int, int]] = []  # Non-dominated `(h_val, sc)` candidates within this `(t, mask)`.
            max_s = -1  # Highest score seen at any temperature `<= h_val`.
            for h_val in sorted(h_scores.keys()):  # Iterates temperatures in ascending order (cooler first).
                sc = h_scores[h_val]  # Score at `(t, mask, h_val)`.
                if collect_all_th:  # Left-pool mode: record best `(score, mask)` at `(t, h_val)`.
                    prev_best = best_state_at_th.get((t, h_val))  # Existing best entry at `(t, h_val)`.
                    if prev_best is None or sc > prev_best[0]:  # Update if new or strictly higher score.
                        best_state_at_th[(t, h_val)] = (sc, mask)  # Save `(sc, mask)`.
                else:  # Right-pool mode: record best state reaching exact time `t` and update `best_overall`.
                    if sc > best_at_dt[t][0]:  # If better than current best at elapsed time `t`...
                        best_at_dt[t] = (sc, t, mask, h_val)  # ...store `(sc, t, mask, h_val)`.
                    if (min_rem_for_all is None or t <= min_rem_for_all) and sc > best_overall:  # If valid across all viable handoffs and beats `best_overall`...
                        best_overall = sc  # ...raise `best_overall` pruning threshold.
                if sc > max_s:  # Intra-layer Pareto filter: only keep if score beats all cooler (`<= h_val`) states.
                    cands.append((h_val, sc))  # Add non-dominated candidate.
                    max_s = sc  # Update `max_s`.

            if not cands:  # Skip if no candidates remain.
                continue  # Continue to next `mask`.

            prev_dom = dom_frontier.get(mask)  # Fetch prior non-dominated frontier for `mask`.
            if prev_dom:  # Merge and filter against prior frontier if `mask` was seen earlier.
                pareto, updated_dom = _merge_pareto_frontier(prev_dom, cands)  # Filter `cands` and update frontier.
                dom_frontier[mask] = updated_dom  # Store updated frontier.
                if not pareto:  # If all candidates for `mask` are dominated...
                    continue  # ...prune them.
            else:  # First time `mask` appears...
                pareto = cands  # ...keep all intra-layer non-dominated candidates...
                dom_frontier[mask] = cands  # ...and initialize frontier.

            md = min_rem_dur[mask]  # Shortest duration among remaining unscheduled jobs in `mask`.
            if md > rem_time:  # If no remaining job fits in `rem_time`...
                continue  # ...stop expanding this `(t, mask)`.

            if best_overall > 0:  # Upper-bound pruning once a positive target/best score exists.
                max_kept_s = pareto[-1][1]  # Highest score among kept candidates in `pareto`.
                if collect_all_th and joint_sorted is not None:  # Left pool: check optimistic total using joint remaining left + all right jobs.
                    if max_kept_s + _joint_ub(joint_sorted, mask, rem_time) <= best_overall:  # Prune if even joint upper bound cannot beat `best_overall`.
                        continue  # Prune this `(t, mask)`.
                elif not collect_all_th:  # Right pool: check both remaining value sum and fractional pool upper bound.
                    if max_kept_s + rem_val_sum[mask] <= best_overall:  # Even running every remaining right job wouldn't reach `best_overall`.
                        continue  # Prune this `(t, mask)`.
                    if max_kept_s + _pool_ub(meta, mask, rem_time) <= best_overall:  # Fractional knapsack upper bound on right pool cannot beat `best_overall`.
                        continue  # Prune this `(t, mask)`.

            for i in range(n):  # Tries scheduling each unscheduled job `i` in this pool.
                bit = 1 << i  # Bitmask for job `i`.
                if not (mask & bit):  # Only if job `i` is not yet scheduled in `mask`.
                    d = durations[i]  # Duration of job `i`.
                    if d <= rem_time:  # Only if job `i` finishes within `rem_time`.
                        nt = t + d  # Next time step after job `i` finishes.
                        nmask = mask | bit  # Updated subset mask including job `i`.
                        nmask_shift = nmask << 7  # Shifts `nmask` by 7 bits to pack with temperature `nh` (`0..127`).
                        v = values[i]  # Value of job `i`.
                        act_code = (i + 1) << 7  # Encodes action `i + 1` (shifted left 7 bits).
                        dest_bucket = dp[nt].setdefault(nmask, {})  # Target `{h: score}` dictionary at `(nt, nmask)`.
                        dest_parent = parent[nt]  # Target parent map at time `nt`.
                        for h_val, sc in pareto:  # Transitions from each surviving `(h_val, sc)` in `pareto`.
                            nh = trans[h_val][i]  # Next temperature after running job `i` from `h_val`.
                            if nh != -1:  # Valid if within thermal limit `h_max`.
                                nscore = sc + v  # New score after completing job `i`.
                                if nscore > dest_bucket.get(nh, -1):  # Keep only best score for `(nt, nmask, nh)`.
                                    dest_bucket[nh] = nscore  # Update DP table.
                                    dest_parent[nmask_shift | nh] = act_code | h_val  # Save packed backpointer `(action, prev_h)`.

            if 1 + md <= rem_time:  # Only idle 1 step if enough time remains afterward (`1 + md <= rem_time`) for at least one remaining job.
                nt = t + 1  # Next time step is `t + 1`.
                mask_shift = mask << 7  # Shifts `mask` by 7 bits for parent lookup key.
                dest_bucket = dp[nt].setdefault(mask, {})  # Target `{h: score}` dictionary at `(t + 1, mask)`.
                dest_parent = parent[nt]  # Target parent map at `t + 1`.
                for h_val, sc in pareto:  # Transitions from surviving `(h_val, sc)` pairs.
                    if h_val > h_ambient:  # Only idle to cool if currently warmer than `h_ambient`.
                        nh = cool_table[h_val]  # Cooled temperature after 1 idle tick.
                        if sc > dest_bucket.get(nh, -1):  # Update if first or better score at `(t + 1, mask, nh)`.
                            dest_bucket[nh] = sc  # Store score (unchanged by idling).
                            dest_parent[mask_shift | nh] = h_val  # Store `act_code = 0` (`IDLE`) with previous heat `h_val`.

        dp[t] = {}  # Free completed DP layer `dp[t]` to keep memory usage down.

    for mask, h_scores in dp[max_time].items():  # Evaluates final states at `t = max_time`.
        for h_val, sc in h_scores.items():  # Loops over temperatures and scores at `t = max_time`.
            if collect_all_th:  # Left pool: record best `(sc, mask)` at `(max_time, h_val)`.
                prev_best = best_state_at_th.get((max_time, h_val))  # Checks existing entry.
                if prev_best is None or sc > prev_best[0]:  # Updates if better.
                    best_state_at_th[(max_time, h_val)] = (sc, mask)  # Saves `(sc, mask)`.
            else:  # Right pool: record best state reaching exact time `max_time`.
                if sc > best_at_dt[max_time][0]:  # Updates if better.
                    best_at_dt[max_time] = (sc, max_time, mask, h_val)  # Saves `(sc, max_time, mask, h_val)`.

    if collect_all_th:  # Returns left-pool results.
        return best_state_at_th, parent  # Map of `(t, h) -> (score, mask)` plus parent backpointers.

    # Prefix max across dt in [0..max_time]  # Comment explaining right-pool prefix-maximum conversion.
    cur = best_at_dt[0]  # Starts with best state at elapsed time `0`.
    for dt in range(1, max_time + 1):  # Sweeps `dt` from `1` to `max_time`.
        if best_at_dt[dt][0] > cur[0]:  # If finishing at `dt` achieves a strictly higher score than any earlier time `< dt`...
            cur = best_at_dt[dt]  # ...promote it as the new best for `<= dt`.
        best_at_dt[dt] = cur  # `best_at_dt[dt]` now holds the best right-pool result achievable within *at most* `dt` time units.
    return best_at_dt, parent  # Returns prefix-max right-pool table plus parent backpointers.


def _reconstruct_linked_nodes(  # Reconstructs chronological action list from Beam Search's flat linked-node arrays.
    pool: List[Job],  # Job pool corresponding to the beam run.
    node_parent: List[int],  # Parent node index array (`-1` at root `0`).
    node_act: List[int],  # Action array (`-2` at root, `-1` = `IDLE`, `>= 0` = job index in `pool`).
    end_nid: int,  # Node ID of the winning state to trace back from.
) -> List[Optional[Job]]:  # Returns forward-ordered list of `Job` or `None` (`IDLE`).
    rev: List[Optional[Job]] = []  # Collects actions in reverse order while walking up to root.
    cur = end_nid  # Starts at `end_nid`.
    while cur > 0:  # Traverses parent pointers until reaching root node `0`.
        act = node_act[cur]  # Action taken to create node `cur`.
        rev.append(None if act == -1 else pool[act])  # Appends `None` for `IDLE` (`-1`) or `Job` for job index `act`.
        cur = node_parent[cur]  # Steps up to parent node.
    rev.reverse()  # Reverses list so actions are in chronological order.
    return rev  # Returns reconstructed schedule.


def _beam_pool_reachability(  # Runs Beam Search (`beam_width` states per time step) on a single pool.
    meta: _PoolMeta,  # Precomputed metadata for the pool.
    max_time: int,  # Maximum time window for this beam run.
    start_h: int,  # Starting temperature at `t = 0`.
    h_ambient: int,  # Ambient floor temperature.
    beam_width: int = BEAM_WIDTH,  # Number of top states retained per time step.
    collect_all_th: bool = True,  # `True` for left pool (`best_th[(t, h)]`), `False` for right pool (`best_at_dt[dt]`).
):  # Returns reachability summary and linked parent/action arrays.
    """Beam Search (B = 200) using linked parent nodes without eager tuple copying."""  # Docstring explaining Beam Search with parent pointers.
    n = meta.n  # Number of jobs in this pool.
    if max_time <= 0 or n == 0:  # Empty time or empty pool base case.
        if collect_all_th:  # Left-pool return shape.
            return {(0, start_h): (0, 0)}, [-1], [-2]  # Single initial state `(0, start_h)` with score `0`, root node `0`.
        return [(0, 0)], [-1], [-2]  # Right-pool return shape.

    durations = meta.durations  # Job durations.
    values = meta.values  # Job values.
    trans = meta.trans  # Transition table `trans[h][i]`.
    cool_table = meta.cool_table  # Cooling table `cool_table[h]`.
    bits = [1 << i for i in range(n)]  # Precomputed single-bit masks `2^i`.
    order = meta.density_order  # Job indices ordered by descending efficiency (`value / duration`).
    expand_cap = 20 if n > 24 else n  # Caps number of job expansions per state to 20 when `n > 24` to keep larger pools fast.

    node_parent: List[int] = [-1]  # Parent pointers for search tree nodes (`node 0` is root with parent `-1`).
    node_act: List[int] = [-2]  # Action codes for each node (`-2` = root, `-1` = `IDLE`, `i` = job index).

    buckets: List[Dict[Tuple[int, int], Tuple[int, int]]] = [dict() for _ in range(max_time + 1)]  # `buckets[t][(used_mask, h)] = (score, node_id)`.
    buckets[0][(0, start_h)] = (0, 0)  # Seeds initial state at time `0`, empty mask `0`, heat `start_h`, score `0`, root node `0`.
    best_th: Dict[Tuple[int, int], Tuple[int, int]] = {(0, start_h): (0, 0)}  # Best `(score, node_id)` at `(t, h)` for left pool.
    best_at_dt: List[Tuple[int, int]] = [(0, 0) for _ in range(max_time + 1)]  # Best `(score, node_id)` reaching `<= dt` for right pool.

    for t in range(max_time):  # Advances time `t` from `0` to `max_time - 1`.
        bucket = buckets[t]  # States at time `t`.
        if not bucket:  # Skip empty buckets.
            continue  # Move to next `t`.

        if len(bucket) > beam_width:  # If more states exist than `beam_width`...
            ranked = heapq.nlargest(  # ...keep only the top `beam_width` states...
                beam_width,  # Beam size `B`.
                bucket.items(),  # Candidate `(state_key, (score, node_id))` items.
                key=lambda kv: (kv[1][0], -kv[0][1]),  # Rank by highest `score` first, then lowest temperature `h` (`-kv[0][1]`) for more cooling headroom.
            )  # Closes `heapq.nlargest(...)`.
        else:  # Otherwise keep all states in `bucket`.
            ranked = list(bucket.items())  # Convert bucket items to list.

        rem_time = max_time - t  # Remaining time before `max_time`.
        for (used_mask, h), (score, node_id) in ranked:  # Expands each state kept in the beam.
            if collect_all_th:  # Left-pool mode: record best `(score, node_id)` at `(t, h)`.
                prev = best_th.get((t, h))  # Checks previous best at `(t, h)`.
                if prev is None or score > prev[0]:  # Updates if new or higher score.
                    best_th[(t, h)] = (score, node_id)  # Saves `(score, node_id)`.
            else:  # Right-pool mode: track best `(score, node_id)` at elapsed time `t`.
                if score > best_at_dt[t][0]:  # Updates if higher score at time `t`.
                    best_at_dt[t] = (score, node_id)  # Saves `(score, node_id)`.

            t_row = trans[h]  # Valid next temperatures from heat `h`.
            expanded = 0  # Counts how many job branches are expanded from this state.
            for i in order:  # Tries jobs in density-sorted order.
                bit = bits[i]  # Bitmask for job `i`.
                if not (used_mask & bit):  # Only if job `i` has not yet been used in `used_mask`.
                    d = durations[i]  # Duration of job `i`.
                    if d <= rem_time:  # Only if job `i` fits in `rem_time`.
                        nh = t_row[i]  # Next temperature after job `i`.
                        if nh != -1:  # Valid if within thermal ceiling `h_max`.
                            nt = t + d  # Completion time of job `i`.
                            nkey = (used_mask | bit, nh)  # Next state key `(new_mask, next_temp)`.
                            nscore = score + values[i]  # Next cumulative score.
                            dest = buckets[nt]  # Target bucket at time `nt`.
                            existing = dest.get(nkey)  # Existing entry at `nkey` in time `nt`.
                            if existing is None or nscore > existing[0]:  # Keep only best-scoring path to `nkey` at `nt`.
                                new_nid = len(node_parent)  # Allocate new node ID.
                                node_parent.append(node_id)  # Link new node to parent `node_id`.
                                node_act.append(i)  # Store job index `i` as action.
                                dest[nkey] = (nscore, new_nid)  # Store `(nscore, new_nid)`.
                            expanded += 1  # Increment expanded job count.
                            if expanded >= expand_cap:  # Stop expanding further jobs from this state once `expand_cap` is reached.
                                break  # Break out of job loop.

            if h > h_ambient:  # Also considers 1 `IDLE` step to cool if above `h_ambient`.
                nt = t + 1  # Next time is `t + 1`.
                nkey = (used_mask, cool_table[h])  # Same mask, cooled temperature.
                dest = buckets[nt]  # Target bucket at `t + 1`.
                existing = dest.get(nkey)  # Existing entry at `nkey` in `t + 1`.
                if existing is None or score > existing[0]:  # Keep if first or higher score.
                    new_nid = len(node_parent)  # Allocate new node ID.
                    node_parent.append(node_id)  # Link to parent `node_id`.
                    node_act.append(-1)  # Mark action as `IDLE` (`-1`).
                    dest[nkey] = (score, new_nid)  # Store `(score, new_nid)`.

        buckets[t] = {}  # Free bucket `t` after expanding it.

    for (_used_mask, h), (score, node_id) in buckets[max_time].items():  # Checks final states at `t = max_time`.
        if collect_all_th:  # Left-pool mode: record best `(score, node_id)` at `(max_time, h)`.
            prev = best_th.get((max_time, h))  # Existing entry at `(max_time, h)`.
            if prev is None or score > prev[0]:  # Update if better.
                best_th[(max_time, h)] = (score, node_id)  # Save `(score, node_id)`.
        else:  # Right-pool mode: update best at `max_time`.
            if score > best_at_dt[max_time][0]:  # Update if better.
                best_at_dt[max_time] = (score, node_id)  # Save `(score, node_id)`.

    if collect_all_th:  # Return left-pool reachability table and linked node arrays.
        return best_th, node_parent, node_act  # Left-pool return tuple.

    cur = best_at_dt[0]  # Starts prefix-max pass for right pool at `dt = 0`.
    for dt in range(1, max_time + 1):  # Sweeps `dt` from `1` to `max_time`.
        if best_at_dt[dt][0] > cur[0]:  # Promotes higher score achieved at or before `dt`.
            cur = best_at_dt[dt]  # Updates `cur`.
        best_at_dt[dt] = cur  # `best_at_dt[dt]` gives best right-pool result within `<= dt` time.
    return best_at_dt, node_parent, node_act  # Returns right-pool prefix-max table and linked node arrays.


def _merge_exact_pools(  # Combines left-pool exact DP states with right-pool DP evaluations across handoffs `(t_mid, h_mid)`.
    left_meta: _PoolMeta,  # Metadata for left pool.
    right_meta: _PoolMeta,  # Metadata for right pool.
    left_states: Dict[Tuple[int, int], Tuple[int, int]],  # Left-pool `(t_mid, h_mid) -> (score_l, mask_l)`.
    left_parent: List[Dict[int, int]],  # Left-pool DP parent backpointers.
    T: int,  # Total time budget `T`.
    h_ambient: int,  # Ambient floor temperature.
    seed_actions: List[Optional[Job]],  # Initial baseline schedule acting as fallback/lower bound.
) -> List[Optional[Job]]:  # Returns best combined action list (`left_actions + right_actions`).
    """Prune left handoffs globally across (t, h) and evaluate right pool lazily."""  # Docstring explaining handoff dominance pruning and lazy right-pool evaluation.
    best_total = sum(a.value for a in seed_actions if a is not None)  # Initializes `best_total` from `seed_actions` score.

    # Sort (t_mid, h_mid) ascending; keep only strictly non-dominated handoffs  # Comment explaining handoff dominance filtering.
    sorted_items = sorted(left_states.items(), key=lambda kv: (kv[0][0], kv[0][1]))  # Sorts handoff states by `t_mid` ascending, then `h_mid` ascending.
    dom_by_h: Dict[int, int] = {}  # Maps temperature `prev_h -> highest score` seen at `<= prev_h` for earlier/equal `t_mid`.
    pruned_left: List[Tuple[int, int, int, int]] = []  # Stores non-dominated `(t_mid, h_mid, score_l, mask_l)` tuples.

    for (t_mid, h_mid), (sc_l, mask_l) in sorted_items:  # Iterates through sorted handoff states.
        # Check if any h' <= h_mid at t' <= t_mid already has score >= sc_l  # Comment stating the dominance condition.
        dominated = False  # Tracks whether current handoff is dominated.
        for prev_h, prev_sc in dom_by_h.items():  # Checks previously kept states (which have `t' <= t_mid` due to sort order).
            if prev_h <= h_mid and prev_sc >= sc_l:  # Cooler-or-equal heat (`prev_h <= h_mid`), earlier-or-equal time, and higher-or-equal score (`prev_sc >= sc_l`).
                dominated = True  # Current handoff cannot beat the dominating state on any shared constraint.
                break  # Stop checking further.
        if dominated:  # If dominated...
            continue  # ...skip this handoff.
        dom_by_h[h_mid] = sc_l  # Record score at `h_mid`.
        pruned_left.append((t_mid, h_mid, sc_l, mask_l))  # Keep this non-dominated handoff.

    by_h: Dict[int, List[Tuple[int, int, int]]] = {}  # Groups surviving handoffs by boundary temperature `h_mid`.
    min_t_by_h: Dict[int, int] = {}  # Earliest `t_mid` seen for each `h_mid`.
    max_sc_by_h: Dict[int, int] = {}  # Highest left score seen for each `h_mid`.
    for t_mid, h_mid, sc_l, mask_l in pruned_left:  # Loops over non-dominated handoffs.
        by_h.setdefault(h_mid, []).append((t_mid, sc_l, mask_l))  # Adds `(t_mid, sc_l, mask_l)` to `by_h[h_mid]`.
        if h_mid not in min_t_by_h or t_mid < min_t_by_h[h_mid]:  # Tracks earliest `t_mid` at `h_mid`.
            min_t_by_h[h_mid] = t_mid  # Updates earliest time.
        if h_mid not in max_sc_by_h or sc_l > max_sc_by_h[h_mid]:  # Tracks highest left score at `h_mid`.
            max_sc_by_h[h_mid] = sc_l  # Updates max left score.

    right_ub_by_rem = [_pool_ub(right_meta, 0, rem) for rem in range(T + 1)]  # Precomputes right-pool upper bound for every remaining time `0..T`.

    # Compute exact per-h_mid optimistic max total across actual (t_mid, sc_l) pairs  # Comment explaining optimistic ranking of boundary temperatures.
    best_opt_by_h: Dict[int, int] = {}  # Maps `h_mid -> highest optimistic combined score (sc_l + right_ub[T - t_mid])`.
    for h_mid, entries_h in by_h.items():  # Loops over each temperature `h_mid`.
        best_opt_by_h[h_mid] = max(sc_l + right_ub_by_rem[T - t_mid] for t_mid, sc_l, _ in entries_h)  # Computes best optimistic score possible starting from `h_mid`.

    ordered_hs = sorted(  # Orders boundary temperatures so the most promising `h_mid` values are evaluated first.
        by_h.keys(),  # Candidate handoff temperatures.
        key=lambda hm: (-best_opt_by_h[hm], min_t_by_h[hm], hm),  # Highest optimistic score first, then earliest handoff time, then lowest temperature.
    )  # Closes `sorted(...)`.

    win_left: Optional[Tuple[int, int, int]] = None  # Stores `(t_mid, mask_l, h_mid)` of winning left state if one beats `seed_actions`.
    win_right_parent: Optional[List[Dict[int, int]]] = None  # Stores winning right-pool DP `parent` table.
    win_right_end: Optional[Tuple[int, int, int]] = None  # Stores `(dt_r, mask_r, h_r)` of winning right state.

    for h_mid in ordered_hs:  # Evaluates right pool lazily for each candidate boundary temperature `h_mid`.
        viable_entries = [  # Filters handoffs at `h_mid` whose optimistic score can still exceed `best_total`.
            (t_mid, sc_l, mask_l)  # Kept handoff entry.
            for (t_mid, sc_l, mask_l) in by_h[h_mid]  # Checks each handoff at `h_mid`.
            if sc_l + right_ub_by_rem[T - t_mid] > best_total  # Prunes handoffs that cannot improve `best_total`.
        ]  # Closes list comprehension.
        if not viable_entries:  # If none can beat `best_total`...
            continue  # ...skip running right-pool DP for this `h_mid`.

        max_rem = max(T - t_mid for t_mid, _, _ in viable_entries)  # Longest remaining right-pool window needed for `h_mid`.
        min_rem_for_all = min(T - t_mid for t_mid, _, _ in viable_entries)  # Shortest remaining right-pool window among viable entries at `h_mid`.
        max_viable_sc = max(sc_l for _, sc_l, _ in viable_entries)  # Highest left score among viable entries at `h_mid`.
        min_needed_r = max(0, best_total - max_viable_sc)  # Minimum right-pool score needed to beat `best_total` from `max_viable_sc`.

        r_pref, r_parent = _dp_pool_states(  # Runs right-pool DP starting at temperature `h_mid` for up to `max_rem` time units.
            right_meta,  # Right-pool metadata.
            max_rem,  # Time budget for right-pool DP.
            h_mid,  # Handoff temperature from left pool becomes starting temperature of right pool.
            h_ambient,  # Ambient cooling floor.
            collect_all_th=False,  # Collects prefix-max best state per elapsed time `dt`.
            min_target_score=min_needed_r,  # Pruning threshold for right-pool DP.
            min_rem_for_all=min_rem_for_all,  # Minimum window threshold for raising `best_overall` during right DP.
        )  # Closes `_dp_pool_states(...)`.

        for t_mid, score_l, mask_l in viable_entries:  # Checks every viable left handoff at `h_mid` against computed right-pool results.
            rem_t = T - t_mid  # Remaining time available for right pool after `t_mid`.
            sc_r, dt_r, mask_r, h_r = r_pref[rem_t]  # Best right-pool score and end state fitting within `rem_t`.
            total = score_l + sc_r  # Combined total score of left + right schedules.
            if total > best_total:  # If this beats the current best total score...
                best_total = total  # ...update `best_total`...
                win_left = (t_mid, mask_l, h_mid)  # ...record winning left state...
                win_right_parent = r_parent  # ...record winning right parent table...
                win_right_end = (dt_r, mask_r, h_r)  # ...and record winning right end state.

    if win_left is None or win_right_parent is None or win_right_end is None:  # If no split combination beat `seed_actions`...
        return seed_actions  # ...fall back to `seed_actions`.

    actions_l = _reconstruct_dp_actions(  # Reconstructs chronological left-pool actions.
        left_meta.pool,  # Left jobs.
        left_meta.durations,  # Left durations.
        left_parent,  # Left parent table.
        win_left[0],  # Winning `t_mid`.
        win_left[1],  # Winning `mask_l`.
        win_left[2],  # Winning `h_mid`.
    )  # Closes `_reconstruct_dp_actions(...)`.
    actions_r = _reconstruct_dp_actions(  # Reconstructs chronological right-pool actions.
        right_meta.pool,  # Right jobs.
        right_meta.durations,  # Right durations.
        win_right_parent,  # Winning right parent table.
        win_right_end[0],  # Winning `dt_r`.
        win_right_end[1],  # Winning `mask_r`.
        win_right_end[2],  # Winning `h_r`.
    )  # Closes `_reconstruct_dp_actions(...)`.
    return actions_l + actions_r  # Concatenates left and right schedules into a single timeline action list.


def _merge_beam_pools(  # Merges Beam Search reachability states from left and right pools over top viable handoffs.
    left_meta: _PoolMeta,  # Left-pool metadata.
    right_meta: _PoolMeta,  # Right-pool metadata.
    left_states: Dict[Tuple[int, int], Tuple[int, int]],  # Left-pool `(t_mid, h_mid) -> (score_l, nid_l)`.
    l_parent: List[int],  # Left-pool linked parent node IDs.
    l_act: List[int],  # Left-pool linked node actions.
    T: int,  # Total time horizon `T`.
    h_ambient: int,  # Ambient floor temperature.
    seed_actions: List[Optional[Job]],  # Fallback baseline schedule.
) -> List[Optional[Job]]:  # Returns best combined action list found.
    """Merge beam-search pool reachability tables lazily over top viable handoffs."""  # Docstring describing bounded-width merge over top handoff temperatures.
    best_total = sum(a.value for a in seed_actions if a is not None)  # Initial lower bound from `seed_actions`.

    sorted_items = sorted(left_states.items(), key=lambda kv: (kv[0][0], kv[0][1]))  # Sorts left handoffs by `t_mid`, then `h_mid`.
    dom_by_h: Dict[int, int] = {}  # Tracks best score seen at `<= prev_h` for earlier/equal `t_mid`.
    pruned_left: List[Tuple[int, int, int, int]] = []  # Non-dominated `(t_mid, h_mid, sc_l, nid_l)` list.
    for (t_mid, h_mid), (sc_l, nid_l) in sorted_items:  # Iterates handoff candidates.
        dominated = False  # Dominance flag.
        for prev_h, prev_sc in dom_by_h.items():  # Checks earlier states.
            if prev_h <= h_mid and prev_sc >= sc_l:  # Dominated if cooler-or-equal heat and higher-or-equal score.
                dominated = True  # Mark dominated.
                break  # Stop checking.
        if dominated:  # Skip dominated handoff.
            continue  # Continue loop.
        dom_by_h[h_mid] = sc_l  # Record score at `h_mid`.
        pruned_left.append((t_mid, h_mid, sc_l, nid_l))  # Keep non-dominated handoff.

    right_ub_by_rem = [_pool_ub(right_meta, 0, rem) for rem in range(T + 1)]  # Precomputed right-pool upper bounds for `0..T`.
    by_h: Dict[int, List[Tuple[int, int, int]]] = {}  # Groups pruned handoffs by boundary temperature `h_mid`.
    for t_mid, h_mid, sc_l, nid_l in pruned_left:  # Loops over non-dominated handoffs.
        by_h.setdefault(h_mid, []).append((t_mid, sc_l, nid_l))  # Appends `(t_mid, sc_l, nid_l)` under `h_mid`.

    best_opt_by_h: Dict[int, int] = {  # Optimistic max score per boundary temperature `h_mid`.
        h_mid: max(sc_l + right_ub_by_rem[T - t_mid] for t_mid, sc_l, _ in entries_h)  # Best `sc_l + right_ub` at `h_mid`.
        for h_mid, entries_h in by_h.items()  # Over all `h_mid` keys.
    }  # Closes dict comprehension.
    ordered_hs = sorted(by_h.keys(), key=lambda hm: -best_opt_by_h[hm])[:3]  # Picks top 3 most promising boundary temperatures to keep merge fast on large `N`.

    win_left_nid: Optional[int] = None  # Winning left beam node ID.
    win_r_parent: Optional[List[int]] = None  # Winning right beam parent array.
    win_r_act: Optional[List[int]] = None  # Winning right beam action array.
    win_right_nid: Optional[int] = None  # Winning right beam node ID.

    for h_mid in ordered_hs:  # Evaluates right-pool beam search from each of the top `h_mid` values.
        viable_entries = [  # Keeps handoffs at `h_mid` whose optimistic bound beats `best_total`.
            (t_mid, sc_l, nid_l)  # Kept tuple.
            for (t_mid, sc_l, nid_l) in by_h[h_mid]  # Checks each handoff at `h_mid`.
            if sc_l + right_ub_by_rem[T - t_mid] > best_total  # Prunes non-improving handoffs.
        ]  # Closes list comprehension.
        if not viable_entries:  # Skip if none can beat `best_total`.
            continue  # Continue to next `h_mid`.
        max_rem = max(T - t_mid for t_mid, _, _ in viable_entries)  # Longest remaining time window from `h_mid`.
        r_pref, r_parent, r_act = _beam_pool_reachability(  # Runs right-pool Beam Search (`beam_width=100`) starting at `h_mid`.
            right_meta, max_rem, h_mid, h_ambient, beam_width=100, collect_all_th=False  # Arguments for right-pool beam run.
        )  # Closes `_beam_pool_reachability(...)`.
        for t_mid, score_l, nid_l in viable_entries:  # Evaluates each viable left handoff at `h_mid`.
            rem_t = T - t_mid  # Remaining time for right pool.
            sc_r, nid_r = r_pref[rem_t]  # Best right-pool `(score, end_node_id)` within `rem_t`.
            total = score_l + sc_r  # Combined total score.
            if total > best_total:  # If strictly better than `best_total`...
                best_total = total  # ...update `best_total`...
                win_left_nid = nid_l  # ...record winning left node ID...
                win_r_parent = r_parent  # ...record winning right parent array...
                win_r_act = r_act  # ...record winning right action array...
                win_right_nid = nid_r  # ...and record winning right node ID.

    if win_left_nid is None or win_r_parent is None or win_r_act is None or win_right_nid is None:  # Fallback if no merge beats `seed_actions`.
        return seed_actions  # Return `seed_actions`.

    actions_l = _reconstruct_linked_nodes(left_meta.pool, l_parent, l_act, win_left_nid)  # Reconstructs left-pool actions.
    actions_r = _reconstruct_linked_nodes(right_meta.pool, win_r_parent, win_r_act, win_right_nid)  # Reconstructs right-pool actions.
    return actions_l + actions_r  # Concatenates left and right schedules.


def _divide_conquer_actions(  # Orchestrates splitting jobs, choosing exact DP (`N <= 32`) vs Beam Search (`N > 32`), and merging.
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float,  # Cooling rate factor.
    h_init: int,  # Initial temperature at `t = 0`.
    h_ambient: int,  # Ambient floor temperature.
    h_max: int,  # Maximum temperature ceiling.
) -> List[Optional[Job]]:  # Returns schedule action sequence.
    n = len(jobs)  # Total number of jobs (`N`).
    if n == 0:  # Empty job list edge case.
        return []  # Return empty list.

    j_left, j_right = _partition_balanced_pools(jobs)  # Divides jobs into two interleaved thermal pools (`j_left`, `j_right`).
    if n <= EXACT_DC_LIMIT:  # Exact-DP regime (`N <= 32`): each pool has at most ~16 jobs (`ceil(32/2) = 16`).
        left_meta = _build_pool_meta(j_left, alpha, h_ambient, h_max, compute_masks=True)  # Builds metadata + bitmask arrays for left pool.
        right_meta = _build_pool_meta(j_right, alpha, h_ambient, h_max, compute_masks=True)  # Builds metadata + bitmask arrays for right pool.
        if n > 16:  # For `17 <= N <= 32`, uses Beam Search (`B=100`) as a fast initial lower bound instead of slow Greedy/exhaustive search.
            seed_actions = _solve_beam_search(  # Computes initial lower-bound schedule.
                jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max, beam_width=100  # Passes parameters and `beam_width=100`.
            )  # Closes `_solve_beam_search(...)`.
        else:  # For `N <= 16`, uses fast Greedy baseline as the initial lower bound.
            seed_actions = greedy_actions(  # Computes Greedy seed schedule.
                jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max  # Passes parameters.
            )  # Closes `greedy_actions(...)`.
        seed_score = sum(a.value for a in seed_actions if a is not None)  # Computes initial lower-bound score.
        joint_sorted = _build_joint_sorted(left_meta, right_meta)  # Builds combined density-sorted list for joint upper-bound pruning.
        left_states, left_parent = _dp_pool_states(  # Runs left-pool DP up to `T` to gather `(t_mid, h_mid)` handoff states.
            left_meta,  # Left-pool metadata.
            T,  # Max time `T`.
            h_init,  # Starting temperature `h_init`.
            h_ambient,  # Ambient cooling floor.
            collect_all_th=True,  # Collects `(t, h)` handoff states.
            min_target_score=seed_score,  # Initial pruning threshold.
            joint_sorted=joint_sorted,  # Joint upper bound helper.
        )  # Closes `_dp_pool_states(...)`.
        return _merge_exact_pools(  # Evaluates right pool against pruned left handoffs and returns best combined schedule.
            left_meta, right_meta, left_states, left_parent, T, h_ambient, seed_actions  # Passes pools, left states, parents, `T`, `h_ambient`, and fallback seed.
        )  # Closes `_merge_exact_pools(...)`.

    left_meta = _build_pool_meta(j_left, alpha, h_ambient, h_max, compute_masks=False)  # Large-`N` regime (`N > 32`): skips `2^n` mask arrays to save memory.
    right_meta = _build_pool_meta(j_right, alpha, h_ambient, h_max, compute_masks=False)  # Skips `2^n` mask arrays for right pool as well.
    seed_actions = greedy_actions(  # Computes Greedy lower bound for `N > 32`.
        jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max  # Passes parameters.
    )  # Closes `greedy_actions(...)`.
    left_states, l_parent, l_act = _beam_pool_reachability(  # Runs Beam Search on left pool to gather reachability states.
        left_meta, T, h_init, h_ambient, beam_width=BEAM_WIDTH, collect_all_th=True  # Uses `BEAM_WIDTH = 200` and collects `(t, h)` states.
    )  # Closes `_beam_pool_reachability(...)`.
    return _merge_beam_pools(  # Merges left beam states with right beam evaluations over top handoffs.
        left_meta, right_meta, left_states, l_parent, l_act, T, h_ambient, seed_actions  # Passes pools, beam outputs, `T`, `h_ambient`, and fallback seed.
    )  # Closes `_merge_beam_pools(...)`.


def solve_divide_conquer(  # Public entry point for the hybrid Divide & Conquer solver.
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float = DEFAULT_ALPHA,  # Cooling rate factor.
    h_init: int = H_INIT,  # Initial temperature.
    h_ambient: int = H_AMBIENT,  # Ambient floor temperature.
    h_max: int = H_MAX,  # Maximum temperature ceiling.
) -> SolveResponse:  # Returns standardized `SolveResponse`.
    """Solve via Hybrid Divide & Conquer + DP Merge (N <= 32) or Beam fallback."""  # Docstring summarizing solver behavior.
    algo_name = "Hybrid_DC_DP" if len(jobs) <= EXACT_DC_LIMIT else "Hybrid_DC_Beam"  # Sets reported algorithm name based on whether `N <= 32`.
    return profile_and_build(  # Runs `_divide_conquer_actions` under timing/memory profiling and builds a validated `SolveResponse`.
        algorithm_name=algo_name,  # Sets algorithm label.
        solve_fn=lambda: _divide_conquer_actions(  # Zero-arg callable invoking `_divide_conquer_actions`.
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
