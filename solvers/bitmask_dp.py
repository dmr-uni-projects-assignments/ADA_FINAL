"""Exact Bitmask DP (N <= 16) with Greedy seeding, fractional UB & Pareto pruning + Beam fallback."""  # Module docstring: explains that this file implements exact Bitmask DP for small N (<=16) and Beam Search for larger N.

from __future__ import annotations  # Enables modern type annotations and forward references.

import heapq  # Imports Python's heap queue module (used here for `nlargest` to keep the top `beam_width` states).
from typing import Dict, List, Optional, Tuple  # Imports standard typing helpers for dicts, lists, optional values, and tuples.

from models import Job, SolveResponse  # Imports `Job` and `SolveResponse` models from `models.py`.
from physics import (  # Imports thermal constants and transition math from `physics.py`.
    DEFAULT_ALPHA,  # Default cooling rate (`0.15`).
    H_AMBIENT,  # Ambient minimum temperature floor (`40`).
    H_INIT,  # Initial temperature (`40`).
    H_MAX,  # Maximum temperature ceiling (`100`).
    next_temp,  # Function computing next temperature after cooling and adding `delta_h`.
)  # Closes import from `physics`.
from solvers._profile import profile_and_build  # Imports runner that measures runtime/memory and constructs a validated `SolveResponse`.
from solvers.greedy import greedy_actions  # Imports Greedy baseline to provide an initial lower bound ("seed") for exact DP.

EXACT_BITMASK_LIMIT = 16  # Threshold for number of jobs `N`: exact Bitmask DP runs when `N <= 16`, Beam Search when `N > 16`.
BEAM_WIDTH = 200  # Number of top states (`B = 200`) kept per time step when falling back to Beam Search.


def _merge_pareto_frontier(  # Helper that filters candidate `(heat, score)` pairs against an existing non-dominated frontier.
    existing: List[Tuple[int, int]],  # Previously accepted non-dominated `(h, sc)` points, sorted by `h` ascending.
    candidates: List[Tuple[int, int]],  # New candidate `(h, sc)` points for the same bitmask, sorted by `h` ascending.
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:  # Returns `(kept_candidates, updated_merged_frontier)`.
    """Filter `candidates` (sorted by h) against `existing` across-time frontier.

    Returns (kept_candidates, updated_frontier).
    A candidate (h, sc) is kept only if no point with h' <= h in `existing` or
    earlier in `candidates` achieved sc' >= sc.
    """  # Docstring explaining dominance / Pareto optimality filtering.
    kept: List[Tuple[int, int]] = []  # Candidate points that are not dominated and should be expanded further.
    merged: List[Tuple[int, int]] = []  # Combined non-dominated frontier of `(h, sc)` points across time.
    ei = 0  # Pointer into `existing`.
    ci = 0  # Pointer into `candidates`.
    elen = len(existing)  # Length of `existing`.
    clen = len(candidates)  # Length of `candidates`.
    max_sc = -1  # Tracks highest score seen so far at any temperature `<=` current temperature.

    while ei < elen or ci < clen:  # Two-pointer merge loop over `existing` and `candidates` in increasing temperature `h` order.
        if ei < elen and (ci >= clen or existing[ei][0] <= candidates[ci][0]):  # Picks from `existing` if its heat `h` is smaller or equal (or `candidates` is exhausted).
            eh, esc = existing[ei]  # Unpacks `(heat, score)` from `existing`.
            ei += 1  # Advances `existing` pointer.
            if esc > max_sc:  # Only keeps in frontier if this score strictly beats any lower-or-equal-heat score seen so far.
                merged.append((eh, esc))  # Adds non-dominated point to `merged`.
                max_sc = esc  # Updates `max_sc` threshold.
        else:  # Otherwise, picks the next point from `candidates`.
            ch, csc = candidates[ci]  # Unpacks `(heat, score)` from `candidates`.
            ci += 1  # Advances `candidates` pointer.
            if csc > max_sc:  # If no earlier/cooler point had `>=` score, this candidate is non-dominated!
                kept.append((ch, csc))  # Keeps candidate to expand in DP transitions.
                merged.append((ch, csc))  # Also adds it to the updated frontier.
                max_sc = csc  # Updates `max_sc` threshold.

    return kept, merged  # Returns newly kept candidates and the updated Pareto frontier.


def _solve_exact_bitmask(  # Core exact Dynamic Programming solver over `(time, bitmask, temperature)` states.
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float,  # Cooling rate factor.
    h_init: int,  # Initial temperature at `t = 0`.
    h_ambient: int,  # Ambient floor temperature.
    h_max: int,  # Maximum temperature ceiling.
) -> List[Optional[Job]]:  # Returns optimal (or seeded) list of `Job` and `None` (`IDLE`) actions.
    """Exact dynamic programming over (mask, t, h) with Greedy bound & cross-time Pareto pruning."""  # Docstring summarizing exact DP + pruning.
    n = len(jobs)  # Number of jobs (`N`).
    if n == 0:  # Base case: no jobs to schedule.
        return []  # Return empty schedule.

    # Seed lower bound using Greedy (< 0.1 ms)  # Comment explaining warm-start / initial lower bound from Greedy.
    seed_actions = greedy_actions(jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max)  # Computes a quick valid Greedy schedule.
    best_score = sum(a.value for a in seed_actions if a is not None)  # Initializes incumbent `best_score` to Greedy's total score.

    durations = [j.duration for j in jobs]  # Array of job durations indexed `0..n-1`.
    values = [j.value for j in jobs]  # Array of job values indexed `0..n-1`.
    deltas = [j.delta_h for j in jobs]  # Array of job heat deltas indexed `0..n-1`.
    density_order = sorted(range(n), key=lambda idx: (-(values[idx] / durations[idx]), -values[idx]))  # Job indices sorted from highest value density (`value/duration`) to lowest.
    densities = [values[i] / durations[i] for i in range(n)]  # Precomputed value-per-time-unit ratios for each job.

    num_masks = 1 << n  # Total number of job subsets (`2^N`), represented as bitmasks `0` to `(2^N) - 1`.
    full_mask = num_masks - 1  # Bitmask with all `n` bits set to `1`.

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]  # Precomputed transition table `trans[h][i]`: next temp after job `i` from `h`, or `-1` if `> h_max`.
    cool_table: List[int] = [h_ambient] * (h_max + 1)  # Precomputed idle-cooling table `cool_table[h]`: next temp after 1 `IDLE` step from `h`.
    for h in range(h_ambient, h_max + 1):  # Iterates through every possible temperature `h` up to `h_max`.
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)  # Caches temperature after 1 idle step (`delta_h = 0`).
        for i in range(n):  # Loops over each job `i`.
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)  # Computes next temperature if job `i` runs from `h`.
            if nh <= h_max:  # Checks if next temperature respects the `h_max` thermal ceiling.
                trans[h][i] = nh  # Saves valid next temperature; invalid/overheating transitions stay `-1`.

    min_rem_dur = [T + 1] * num_masks  # `min_rem_dur[mask]`: shortest duration among jobs NOT yet scheduled in `mask`.
    rem_val_sum = [0] * num_masks  # `rem_val_sum[mask]`: sum of values of all jobs NOT yet scheduled in `mask`.
    for mask in range(full_mask):  # Loops over all proper subsets (`0` to `2^N - 2`).
        md = T + 1  # Tracks smallest duration among remaining (unscheduled) jobs.
        vs = 0  # Tracks sum of values among remaining (unscheduled) jobs.
        for i in range(n):  # Checks every job bit `i`.
            if not (mask & (1 << i)):  # If bit `i` is `0`, job `i` has not been scheduled yet.
                if durations[i] < md:  # Updates shortest remaining job duration.
                    md = durations[i]  # Sets new minimum duration.
                vs += values[i]  # Adds job `i`'s value to remaining value sum.
        min_rem_dur[mask] = md  # Stores shortest remaining duration for `mask`.
        rem_val_sum[mask] = vs  # Stores total remaining value for `mask`.

    def upper_bound(mask: int, rem_time: int) -> int:  # Optimistic fractional-knapsack upper bound on extra score achievable from `mask` in `rem_time`.
        if rem_val_sum[mask] + 0 == 0 or rem_time <= 0:  # If no remaining jobs have value or no time is left...
            return 0  # ...no additional score is possible.
        cap = rem_time  # Remaining time capacity.
        bound = 0  # Accumulated optimistic score bound.
        for i in density_order:  # Iterates jobs in descending order of `value / duration`.
            if not (mask & (1 << i)):  # Only considers jobs not already used in `mask`.
                d = durations[i]  # Duration of job `i`.
                if d <= cap:  # If full job fits in remaining optimistic capacity `cap`...
                    cap -= d  # ...subtract duration...
                    bound += values[i]  # ...add full job value...
                    if cap == 0:  # If capacity is completely used...
                        return bound  # ...return upper bound immediately.
                else:  # Fractional relaxation: take a fraction of job `i` to fill remaining `cap`.
                    return bound + int(cap * densities[i]) + 1  # Add fractional value plus `+ 1` safety buffer so bound is never underestimated.
        return bound  # Return total bound if all remaining jobs fit within `cap`.

    dp: List[Dict[int, Dict[int, int]]] = [dict() for _ in range(T + 1)]  # `dp[t][mask][h] = max_score` reaching `(t, mask, h)`.
    parent: List[Dict[int, int]] = [dict() for _ in range(T + 1)]  # `parent[t][(mask << 7) | h]` packs `(action_code << 7) | prev_h` for path reconstruction.
    dom_frontier: Dict[int, List[Tuple[int, int]]] = {}  # Maps `mask -> list of non-dominated (h, score)` pairs seen up to current `t`.

    dp[0][0] = {h_init: 0}  # Initial state at `t = 0`, empty mask `0`, temperature `h_init`, score `0`.

    found_strictly_better = False  # Tracks whether DP found a schedule strictly beating Greedy's `seed_actions`.
    best_t = 0  # Time `t` of the best state found so far.
    best_mask = 0  # Bitmask of the best state found so far.
    best_h = h_init  # Temperature `h` of the best state found so far.

    for t in range(T):  # Iterates time step `t` from `0` to `T - 1`.
        layer = dp[t]  # States currently at time `t`.
        if not layer:  # If no states exist at time `t`...
            continue  # ...skip to next time step.
        rem_time = T - t  # Remaining time available from `t` to `T`.

        for mask, h_scores in layer.items():  # Iterates over each reached subset `mask` at time `t` and its `{h: score}` map.
            # Same-layer Pareto filter sorted by h  # Comment explaining intra-layer dominance filtering before cross-time frontier merge.
            cands: List[Tuple[int, int]] = []  # Non-dominated `(h, score)` candidates within this `(t, mask)` bucket.
            max_s = -1  # Highest score seen so far at lower or equal temperature `h_val`.
            for h_val in sorted(h_scores.keys()):  # Iterates temperatures `h_val` in ascending order (cooler first).
                sc = h_scores[h_val]  # Score at `(t, mask, h_val)`.
                if sc > best_score:  # If this state already beats the best known score...
                    best_score = sc  # ...update `best_score`...
                    best_t = t  # ...record `best_t`...
                    best_mask = mask  # ...record `best_mask`...
                    best_h = h_val  # ...record `best_h`...
                    found_strictly_better = True  # ...and mark that we beat the Greedy seed.
                if sc > max_s:  # Only keep if `sc` is higher than any cooler (`<= h_val`) state's score.
                    cands.append((h_val, sc))  # Adds `(h_val, sc)` as a non-dominated candidate.
                    max_s = sc  # Updates `max_s`.

            if not cands:  # Defensive check: if no candidates exist...
                continue  # ...skip.

            prev_dom = dom_frontier.get(mask)  # Retrieves previously seen non-dominated `(h, score)` frontier for this `mask`.
            if prev_dom:  # If we already saw this subset `mask` at an earlier time `t' < t`...
                pareto, updated_dom = _merge_pareto_frontier(prev_dom, cands)  # ...filter out candidates dominated by earlier/cooler/higher-score states.
                dom_frontier[mask] = updated_dom  # Updates stored frontier for `mask`.
                if not pareto:  # If all candidates for `mask` were dominated...
                    continue  # ...prune them completely!
            else:  # First time seeing this `mask`...
                pareto = cands  # ...all intra-layer non-dominated candidates are kept...
                dom_frontier[mask] = cands  # ...and initialize `dom_frontier[mask]`.

            md = min_rem_dur[mask]  # Shortest duration among remaining unscheduled jobs.
            if md > rem_time:  # If no remaining job can finish before `T`...
                continue  # ...no more jobs can be scheduled from this state.

            max_kept_s = pareto[-1][1]  # Highest score among kept candidates in `pareto`.
            if max_kept_s + rem_val_sum[mask] <= best_score:  # Trivial upper bound: even if EVERY remaining job could run, score wouldn't beat `best_score`.
                continue  # Prune this `(t, mask)` group.
            if max_kept_s + upper_bound(mask, rem_time) <= best_score:  # Tighter fractional upper bound check.
                continue  # Prune this `(t, mask)` group.

            for i in range(n):  # Tries running each unscheduled job `i` next.
                bit = 1 << i  # Bit mask for job `i`.
                if not (mask & bit):  # Checks job `i` hasn't been scheduled yet.
                    d = durations[i]  # Duration of job `i`.
                    if d <= rem_time:  # Checks job `i` finishes within remaining time `rem_time`.
                        nt = t + d  # Next time step after job `i` completes.
                        nmask = mask | bit  # New bitmask with job `i` marked scheduled.
                        nmask_shift = nmask << 7  # Pre-shifts `nmask` by 7 bits to pack with temperature `nh` (`0..127`) as parent lookup key.
                        v = values[i]  # Value earned by running job `i`.
                        act_code = (i + 1) << 7  # Encodes action as `i + 1` (shifted left 7 bits) so `0` can mean `IDLE`.
                        dest_bucket = dp[nt].setdefault(nmask, {})  # Gets or creates `{h: score}` dictionary at `(nt, nmask)`.
                        dest_parent = parent[nt]  # Parent backpointer dictionary at time `nt`.
                        for h_val, sc in pareto:  # Transitions from each surviving `(h_val, sc)` in `pareto`.
                            nh = trans[h_val][i]  # Looks up next temperature from `h_val` after job `i`.
                            if nh != -1:  # Only valid if temperature stays `<= h_max`.
                                nscore = sc + v  # New score after completing job `i`.
                                if nscore > dest_bucket.get(nh, -1):  # If this path gives a strictly higher score to `(nt, nmask, nh)`...
                                    dest_bucket[nh] = nscore  # ...update DP score...
                                    dest_parent[nmask_shift | nh] = act_code | h_val  # ...and record packed backpointer `(action, previous_h)`.

            if 1 + md <= rem_time:  # Only considers an `IDLE` step if at least one remaining job can still fit after idling 1 unit.
                nt = t + 1  # Advances time by 1 for `IDLE`.
                mask_shift = mask << 7  # Pre-shifts `mask` by 7 bits for parent key.
                dest_bucket = dp[nt].setdefault(mask, {})  # Target `{h: score}` bucket at `(t + 1, mask)`.
                dest_parent = parent[nt]  # Parent backpointer dictionary at `t + 1`.
                for h_val, sc in pareto:  # Loops over surviving `(h_val, sc)` pairs.
                    if h_val > h_ambient:  # Only idle to cool if currently above `h_ambient`.
                        nh = cool_table[h_val]  # Cooled temperature after 1 idle step.
                        if sc > dest_bucket.get(nh, -1):  # If this path gives a strictly higher score to `(t + 1, mask, nh)`...
                            dest_bucket[nh] = sc  # ...update DP score (score unchanged on idle)...
                            dest_parent[mask_shift | nh] = h_val  # ...and record `act_code = 0` (`IDLE`) plus `h_val`.

        dp[t] = {}  # Frees memory for completed layer `dp[t]` (forward DP only needs `dp[t']` for `t' > t`).

    for mask, h_scores in dp[T].items():  # Checks final states that reached exact end time `t = T`.
        for h_val, sc in h_scores.items():  # Loops over temperatures and scores at `t = T`.
            if sc > best_score:  # Updates best solution if a state at `t = T` beats `best_score`.
                best_score = sc  # Updates `best_score`.
                best_t = T  # Records `best_t = T`.
                best_mask = mask  # Records `best_mask`.
                best_h = h_val  # Records `best_h`.
                found_strictly_better = True  # Marks that an improvement over Greedy was found.

    if not found_strictly_better:  # If no DP state beat Greedy's initial score...
        return seed_actions  # ...return the Greedy schedule directly.

    reversed_actions: List[Optional[Job]] = []  # Collects actions in reverse order while walking `parent` pointers backward from `best_t` to `0`.
    ct, cm, ch = best_t, best_mask, best_h  # Starts reconstruction at winning state `(best_t, best_mask, best_h)`.
    while ct > 0:  # Walks backward until time reaches `0`.
        packed = parent[ct][(cm << 7) | ch]  # Fetches packed integer `(act_code << 7) | prev_h` at `(ct, cm, ch)`.
        act_code = packed >> 7  # Extracts action code (`0` = `IDLE`, `i + 1` = job index `i`).
        ph = packed & 127  # Extracts previous temperature `ph` (mask `0b1111111` = `127`).
        if act_code == 0:  # Action was `IDLE`...
            reversed_actions.append(None)  # ...record `None`...
            ct -= 1  # ...and step backward 1 time unit.
        else:  # Action was running job `job_idx`...
            job_idx = act_code - 1  # ...decode 0-based job index...
            reversed_actions.append(jobs[job_idx])  # ...record `Job`...
            ct -= durations[job_idx]  # ...step backward by job's duration...
            cm ^= 1 << job_idx  # ...and clear bit `job_idx` in `cm` using XOR (`^`).
        ch = ph  # Updates current temperature cursor `ch` to previous temperature `ph`.

    reversed_actions.reverse()  # Reverses the collected actions so they run forward from `t = 0`.
    return reversed_actions  # Returns the reconstructed action list.


def _solve_beam_search(  # Heuristic/approximate Beam Search solver for larger `N` (`N > 16`).
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float,  # Cooling rate factor.
    h_init: int,  # Initial temperature at `t = 0`.
    h_ambient: int,  # Ambient floor temperature.
    h_max: int,  # Maximum temperature ceiling.
    beam_width: int = BEAM_WIDTH,  # Max number of states retained at each time `t` (`B = 200`).
) -> List[Optional[Job]]:  # Returns an approximate schedule of `Job` and `None` (`IDLE`) actions.
    """Beam search fallback (B = 200) ranked by score and thermal headroom at each t."""  # Docstring summarizing Beam Search ranking/pruning.
    n = len(jobs)  # Number of jobs (`N`).
    if n == 0:  # Empty job list edge case.
        return []  # Return empty schedule.

    durations = [j.duration for j in jobs]  # Job durations array.
    values = [j.value for j in jobs]  # Job values array.
    deltas = [j.delta_h for j in jobs]  # Job thermal deltas array.
    bits = [1 << i for i in range(n)]  # Precomputed single-bit masks `2^i` for each job `i`.
    order = sorted(range(n), key=lambda i: (-(values[i] / durations[i]), -values[i], deltas[i]))  # Jobs ordered by highest density, then value, then lowest `delta_h`.
    expand_cap = 24 if n > 32 else n  # Caps branching factor per state to at most 24 candidate jobs when `n > 32` to keep large `N` fast.

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]  # Precomputed valid next-temperature table `trans[h][i]`.
    cool_table: List[int] = [h_ambient] * (h_max + 1)  # Precomputed idle-cooling table `cool_table[h]`.
    for h in range(h_ambient, h_max + 1):  # Fills transition and cooling tables for all temperatures up to `h_max`.
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)  # Cools by 1 idle tick from `h`.
        for i in range(n):  # Checks every job `i`.
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)  # Computes next temperature after job `i`.
            if nh <= h_max:  # Keeps transition only if within thermal ceiling `h_max`.
                trans[h][i] = nh  # Stores next temperature.

    # Linked-list backpointers avoid copying path tuples at every transition  # Comment explaining memory-efficient path storage via an implicit parent tree.
    node_parent: List[int] = [-1]  # `node_parent[nid]` points to parent node ID (`-1` for root).
    node_act: List[int] = [-2]  # `node_act[nid]` stores action (`-2` = root/none, `-1` = `IDLE`, `>= 0` = job index).

    # buckets[t]: dict[(used_mask, h), (score, node_id)]  # Comment showing structure of `buckets[t]`.
    buckets: List[Dict[Tuple[int, int], Tuple[int, int]]] = [dict() for _ in range(T + 1)]  # Maps `(used_mask, h) -> (score, node_id)` at time `t`.
    buckets[0][(0, h_init)] = (0, 0)  # Seeds initial state at `t = 0`, mask `0`, heat `h_init`, score `0`, root `node_id = 0`.

    best_score = 0  # Best score seen across all visited states.
    best_node = 0  # Node ID corresponding to `best_score`.

    for t in range(T):  # Steps forward through time `t = 0 .. T - 1`.
        bucket = buckets[t]  # States reaching time `t`.
        if not bucket:  # If no states reached time `t`...
            continue  # ...move to next `t`.

        if len(bucket) > beam_width:  # If more states exist than the beam width limit `B`...
            ranked = heapq.nlargest(  # ...selects only the top `beam_width` states...
                beam_width,  # ...keeping `B` states...
                bucket.items(),  # ...from current bucket...
                key=lambda kv: (kv[1][0], -kv[0][1]),  # ...ranked primarily by highest `score` (`kv[1][0]`) and secondarily by lowest temperature `h` (`-kv[0][1]`).
            )  # Closes `heapq.nlargest(...)`.
        else:  # If number of states is already `<= beam_width`...
            ranked = list(bucket.items())  # ...keep all states in `bucket`.

        rem_time = T - t  # Remaining time before `T`.
        for (used_mask, h), (score, node_id) in ranked:  # Expands each state kept in the beam.
            if score > best_score:  # Updates global best if this state beats `best_score`.
                best_score = score  # Sets new best score.
                best_node = node_id  # Sets new best node ID.

            t_row = trans[h]  # Valid next temperatures from heat `h`.
            expanded = 0  # Counts how many job branches are expanded from this state.
            for i in order:  # Tries jobs in pre-sorted density/value/heat order.
                bit = bits[i]  # Bitmask for job `i`.
                if not (used_mask & bit):  # Checks job `i` is unused in `used_mask`.
                    d = durations[i]  # Duration of job `i`.
                    if d <= rem_time:  # Checks job `i` fits in remaining time `rem_time`.
                        nh = t_row[i]  # Next temperature if job `i` runs.
                        if nh != -1:  # Checks thermal safety (`nh <= h_max`).
                            nt = t + d  # Completion time of job `i`.
                            nkey = (used_mask | bit, nh)  # Next state key `(new_mask, next_temp)`.
                            nscore = score + values[i]  # Next cumulative score.
                            dest = buckets[nt]  # Target bucket at time `nt`.
                            existing = dest.get(nkey)  # Checks if `(new_mask, next_temp)` is already in `buckets[nt]`.
                            if existing is None or nscore > existing[0]:  # Keeps only the highest-scoring path to `nkey` at time `nt`.
                                new_nid = len(node_parent)  # Allocates new tree node ID.
                                node_parent.append(node_id)  # Links new node to parent `node_id`.
                                node_act.append(i)  # Records job index `i` as the action taken.
                                dest[nkey] = (nscore, new_nid)  # Stores `(nscore, new_nid)` in `buckets[nt]`.
                            expanded += 1  # Increments expanded branch counter.
                            if expanded >= expand_cap:  # Stops expanding more jobs from this state once `expand_cap` is reached.
                                break  # Break out of job loop.

            if h > h_ambient:  # Also considers idling 1 step to cool if above `h_ambient`.
                nt = t + 1  # Next time step is `t + 1`.
                nkey = (used_mask, cool_table[h])  # Same mask, cooled temperature.
                dest = buckets[nt]  # Target bucket at `t + 1`.
                existing = dest.get(nkey)  # Checks existing entry at `nkey` for time `t + 1`.
                if existing is None or score > existing[0]:  # Keeps if first visit or better score at `nkey`.
                    new_nid = len(node_parent)  # Allocates new tree node ID.
                    node_parent.append(node_id)  # Links to parent `node_id`.
                    node_act.append(-1)  # Uses `-1` to represent an `IDLE` action.
                    dest[nkey] = (score, new_nid)  # Stores `(score, new_nid)` at `t + 1`.

        buckets[t] = {}  # Clears bucket `t` to reclaim memory as time advances.

    for (_used_mask, _h), (score, node_id) in buckets[T].items():  # Checks final states at `t = T`.
        if score > best_score:  # Updates best solution if a state at `t = T` beats `best_score`.
            best_score = score  # Updates `best_score`.
            best_node = node_id  # Updates `best_node`.

    rev: List[Optional[Job]] = []  # Reconstructs action list in reverse by following `node_parent` from `best_node`.
    cur = best_node  # Starts at best leaf/node.
    while cur > 0:  # Walks up parent pointers until reaching root (`0`).
        act = node_act[cur]  # Action taken to reach `cur`.
        rev.append(None if act == -1 else jobs[act])  # Appends `None` for idle (`-1`) or `jobs[act]` for a job.
        cur = node_parent[cur]  # Moves to parent node ID.
    rev.reverse()  # Reverses list so actions are in chronological order from `t = 0`.
    return rev  # Returns reconstructed schedule.


def solve_bitmask_dp(  # Public entry point that chooses exact Bitmask DP (`N <= 16`) or Beam Search (`N > 16`).
    jobs: List[Job],  # Candidate jobs list.
    T: int,  # Total time budget `T`.
    alpha: float = DEFAULT_ALPHA,  # Cooling rate factor.
    h_init: int = H_INIT,  # Initial temperature.
    h_ambient: int = H_AMBIENT,  # Ambient floor temperature.
    h_max: int = H_MAX,  # Maximum temperature ceiling.
) -> SolveResponse:  # Returns standardized `SolveResponse`.
    """Solve via exact Bitmask DP for N <= 16, or Beam Search (B=200) for N > 16."""  # Docstring explaining automatic exact-to-beam switching.
    is_exact = len(jobs) <= EXACT_BITMASK_LIMIT  # `True` if `N <= 16` (exact DP), `False` if `N > 16` (Beam Search fallback).
    algo_name = "Bitmask_DP" if is_exact else "Bitmask_DP_Beam"  # Reports `"Bitmask_DP"` or `"Bitmask_DP_Beam"` in output metadata.
    return profile_and_build(  # Executes chosen solver under profiling and constructs a validated `SolveResponse`.
        algorithm_name=algo_name,  # Sets algorithm name.
        solve_fn=lambda: (  # Zero-arg callable invoking exact DP or Beam Search.
            _solve_exact_bitmask(jobs, T, alpha, h_init, h_ambient, h_max)  # Exact solver for `N <= 16`.
            if is_exact  # Condition for exact solver.
            else _solve_beam_search(  # Approximate beam solver for `N > 16`.
                jobs, T, alpha, h_init, h_ambient, h_max, beam_width=BEAM_WIDTH  # Passes `BEAM_WIDTH = 200`.
            )  # Closes `_solve_beam_search(...)`.
        ),  # Closes lambda.
        T=T,  # Passes `T` for timeline/validation.
        alpha=alpha,  # Passes `alpha` for thermal verification.
        h_init=h_init,  # Passes `h_init` for thermal verification.
        h_ambient=h_ambient,  # Passes `h_ambient` for thermal verification.
        h_max=h_max,  # Passes `h_max` for thermal verification.
    )  # Closes `profile_and_build(...)`.
