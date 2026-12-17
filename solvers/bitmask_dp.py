"""Exact Bitmask DP (N <= 16) with Greedy seeding, fractional UB & Pareto pruning + Beam fallback."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

from models import Job, SolveResponse
from physics import (
    DEFAULT_ALPHA,
    H_AMBIENT,
    H_INIT,
    H_MAX,
    next_temp,
)
from solvers._profile import profile_and_build
from solvers.greedy import greedy_actions

EXACT_BITMASK_LIMIT = 16
BEAM_WIDTH = 200


def _merge_pareto_frontier(
    existing: List[Tuple[int, int]],
    candidates: List[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Filter `candidates` (sorted by h) against `existing` across-time frontier.

    Returns (kept_candidates, updated_frontier).
    A candidate (h, sc) is kept only if no point with h' <= h in `existing` or
    earlier in `candidates` achieved sc' >= sc.
    """
    kept: List[Tuple[int, int]] = []
    merged: List[Tuple[int, int]] = []
    ei = 0
    ci = 0
    elen = len(existing)
    clen = len(candidates)
    max_sc = -1

    while ei < elen or ci < clen:
        if ei < elen and (ci >= clen or existing[ei][0] <= candidates[ci][0]):
            eh, esc = existing[ei]
            ei += 1
            if esc > max_sc:
                merged.append((eh, esc))
                max_sc = esc
        else:
            ch, csc = candidates[ci]
            ci += 1
            if csc > max_sc:
                kept.append((ch, csc))
                merged.append((ch, csc))
                max_sc = csc

    return kept, merged


def _solve_exact_bitmask(
    jobs: List[Job],
    T: int,
    alpha: float,
    h_init: int,
    h_ambient: int,
    h_max: int,
) -> List[Optional[Job]]:
    """Exact dynamic programming over (mask, t, h) with Greedy bound & cross-time Pareto pruning."""
    n = len(jobs)
    if n == 0:
        return []

    # Seed lower bound using Greedy (< 0.1 ms)
    seed_actions = greedy_actions(jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max)
    best_score = sum(a.value for a in seed_actions if a is not None)

    durations = [j.duration for j in jobs]
    values = [j.value for j in jobs]
    deltas = [j.delta_h for j in jobs]
    density_order = sorted(range(n), key=lambda idx: (-(values[idx] / durations[idx]), -values[idx]))
    densities = [values[i] / durations[i] for i in range(n)]

    num_masks = 1 << n
    full_mask = num_masks - 1

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]
    cool_table: List[int] = [h_ambient] * (h_max + 1)
    for h in range(h_ambient, h_max + 1):
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)
        for i in range(n):
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)
            if nh <= h_max:
                trans[h][i] = nh

    min_rem_dur = [T + 1] * num_masks
    rem_val_sum = [0] * num_masks
    for mask in range(full_mask):
        md = T + 1
        vs = 0
        for i in range(n):
            if not (mask & (1 << i)):
                if durations[i] < md:
                    md = durations[i]
                vs += values[i]
        min_rem_dur[mask] = md
        rem_val_sum[mask] = vs

    def upper_bound(mask: int, rem_time: int) -> int:
        if rem_val_sum[mask] + 0 == 0 or rem_time <= 0:
            return 0
        cap = rem_time
        bound = 0
        for i in density_order:
            if not (mask & (1 << i)):
                d = durations[i]
                if d <= cap:
                    cap -= d
                    bound += values[i]
                    if cap == 0:
                        return bound
                else:
                    return bound + int(cap * densities[i]) + 1
        return bound

    dp: List[Dict[int, Dict[int, int]]] = [dict() for _ in range(T + 1)]
    parent: List[Dict[int, int]] = [dict() for _ in range(T + 1)]
    dom_frontier: Dict[int, List[Tuple[int, int]]] = {}

    dp[0][0] = {h_init: 0}

    found_strictly_better = False
    best_t = 0
    best_mask = 0
    best_h = h_init

    for t in range(T):
        layer = dp[t]
        if not layer:
            continue
        rem_time = T - t

        for mask, h_scores in layer.items():
            # Same-layer Pareto filter sorted by h
            cands: List[Tuple[int, int]] = []
            max_s = -1
            for h_val in sorted(h_scores.keys()):
                sc = h_scores[h_val]
                if sc > best_score:
                    best_score = sc
                    best_t = t
                    best_mask = mask
                    best_h = h_val
                    found_strictly_better = True
                if sc > max_s:
                    cands.append((h_val, sc))
                    max_s = sc

            if not cands:
                continue

            prev_dom = dom_frontier.get(mask)
            if prev_dom:
                pareto, updated_dom = _merge_pareto_frontier(prev_dom, cands)
                dom_frontier[mask] = updated_dom
                if not pareto:
                    continue
            else:
                pareto = cands
                dom_frontier[mask] = cands

            md = min_rem_dur[mask]
            if md > rem_time:
                continue

            max_kept_s = pareto[-1][1]
            if max_kept_s + rem_val_sum[mask] <= best_score:
                continue
            if max_kept_s + upper_bound(mask, rem_time) <= best_score:
                continue

            for i in range(n):
                bit = 1 << i
                if not (mask & bit):
                    d = durations[i]
                    if d <= rem_time:
                        nt = t + d
                        nmask = mask | bit
                        nmask_shift = nmask << 7
                        v = values[i]
                        act_code = (i + 1) << 7
                        dest_bucket = dp[nt].setdefault(nmask, {})
                        dest_parent = parent[nt]
                        for h_val, sc in pareto:
                            nh = trans[h_val][i]
                            if nh != -1:
                                nscore = sc + v
                                if nscore > dest_bucket.get(nh, -1):
                                    dest_bucket[nh] = nscore
                                    dest_parent[nmask_shift | nh] = act_code | h_val

            if 1 + md <= rem_time:
                nt = t + 1
                mask_shift = mask << 7
                dest_bucket = dp[nt].setdefault(mask, {})
                dest_parent = parent[nt]
                for h_val, sc in pareto:
                    if h_val > h_ambient:
                        nh = cool_table[h_val]
                        if sc > dest_bucket.get(nh, -1):
                            dest_bucket[nh] = sc
                            dest_parent[mask_shift | nh] = h_val

        dp[t] = {}

    for mask, h_scores in dp[T].items():
        for h_val, sc in h_scores.items():
            if sc > best_score:
                best_score = sc
                best_t = T
                best_mask = mask
                best_h = h_val
                found_strictly_better = True

    if not found_strictly_better:
        return seed_actions

    reversed_actions: List[Optional[Job]] = []
    ct, cm, ch = best_t, best_mask, best_h
    while ct > 0:
        packed = parent[ct][(cm << 7) | ch]
        act_code = packed >> 7
        ph = packed & 127
        if act_code == 0:
            reversed_actions.append(None)
            ct -= 1
        else:
            job_idx = act_code - 1
            reversed_actions.append(jobs[job_idx])
            ct -= durations[job_idx]
            cm ^= 1 << job_idx
        ch = ph

    reversed_actions.reverse()
    return reversed_actions


def _solve_beam_search(
    jobs: List[Job],
    T: int,
    alpha: float,
    h_init: int,
    h_ambient: int,
    h_max: int,
    beam_width: int = BEAM_WIDTH,
) -> List[Optional[Job]]:
    """Beam search fallback (B = 200) ranked by score and thermal headroom at each t."""
    n = len(jobs)
    if n == 0:
        return []

    durations = [j.duration for j in jobs]
    values = [j.value for j in jobs]
    deltas = [j.delta_h for j in jobs]
    bits = [1 << i for i in range(n)]
    order = sorted(range(n), key=lambda i: (-(values[i] / durations[i]), -values[i], deltas[i]))
    expand_cap = 24 if n > 32 else n

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]
    cool_table: List[int] = [h_ambient] * (h_max + 1)
    for h in range(h_ambient, h_max + 1):
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)
        for i in range(n):
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)
            if nh <= h_max:
                trans[h][i] = nh

    # Linked-list backpointers avoid copying path tuples at every transition
    node_parent: List[int] = [-1]
    node_act: List[int] = [-2]

    # buckets[t]: dict[(used_mask, h), (score, node_id)]
    buckets: List[Dict[Tuple[int, int], Tuple[int, int]]] = [dict() for _ in range(T + 1)]
    buckets[0][(0, h_init)] = (0, 0)

    best_score = 0
    best_node = 0

    for t in range(T):
        bucket = buckets[t]
        if not bucket:
            continue

        if len(bucket) > beam_width:
            ranked = heapq.nlargest(
                beam_width,
                bucket.items(),
                key=lambda kv: (kv[1][0], -kv[0][1]),
            )
        else:
            ranked = list(bucket.items())

        rem_time = T - t
        for (used_mask, h), (score, node_id) in ranked:
            if score > best_score:
                best_score = score
                best_node = node_id

            t_row = trans[h]
            expanded = 0
            for i in order:
                bit = bits[i]
                if not (used_mask & bit):
                    d = durations[i]
                    if d <= rem_time:
                        nh = t_row[i]
                        if nh != -1:
                            nt = t + d
                            nkey = (used_mask | bit, nh)
                            nscore = score + values[i]
                            dest = buckets[nt]
                            existing = dest.get(nkey)
                            if existing is None or nscore > existing[0]:
                                new_nid = len(node_parent)
                                node_parent.append(node_id)
                                node_act.append(i)
                                dest[nkey] = (nscore, new_nid)
                            expanded += 1
                            if expanded >= expand_cap:
                                break

            if h > h_ambient:
                nt = t + 1
                nkey = (used_mask, cool_table[h])
                dest = buckets[nt]
                existing = dest.get(nkey)
                if existing is None or score > existing[0]:
                    new_nid = len(node_parent)
                    node_parent.append(node_id)
                    node_act.append(-1)
                    dest[nkey] = (score, new_nid)

        buckets[t] = {}

    for (_used_mask, _h), (score, node_id) in buckets[T].items():
        if score > best_score:
            best_score = score
            best_node = node_id

    rev: List[Optional[Job]] = []
    cur = best_node
    while cur > 0:
        act = node_act[cur]
        rev.append(None if act == -1 else jobs[act])
        cur = node_parent[cur]
    rev.reverse()
    return rev


def solve_bitmask_dp(
    jobs: List[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> SolveResponse:
    """Solve via exact Bitmask DP for N <= 16, or Beam Search (B=200) for N > 16."""
    is_exact = len(jobs) <= EXACT_BITMASK_LIMIT
    algo_name = "Bitmask_DP" if is_exact else "Bitmask_DP_Beam"
    return profile_and_build(
        algorithm_name=algo_name,
        solve_fn=lambda: (
            _solve_exact_bitmask(jobs, T, alpha, h_init, h_ambient, h_max)
            if is_exact
            else _solve_beam_search(
                jobs, T, alpha, h_init, h_ambient, h_max, beam_width=BEAM_WIDTH
            )
        ),
        T=T,
        alpha=alpha,
        h_init=h_init,
        h_ambient=h_ambient,
        h_max=h_max,
    )
