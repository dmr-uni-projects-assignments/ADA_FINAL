"""Hybrid Job-Pool Divide & Conquer + DP Merge solver (N <= 32) with Beam fallback (B = 200)."""

from __future__ import annotations

from dataclasses import dataclass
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
from solvers.bitmask_dp import _merge_pareto_frontier, _solve_beam_search
from solvers.greedy import greedy_actions

EXACT_DC_LIMIT = 32
BEAM_WIDTH = 200


@dataclass
class _PoolMeta:
    """Precomputed transition tables and mask bounds shared across DP calls on one pool."""

    pool: List[Job]
    n: int
    durations: List[int]
    values: List[int]
    trans: List[List[int]]
    cool_table: List[int]
    min_rem_dur: List[int]
    rem_val_sum: List[int]
    density_order: List[int]
    densities: List[float]


def _build_pool_meta(
    pool: List[Job],
    alpha: float,
    h_ambient: int,
    h_max: int,
    compute_masks: bool,
) -> _PoolMeta:
    n = len(pool)
    durations = [j.duration for j in pool]
    values = [j.value for j in pool]
    deltas = [j.delta_h for j in pool]

    trans: List[List[int]] = [[-1] * n for _ in range(h_max + 1)]
    cool_table: List[int] = [h_ambient] * (h_max + 1)
    for h in range(h_ambient, h_max + 1):
        cool_table[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)
        for i in range(n):
            nh = next_temp(h, deltas[i], alpha=alpha, h_ambient=h_ambient)
            if nh <= h_max:
                trans[h][i] = nh

    min_rem_dur: List[int] = []
    rem_val_sum: List[int] = []
    if compute_masks:
        num_masks = 1 << n
        min_rem_dur = [10**6] * num_masks
        rem_val_sum = [0] * num_masks
        for mask in range(num_masks - 1):
            md = 10**6
            vs = 0
            for i in range(n):
                if not (mask & (1 << i)):
                    if durations[i] < md:
                        md = durations[i]
                    vs += values[i]
            min_rem_dur[mask] = md
            rem_val_sum[mask] = vs

    density_order = sorted(range(n), key=lambda idx: (-(values[idx] / durations[idx]), -values[idx]))
    densities = [values[i] / durations[i] for i in range(n)]

    return _PoolMeta(
        pool=pool,
        n=n,
        durations=durations,
        values=values,
        trans=trans,
        cool_table=cool_table,
        min_rem_dur=min_rem_dur,
        rem_val_sum=rem_val_sum,
        density_order=density_order,
        densities=densities,
    )


def _pool_ub(meta: _PoolMeta, mask: int, rem_time: int) -> int:
    if rem_time <= 0:
        return 0
    cap = rem_time
    bound = 0
    for i in meta.density_order:
        if not (mask & (1 << i)):
            d = meta.durations[i]
            if d <= cap:
                cap -= d
                bound += meta.values[i]
                if cap == 0:
                    return bound
            else:
                return bound + int(cap * meta.densities[i]) + 1
    return bound


def _build_joint_sorted(
    left_meta: _PoolMeta,
    right_meta: _PoolMeta,
) -> List[Tuple[int, int, int, int, float]]:
    """Combine left (flag=0) and right (flag=1) items sorted by value/duration descending."""
    combined: List[Tuple[int, int, int, int, float]] = []
    for i in left_meta.density_order:
        combined.append((0, i, left_meta.durations[i], left_meta.values[i], left_meta.densities[i]))
    for i in right_meta.density_order:
        combined.append((1, i, right_meta.durations[i], right_meta.values[i], right_meta.densities[i]))
    combined.sort(key=lambda item: (-item[4], -item[3]))
    return combined


def _joint_ub(
    joint_sorted: List[Tuple[int, int, int, int, float]],
    left_mask: int,
    rem_time: int,
) -> int:
    """Single fractional knapsack UB over remaining left jobs + all right jobs in `rem_time`."""
    if rem_time <= 0:
        return 0
    cap = rem_time
    bound = 0
    for pool_flag, idx, d, v, dens in joint_sorted:
        if pool_flag == 0 and (left_mask & (1 << idx)):
            continue
        if d <= cap:
            cap -= d
            bound += v
            if cap == 0:
                return bound
        else:
            return bound + int(cap * dens) + 1
    return bound


def _partition_balanced_pools(jobs: List[Job]) -> Tuple[List[Job], List[Job]]:
    """Sort jobs by thermal delta and interleave evens/odds for balanced thermal profiles."""
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (j.delta_h, -j.value, j.duration, j.id),
    )
    return sorted_jobs[0::2], sorted_jobs[1::2]


def _reconstruct_dp_actions(
    pool: List[Job],
    durations: List[int],
    parent: List[Dict[int, int]],
    t_end: int,
    mask_end: int,
    h_end: int,
) -> List[Optional[Job]]:
    rev: List[Optional[Job]] = []
    ct, cm, ch = t_end, mask_end, h_end
    while ct > 0:
        packed = parent[ct][(cm << 7) | ch]
        act_code = packed >> 7
        ph = packed & 127
        if act_code == 0:
            rev.append(None)
            ct -= 1
        else:
            job_idx = act_code - 1
            rev.append(pool[job_idx])
            ct -= durations[job_idx]
            cm ^= 1 << job_idx
        ch = ph
    rev.reverse()
    return rev


def _dp_pool_states(
    meta: _PoolMeta,
    max_time: int,
    start_h: int,
    h_ambient: int,
    collect_all_th: bool,
    min_target_score: int = 0,
    joint_sorted: Optional[List[Tuple[int, int, int, int, float]]] = None,
    min_rem_for_all: Optional[int] = None,
):
    """Run Pareto-pruned forward Bitmask DP without eagerly building path lists.

    When `collect_all_th` is True (left pool), returns
    `(best_state_at_th, parent)` where `best_state_at_th[(t, h)] = (score, mask)`.
    When False (right pool), returns `(best_at_dt, parent)` where
    `best_at_dt[dt] = (score, dt, mask, h_end)`.
    """
    n = meta.n
    if max_time <= 0 or n == 0:
        if collect_all_th:
            return {(0, start_h): (0, 0)}, [dict()]
        return [(0, 0, 0, start_h)], [dict()]

    durations = meta.durations
    values = meta.values
    trans = meta.trans
    cool_table = meta.cool_table
    min_rem_dur = meta.min_rem_dur
    rem_val_sum = meta.rem_val_sum

    dp: List[Dict[int, Dict[int, int]]] = [dict() for _ in range(max_time + 1)]
    parent: List[Dict[int, int]] = [dict() for _ in range(max_time + 1)]
    dom_frontier: Dict[int, List[Tuple[int, int]]] = {}

    dp[0][0] = {start_h: 0}
    best_state_at_th: Dict[Tuple[int, int], Tuple[int, int]] = {(0, start_h): (0, 0)}
    best_at_dt: List[Tuple[int, int, int, int]] = [(0, 0, 0, start_h) for _ in range(max_time + 1)]
    best_overall = min_target_score

    for t in range(max_time):
        layer = dp[t]
        if not layer:
            continue
        rem_time = max_time - t

        for mask, h_scores in layer.items():
            cands: List[Tuple[int, int]] = []
            max_s = -1
            for h_val in sorted(h_scores.keys()):
                sc = h_scores[h_val]
                if collect_all_th:
                    prev_best = best_state_at_th.get((t, h_val))
                    if prev_best is None or sc > prev_best[0]:
                        best_state_at_th[(t, h_val)] = (sc, mask)
                else:
                    if sc > best_at_dt[t][0]:
                        best_at_dt[t] = (sc, t, mask, h_val)
                    if (min_rem_for_all is None or t <= min_rem_for_all) and sc > best_overall:
                        best_overall = sc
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

            if best_overall > 0:
                max_kept_s = pareto[-1][1]
                if collect_all_th and joint_sorted is not None:
                    if max_kept_s + _joint_ub(joint_sorted, mask, rem_time) <= best_overall:
                        continue
                elif not collect_all_th:
                    if max_kept_s + rem_val_sum[mask] <= best_overall:
                        continue
                    if max_kept_s + _pool_ub(meta, mask, rem_time) <= best_overall:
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

    for mask, h_scores in dp[max_time].items():
        for h_val, sc in h_scores.items():
            if collect_all_th:
                prev_best = best_state_at_th.get((max_time, h_val))
                if prev_best is None or sc > prev_best[0]:
                    best_state_at_th[(max_time, h_val)] = (sc, mask)
            else:
                if sc > best_at_dt[max_time][0]:
                    best_at_dt[max_time] = (sc, max_time, mask, h_val)

    if collect_all_th:
        return best_state_at_th, parent

    # Prefix max across dt in [0..max_time]
    cur = best_at_dt[0]
    for dt in range(1, max_time + 1):
        if best_at_dt[dt][0] > cur[0]:
            cur = best_at_dt[dt]
        best_at_dt[dt] = cur
    return best_at_dt, parent


def _reconstruct_linked_nodes(
    pool: List[Job],
    node_parent: List[int],
    node_act: List[int],
    end_nid: int,
) -> List[Optional[Job]]:
    rev: List[Optional[Job]] = []
    cur = end_nid
    while cur > 0:
        act = node_act[cur]
        rev.append(None if act == -1 else pool[act])
        cur = node_parent[cur]
    rev.reverse()
    return rev


def _beam_pool_reachability(
    meta: _PoolMeta,
    max_time: int,
    start_h: int,
    h_ambient: int,
    beam_width: int = BEAM_WIDTH,
    collect_all_th: bool = True,
):
    """Beam Search (B = 200) using linked parent nodes without eager tuple copying."""
    n = meta.n
    if max_time <= 0 or n == 0:
        if collect_all_th:
            return {(0, start_h): (0, 0)}, [-1], [-2]
        return [(0, 0)], [-1], [-2]

    durations = meta.durations
    values = meta.values
    trans = meta.trans
    cool_table = meta.cool_table
    bits = [1 << i for i in range(n)]
    order = meta.density_order
    expand_cap = 20 if n > 24 else n

    node_parent: List[int] = [-1]
    node_act: List[int] = [-2]

    buckets: List[Dict[Tuple[int, int], Tuple[int, int]]] = [dict() for _ in range(max_time + 1)]
    buckets[0][(0, start_h)] = (0, 0)
    best_th: Dict[Tuple[int, int], Tuple[int, int]] = {(0, start_h): (0, 0)}
    best_at_dt: List[Tuple[int, int]] = [(0, 0) for _ in range(max_time + 1)]

    for t in range(max_time):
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

        rem_time = max_time - t
        for (used_mask, h), (score, node_id) in ranked:
            if collect_all_th:
                prev = best_th.get((t, h))
                if prev is None or score > prev[0]:
                    best_th[(t, h)] = (score, node_id)
            else:
                if score > best_at_dt[t][0]:
                    best_at_dt[t] = (score, node_id)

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

    for (_used_mask, h), (score, node_id) in buckets[max_time].items():
        if collect_all_th:
            prev = best_th.get((max_time, h))
            if prev is None or score > prev[0]:
                best_th[(max_time, h)] = (score, node_id)
        else:
            if score > best_at_dt[max_time][0]:
                best_at_dt[max_time] = (score, node_id)

    if collect_all_th:
        return best_th, node_parent, node_act

    cur = best_at_dt[0]
    for dt in range(1, max_time + 1):
        if best_at_dt[dt][0] > cur[0]:
            cur = best_at_dt[dt]
        best_at_dt[dt] = cur
    return best_at_dt, node_parent, node_act


def _merge_exact_pools(
    left_meta: _PoolMeta,
    right_meta: _PoolMeta,
    left_states: Dict[Tuple[int, int], Tuple[int, int]],
    left_parent: List[Dict[int, int]],
    T: int,
    h_ambient: int,
    seed_actions: List[Optional[Job]],
) -> List[Optional[Job]]:
    """Prune left handoffs globally across (t, h) and evaluate right pool lazily."""
    best_total = sum(a.value for a in seed_actions if a is not None)

    # Sort (t_mid, h_mid) ascending; keep only strictly non-dominated handoffs
    sorted_items = sorted(left_states.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    dom_by_h: Dict[int, int] = {}
    pruned_left: List[Tuple[int, int, int, int]] = []  # (t_mid, h_mid, score_l, mask_l)

    for (t_mid, h_mid), (sc_l, mask_l) in sorted_items:
        # Check if any h' <= h_mid at t' <= t_mid already has score >= sc_l
        dominated = False
        for prev_h, prev_sc in dom_by_h.items():
            if prev_h <= h_mid and prev_sc >= sc_l:
                dominated = True
                break
        if dominated:
            continue
        dom_by_h[h_mid] = sc_l
        pruned_left.append((t_mid, h_mid, sc_l, mask_l))

    by_h: Dict[int, List[Tuple[int, int, int]]] = {}
    min_t_by_h: Dict[int, int] = {}
    max_sc_by_h: Dict[int, int] = {}
    for t_mid, h_mid, sc_l, mask_l in pruned_left:
        by_h.setdefault(h_mid, []).append((t_mid, sc_l, mask_l))
        if h_mid not in min_t_by_h or t_mid < min_t_by_h[h_mid]:
            min_t_by_h[h_mid] = t_mid
        if h_mid not in max_sc_by_h or sc_l > max_sc_by_h[h_mid]:
            max_sc_by_h[h_mid] = sc_l

    right_ub_by_rem = [_pool_ub(right_meta, 0, rem) for rem in range(T + 1)]

    # Compute exact per-h_mid optimistic max total across actual (t_mid, sc_l) pairs
    best_opt_by_h: Dict[int, int] = {}
    for h_mid, entries_h in by_h.items():
        best_opt_by_h[h_mid] = max(sc_l + right_ub_by_rem[T - t_mid] for t_mid, sc_l, _ in entries_h)

    ordered_hs = sorted(
        by_h.keys(),
        key=lambda hm: (-best_opt_by_h[hm], min_t_by_h[hm], hm),
    )

    win_left: Optional[Tuple[int, int, int]] = None
    win_right_parent: Optional[List[Dict[int, int]]] = None
    win_right_end: Optional[Tuple[int, int, int]] = None

    for h_mid in ordered_hs:
        viable_entries = [
            (t_mid, sc_l, mask_l)
            for (t_mid, sc_l, mask_l) in by_h[h_mid]
            if sc_l + right_ub_by_rem[T - t_mid] > best_total
        ]
        if not viable_entries:
            continue

        max_rem = max(T - t_mid for t_mid, _, _ in viable_entries)
        min_rem_for_all = min(T - t_mid for t_mid, _, _ in viable_entries)
        max_viable_sc = max(sc_l for _, sc_l, _ in viable_entries)
        min_needed_r = max(0, best_total - max_viable_sc)

        r_pref, r_parent = _dp_pool_states(
            right_meta,
            max_rem,
            h_mid,
            h_ambient,
            collect_all_th=False,
            min_target_score=min_needed_r,
            min_rem_for_all=min_rem_for_all,
        )

        for t_mid, score_l, mask_l in viable_entries:
            rem_t = T - t_mid
            sc_r, dt_r, mask_r, h_r = r_pref[rem_t]
            total = score_l + sc_r
            if total > best_total:
                best_total = total
                win_left = (t_mid, mask_l, h_mid)
                win_right_parent = r_parent
                win_right_end = (dt_r, mask_r, h_r)

    if win_left is None or win_right_parent is None or win_right_end is None:
        return seed_actions

    actions_l = _reconstruct_dp_actions(
        left_meta.pool,
        left_meta.durations,
        left_parent,
        win_left[0],
        win_left[1],
        win_left[2],
    )
    actions_r = _reconstruct_dp_actions(
        right_meta.pool,
        right_meta.durations,
        win_right_parent,
        win_right_end[0],
        win_right_end[1],
        win_right_end[2],
    )
    return actions_l + actions_r


def _merge_beam_pools(
    left_meta: _PoolMeta,
    right_meta: _PoolMeta,
    left_states: Dict[Tuple[int, int], Tuple[int, int]],
    l_parent: List[int],
    l_act: List[int],
    T: int,
    h_ambient: int,
    seed_actions: List[Optional[Job]],
) -> List[Optional[Job]]:
    """Merge beam-search pool reachability tables lazily over top viable handoffs."""
    best_total = sum(a.value for a in seed_actions if a is not None)

    sorted_items = sorted(left_states.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    dom_by_h: Dict[int, int] = {}
    pruned_left: List[Tuple[int, int, int, int]] = []
    for (t_mid, h_mid), (sc_l, nid_l) in sorted_items:
        dominated = False
        for prev_h, prev_sc in dom_by_h.items():
            if prev_h <= h_mid and prev_sc >= sc_l:
                dominated = True
                break
        if dominated:
            continue
        dom_by_h[h_mid] = sc_l
        pruned_left.append((t_mid, h_mid, sc_l, nid_l))

    right_ub_by_rem = [_pool_ub(right_meta, 0, rem) for rem in range(T + 1)]
    by_h: Dict[int, List[Tuple[int, int, int]]] = {}
    for t_mid, h_mid, sc_l, nid_l in pruned_left:
        by_h.setdefault(h_mid, []).append((t_mid, sc_l, nid_l))

    best_opt_by_h: Dict[int, int] = {
        h_mid: max(sc_l + right_ub_by_rem[T - t_mid] for t_mid, sc_l, _ in entries_h)
        for h_mid, entries_h in by_h.items()
    }
    ordered_hs = sorted(by_h.keys(), key=lambda hm: -best_opt_by_h[hm])[:3]

    win_left_nid: Optional[int] = None
    win_r_parent: Optional[List[int]] = None
    win_r_act: Optional[List[int]] = None
    win_right_nid: Optional[int] = None

    for h_mid in ordered_hs:
        viable_entries = [
            (t_mid, sc_l, nid_l)
            for (t_mid, sc_l, nid_l) in by_h[h_mid]
            if sc_l + right_ub_by_rem[T - t_mid] > best_total
        ]
        if not viable_entries:
            continue
        max_rem = max(T - t_mid for t_mid, _, _ in viable_entries)
        r_pref, r_parent, r_act = _beam_pool_reachability(
            right_meta, max_rem, h_mid, h_ambient, beam_width=100, collect_all_th=False
        )
        for t_mid, score_l, nid_l in viable_entries:
            rem_t = T - t_mid
            sc_r, nid_r = r_pref[rem_t]
            total = score_l + sc_r
            if total > best_total:
                best_total = total
                win_left_nid = nid_l
                win_r_parent = r_parent
                win_r_act = r_act
                win_right_nid = nid_r

    if win_left_nid is None or win_r_parent is None or win_r_act is None or win_right_nid is None:
        return seed_actions

    actions_l = _reconstruct_linked_nodes(left_meta.pool, l_parent, l_act, win_left_nid)
    actions_r = _reconstruct_linked_nodes(right_meta.pool, win_r_parent, win_r_act, win_right_nid)
    return actions_l + actions_r


def _divide_conquer_actions(
    jobs: List[Job],
    T: int,
    alpha: float,
    h_init: int,
    h_ambient: int,
    h_max: int,
) -> List[Optional[Job]]:
    n = len(jobs)
    if n == 0:
        return []

    j_left, j_right = _partition_balanced_pools(jobs)
    if n <= EXACT_DC_LIMIT:
        left_meta = _build_pool_meta(j_left, alpha, h_ambient, h_max, compute_masks=True)
        right_meta = _build_pool_meta(j_right, alpha, h_ambient, h_max, compute_masks=True)
        if n > 16:
            seed_actions = _solve_beam_search(
                jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max, beam_width=100
            )
        else:
            seed_actions = greedy_actions(
                jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max
            )
        seed_score = sum(a.value for a in seed_actions if a is not None)
        joint_sorted = _build_joint_sorted(left_meta, right_meta)
        left_states, left_parent = _dp_pool_states(
            left_meta,
            T,
            h_init,
            h_ambient,
            collect_all_th=True,
            min_target_score=seed_score,
            joint_sorted=joint_sorted,
        )
        return _merge_exact_pools(
            left_meta, right_meta, left_states, left_parent, T, h_ambient, seed_actions
        )

    left_meta = _build_pool_meta(j_left, alpha, h_ambient, h_max, compute_masks=False)
    right_meta = _build_pool_meta(j_right, alpha, h_ambient, h_max, compute_masks=False)
    seed_actions = greedy_actions(
        jobs, T=T, alpha=alpha, h_init=h_init, h_ambient=h_ambient, h_max=h_max
    )
    left_states, l_parent, l_act = _beam_pool_reachability(
        left_meta, T, h_init, h_ambient, beam_width=BEAM_WIDTH, collect_all_th=True
    )
    return _merge_beam_pools(
        left_meta, right_meta, left_states, l_parent, l_act, T, h_ambient, seed_actions
    )


def solve_divide_conquer(
    jobs: List[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> SolveResponse:
    """Solve via Hybrid Divide & Conquer + DP Merge (N <= 32) or Beam fallback."""
    algo_name = "Hybrid_DC_DP" if len(jobs) <= EXACT_DC_LIMIT else "Hybrid_DC_Beam"
    return profile_and_build(
        algorithm_name=algo_name,
        solve_fn=lambda: _divide_conquer_actions(
            jobs=jobs,
            T=T,
            alpha=alpha,
            h_init=h_init,
            h_ambient=h_ambient,
            h_max=h_max,
        ),
        T=T,
        alpha=alpha,
        h_init=h_init,
        h_ambient=h_ambient,
        h_max=h_max,
    )
