"""Pure Divide & Conquer solver without Dynamic Programming (N <= 16)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from models import Job, SolveResponse
from physics import (
    DEFAULT_ALPHA,
    H_AMBIENT,
    H_INIT,
    H_MAX,
    SolverConstraintError,
    next_temp,
)
from solvers._profile import profile_and_build

MAX_PURE_DC_N = 16


def _partition_balanced_pools(jobs: List[Job]) -> Tuple[List[Job], List[Job]]:
    """Split jobs into two thermally balanced halves without DP."""
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (j.delta_h, -j.value, j.duration, j.id),
    )
    return sorted_jobs[0::2], sorted_jobs[1::2]


def _pure_dc_actions(
    jobs: List[Job],
    T: int,
    alpha: float,
    h_init: int,
    h_ambient: int,
    h_max: int,
) -> List[Optional[Job]]:
    """Solve via pure job-pool Divide & Conquer + recursive backtracking (no DP table)."""
    n = len(jobs)
    if n == 0:
        return []

    left_pool, right_pool = _partition_balanced_pools(jobs)

    def build_tables(pool: List[Job]):
        m = len(pool)
        durs = [j.duration for j in pool]
        vals = [j.value for j in pool]
        dens = [j.value / j.duration for j in pool]
        order = sorted(range(m), key=lambda i: (-dens[i], -vals[i], durs[i], pool[i].id))
        ordered_pool = [pool[i] for i in order]
        o_durs = [j.duration for j in ordered_pool]
        o_vals = [j.value for j in ordered_pool]
        o_dens = [j.value / j.duration for j in ordered_pool]
        trans: List[List[int]] = [[-1] * m for _ in range(h_max + 1)]
        cool = [h_ambient] * (h_max + 1)
        for h in range(h_ambient, h_max + 1):
            cool[h] = next_temp(h, 0, alpha=alpha, h_ambient=h_ambient)
            for i, job in enumerate(ordered_pool):
                nh = next_temp(h, job.delta_h, alpha=alpha, h_ambient=h_ambient)
                if nh <= h_max:
                    trans[h][i] = nh
        return ordered_pool, o_durs, o_vals, o_dens, trans, cool

    l_pool, l_durs, l_vals, l_dens, l_trans, l_cool = build_tables(left_pool)
    r_pool, r_durs, r_vals, r_dens, r_trans, r_cool = build_tables(right_pool)
    nl = len(l_pool)
    nr = len(r_pool)

    # Combined density-sorted list for tight fractional upper-bound pruning
    joint_items: List[Tuple[int, int, int, int, float]] = []
    for i in range(nl):
        joint_items.append((0, i, l_durs[i], l_vals[i], l_dens[i]))
    for i in range(nr):
        joint_items.append((1, i, r_durs[i], r_vals[i], r_dens[i]))
    joint_items.sort(key=lambda x: (-x[4], -x[3]))

    def joint_ub(left_mask: int, rem: int) -> int:
        if rem <= 0:
            return 0
        cap = rem
        bound = 0
        for pflag, idx, d, v, dens in joint_items:
            if pflag == 0 and (left_mask & (1 << idx)):
                continue
            if d <= cap:
                cap -= d
                bound += v
                if cap == 0:
                    return bound
            else:
                return bound + int(cap * dens) + 1
        return bound

    # Pure D&C quick first-path lower bound: execute density-ordered left then right
    def quick_pool_pass(pool, durs, vals, trans, cool, start_t, start_h):
        t_cur = start_t
        h_cur = start_h
        used = 0
        sc = 0
        acts: List[Optional[int]] = []
        while t_cur < T:
            picked = -1
            rem = T - t_cur
            for i in range(len(pool)):
                if not (used & (1 << i)) and durs[i] <= rem and trans[h_cur][i] != -1:
                    picked = i
                    break
            if picked != -1:
                used |= 1 << picked
                acts.append(picked)
                sc += vals[picked]
                h_cur = trans[h_cur][picked]
                t_cur += durs[picked]
            elif h_cur > h_ambient:
                acts.append(None)
                h_cur = cool[h_cur]
                t_cur += 1
            else:
                break
        return sc, t_cur, h_cur, acts

    q_sc_l, q_t, q_h, q_act_l = quick_pool_pass(l_pool, l_durs, l_vals, l_trans, l_cool, 0, h_init)
    q_sc_r, _, _, q_act_r = quick_pool_pass(r_pool, r_durs, r_vals, r_trans, r_cool, q_t, q_h)
    best_total = q_sc_l + q_sc_r
    win_left_idx: List[Optional[int]] = q_act_l
    win_right_idx: List[Optional[int]] = q_act_r

    # Phase 1: Pure recursive exploration of left pool (no DP table)
    best_left: Dict[Tuple[int, int], Tuple[int, List[Optional[int]]]] = {(0, h_init): (0, [])}
    l_path: List[Optional[int]] = []

    def dfs_left(t: int, h: int, mask: int, score: int) -> None:
        prev = best_left.get((t, h))
        if prev is None or score > prev[0]:
            best_left[(t, h)] = (score, list(l_path))

        rem = T - t
        if rem <= 0:
            return

        if score + joint_ub(mask, rem) <= best_total:
            return

        min_d = rem + 1
        for i in range(nl):
            if not (mask & (1 << i)) and l_durs[i] < min_d:
                min_d = l_durs[i]
        if min_d > rem:
            return

        t_row = l_trans[h]
        for i in range(nl):
            if not (mask & (1 << i)):
                d = l_durs[i]
                if d <= rem:
                    nh = t_row[i]
                    if nh != -1:
                        l_path.append(i)
                        dfs_left(t + d, nh, mask | (1 << i), score + l_vals[i])
                        l_path.pop()

        if h > h_ambient and (1 + min_d) <= rem:
            l_path.append(None)
            dfs_left(t + 1, l_cool[h], mask, score)
            l_path.pop()

    dfs_left(0, h_init, 0, 0)

    # Keep only non-dominated (t_mid, h_mid) handoff states
    dom_by_h: Dict[int, int] = {}
    pruned_left: List[Tuple[int, int, int, List[Optional[int]]]] = []
    for (t_mid, h_mid), (sc_l, act_l) in sorted(best_left.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        dominated = False
        for ph, psc in dom_by_h.items():
            if ph <= h_mid and psc >= sc_l:
                dominated = True
                break
        if dominated:
            continue
        dom_by_h[h_mid] = sc_l
        pruned_left.append((t_mid, h_mid, sc_l, act_l))

    def right_ub(mask: int, rem: int) -> int:
        if rem <= 0:
            return 0
        cap = rem
        bound = 0
        for i in range(nr):
            if not (mask & (1 << i)):
                d = r_durs[i]
                if d <= cap:
                    cap -= d
                    bound += r_vals[i]
                    if cap == 0:
                        return bound
                else:
                    return bound + int(cap * r_dens[i]) + 1
        return bound

    right_ub_by_rem = [right_ub(0, r) for r in range(T + 1)]
    by_h: Dict[int, List[Tuple[int, int, List[Optional[int]]]]] = {}
    for t_mid, h_mid, sc_l, act_l in pruned_left:
        by_h.setdefault(h_mid, []).append((t_mid, sc_l, act_l))

    ordered_hs = sorted(
        by_h.keys(),
        key=lambda hm: -max(sc_l + right_ub_by_rem[T - t_mid] for t_mid, sc_l, _ in by_h[hm]),
    )

    # Phase 2: Pure recursive exploration of right pool from each viable handoff
    for h_mid in ordered_hs:
        viable = [
            (t_mid, sc_l, act_l)
            for (t_mid, sc_l, act_l) in by_h[h_mid]
            if sc_l + right_ub_by_rem[T - t_mid] > best_total
        ]
        if not viable:
            continue

        max_rem = max(T - t_mid for t_mid, _, _ in viable)
        min_rem_for_all = min(T - t_mid for t_mid, _, _ in viable)
        max_sc_l = max(sc_l for _, sc_l, _ in viable)
        best_r_at_dt: List[Tuple[int, List[Optional[int]]]] = [(0, []) for _ in range(max_rem + 1)]
        best_r_overall = max(0, best_total - max_sc_l)
        r_path: List[Optional[int]] = []

        def dfs_right(dt: int, h: int, mask: int, score: int) -> None:
            nonlocal best_r_overall
            if score > best_r_at_dt[dt][0]:
                best_r_at_dt[dt] = (score, list(r_path))
            if dt <= min_rem_for_all and score > best_r_overall:
                best_r_overall = score

            rem = max_rem - dt
            if rem <= 0:
                return

            min_d = rem + 1
            for i in range(nr):
                if not (mask & (1 << i)) and r_durs[i] < min_d:
                    min_d = r_durs[i]
            if min_d > rem:
                return

            if score + right_ub(mask, rem) <= best_r_overall:
                return

            t_row = r_trans[h]
            for i in range(nr):
                if not (mask & (1 << i)):
                    d = r_durs[i]
                    if d <= rem:
                        nh = t_row[i]
                        if nh != -1:
                            r_path.append(i)
                            dfs_right(dt + d, nh, mask | (1 << i), score + r_vals[i])
                            r_path.pop()

            if h > h_ambient and (1 + min_d) <= rem:
                r_path.append(None)
                dfs_right(dt + 1, r_cool[h], mask, score)
                r_path.pop()

        dfs_right(0, h_mid, 0, 0)

        pref_r: List[Tuple[int, List[Optional[int]]]] = [(0, []) for _ in range(max_rem + 1)]
        cur = best_r_at_dt[0]
        pref_r[0] = cur
        for dt in range(1, max_rem + 1):
            if best_r_at_dt[dt][0] > cur[0]:
                cur = best_r_at_dt[dt]
            pref_r[dt] = cur

        for t_mid, sc_l, act_l in viable:
            sc_r, act_r = pref_r[T - t_mid]
            if sc_l + sc_r > best_total:
                best_total = sc_l + sc_r
                win_left_idx = act_l
                win_right_idx = act_r

    left_actions: List[Optional[Job]] = [None if idx is None else l_pool[idx] for idx in win_left_idx]
    right_actions: List[Optional[Job]] = [None if idx is None else r_pool[idx] for idx in win_right_idx]
    return left_actions + right_actions


def solve_pure_dc(
    jobs: List[Job],
    T: int,
    alpha: float = DEFAULT_ALPHA,
    h_init: int = H_INIT,
    h_ambient: int = H_AMBIENT,
    h_max: int = H_MAX,
) -> SolveResponse:
    """Solve via pure Divide & Conquer without Dynamic Programming (N <= 16)."""
    n = len(jobs)
    if n > MAX_PURE_DC_N:
        raise SolverConstraintError(
            f"Pure_DC solver supports at most N={MAX_PURE_DC_N} jobs (received N={n})."
        )

    return profile_and_build(
        algorithm_name="Pure_DC",
        solve_fn=lambda: _pure_dc_actions(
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
