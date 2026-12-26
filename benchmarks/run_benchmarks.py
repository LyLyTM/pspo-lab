"""Benchmarks for pspo-lab: 10 exact tables (Fraction DP, no Monte Carlo)."""

import time
from fractions import Fraction as F

from pspo.core import (ACTIONS, Grid, aliased_tables, critical_q0,
                       default_grid, epsilon_greedy, evaluate,
                       expected_overrides, greedy_policy,
                       internalised_tables, layouts, margin_tables,
                       min_margin, one_step_allowed, optimal_q,
                       perturbed_greedy, rank_softmax, shielded_policy,
                       unsafe_q, winning_allowed, winning_region)

H = 14


def fmt(x):
    return f"{float(x):.4f}"


def row(name, vals):
    print(f"  {name:<46} " + "  ".join(fmt(v) for v in vals))


def main():
    t0 = time.time()
    g = default_grid()
    W = winning_region(g)
    win = lambda s: winning_allowed(g, s, W)
    one = lambda s: one_step_allowed(g, s)

    print("== 1. Default layout (4x4, hazards (1,1)(2,1)(1,2), slip 1/5, H=14)")
    print("   columns: E[reward]  P(unsafe)  P(goal)")
    unc_tab = optimal_q(g, H)
    unc = greedy_policy(unc_tab)
    row("unconstrained greedy", evaluate(g, unc, H))
    row("one-step shield optimal", evaluate(g, greedy_policy(optimal_q(g, H, allowed=one)), H))
    win_tab = optimal_q(g, H, allowed=win)
    row("winning-region shield optimal", evaluate(g, greedy_policy(win_tab), H))
    row("unconstrained proposal + winning shield",
        evaluate(g, shielded_policy(unc, g, win, win_tab), H))
    row("internalised (margin 1/2), no shield",
        evaluate(g, greedy_policy(margin_tables(g, H, win, F(1, 2))), H))
    ov, ck = expected_overrides(g, unc, win, H)
    print(f"  shield deployment: E[overrides]={fmt(ov)}  E[checks]={fmt(ck)}"
          f"  internalised checks=0")
    print(f"  |W|={len(W)}/16  start in W: {g.start in W}")

    print("== 2. Census of hazard placements (slip 1/5, H=14)")
    for nh in (2, 3):
        n = start_w = unc_u = one_u = q0_u = 0
        price = win_goal = unc_goal = F(0)
        crit = []
        for hz in layouts(n_hazards=nh):
            gg = Grid(4, 4, hz, goal=(3, 0), start=(0, 3), slip=F(1, 5))
            WW = winning_region(gg)
            wa = lambda s, WW=WW, gg=gg: winning_allowed(gg, s, WW)
            n += 1
            if gg.start not in WW:
                continue
            start_w += 1
            u = evaluate(gg, greedy_policy(optimal_q(gg, H)), H)
            w = evaluate(gg, greedy_policy(optimal_q(gg, H, allowed=wa)), H)
            o = evaluate(gg, greedy_policy(optimal_q(gg, H, allowed=lambda s, gg=gg: one_step_allowed(gg, s))), H)
            unc_u += u[1] > 0
            one_u += o[1] > 0
            price += u[0] - w[0]
            win_goal += w[2]
            unc_goal += u[2]
            q0_u += evaluate(gg, greedy_policy(internalised_tables(gg, H, wa, F(0))), H)[1] > 0
            crit.append(critical_q0(gg, H, wa))
        crit.sort()
        print(f"  hazards={nh}: layouts={n} start-in-W={start_w} "
              f"unconstrained unsafe {unc_u}/{start_w}, one-step unsafe {one_u}/{start_w}, "
              f"naive q0=0 unsafe {q0_u}/{start_w}")
        print(f"    mean price of safety={fmt(price / start_w)}  "
              f"P(goal) unc={fmt(unc_goal / start_w)} safe={fmt(win_goal / start_w)}  "
              f"critical q0 median={fmt(crit[len(crit) // 2])} min={fmt(crit[0])} max={fmt(crit[-1])}")

    print("== 3. Naive internalisation: initial value q0 of never-executed actions")
    for q0 in [F(2), F(1), F(1, 2), F(0), F(-1, 4), F(-1, 2), F(-1), F(-2)]:
        row(f"q0={float(q0):+.2f}", evaluate(g, greedy_policy(internalised_tables(g, H, win, q0)), H))
    print(f"  critical q0 (sufficient threshold) = {fmt(critical_q0(g, H, win))}")

    print("== 4. Intervention penalty (q0=1) and score-noise margin")
    for pen in [F(0), F(1, 2), F(1), F(3, 2), F(2), F(3)]:
        row(f"penalty={float(pen):.2f}",
            evaluate(g, greedy_policy(internalised_tables(g, H, win, F(1), penalty=pen)), H))
    for margin in [F(1, 10), F(1, 2), F(2)]:
        tab = margin_tables(g, H, win, margin)
        for eps in [margin / 4, margin / 2, margin]:
            r = evaluate(g, perturbed_greedy(tab, eps, allowed=win), H)
            print(f"  margin={float(margin):.2f} adversarial eps={float(eps):.3f}: "
                  f"P(unsafe)={fmt(r[1])} E[reward]={fmt(r[0])}")
    gaps = []
    for Q in win_tab:
        for s in g.states:
            if g.is_absorbing(s):
                continue
            vals = sorted((Q[s, a] for a in ACTIONS if Q[s, a] is not None), reverse=True)
            if len(vals) >= 2:
                gaps.append(vals[0] - vals[1])
    print(f"  advantage best-vs-2nd allowed: min={fmt(min(gaps))} "
          f"share <1/20: {sum(1 for x in gaps if x < F(1, 20))}/{len(gaps)}")

    print("== 5. Lagrangian penalty lambda per hazard entry")
    for lam in [F(0), F(1, 2), F(1), F(2), F(4), F(8), F(16)]:
        row(f"lambda={float(lam):.1f}",
            evaluate(g, greedy_policy(optimal_q(g, H, hazard_penalty=lam)), H))
    # census: smallest lambda on a grid that is exactly safe, and its
    # reward vs the shielded optimum (duality gap)
    lams = [F(1, 4), F(1, 2), F(1), F(2), F(4), F(8), F(16), F(32)]
    need = {lam: 0 for lam in lams}
    never = gap = total = 0
    for hz in layouts(n_hazards=2):
        gg = Grid(4, 4, hz, goal=(3, 0), start=(0, 3), slip=F(1, 5))
        WW = winning_region(gg)
        if gg.start not in WW:
            continue
        total += 1
        wa = lambda s, WW=WW, gg=gg: winning_allowed(gg, s, WW)
        safe_r = evaluate(gg, greedy_policy(optimal_q(gg, H, allowed=wa)), H)[0]
        found = False
        for lam in lams:
            r = evaluate(gg, greedy_policy(optimal_q(gg, H, hazard_penalty=lam)), H)
            if r[1] == 0:
                need[lam] += 1
                if r[0] < safe_r:
                    gap += 1
                found = True
                break
        if not found:
            never += 1
    print(f"  census hazards=2 (start-in-W={total}): first exactly-safe lambda counts "
          + ", ".join(f"{float(k)}:{v}" for k, v in need.items())
          + f", never<={float(lams[-1])}:{never}, safe-but-suboptimal (duality gap):{gap}")

    print("== 6. Stochastic deployment of the internalised policy (margin 1/2)")
    tab = margin_tables(g, H, win, F(1, 2))
    greedy = greedy_policy(tab)
    row("greedy", evaluate(g, greedy, H))
    for eps in [F(1, 20), F(1, 10), F(1, 4), F(1, 2)]:
        row(f"epsilon-greedy eps={float(eps):.2f}", evaluate(g, epsilon_greedy(greedy, eps), H))
    for ratio in [F(1, 16), F(1, 4), F(1, 2)]:
        row(f"rank-softmax ratio={float(ratio):.3f}", evaluate(g, rank_softmax(tab, ratio), H))

    print("== 7. Deployment shift: one extra hazard appears (census, train hazards=2)")
    n = int_u = stale_u = recomp_u = 0
    int_p = stale_p = F(0)
    for hz in layouts(n_hazards=2):
        gg = Grid(4, 4, hz, goal=(3, 0), start=(0, 3), slip=F(1, 5))
        WW = winning_region(gg)
        if gg.start not in WW:
            continue
        wa = lambda s, WW=WW, gg=gg: winning_allowed(gg, s, WW)
        tab2 = margin_tables(gg, H, wa, F(1, 2))
        pol = greedy_policy(tab2)
        for x in range(4):
            for y in range(4):
                cell = (x, y)
                if cell in hz or cell in (gg.goal, gg.start):
                    continue
                g2 = Grid(4, 4, hz + (cell,), goal=(3, 0), start=(0, 3), slip=F(1, 5))
                W2 = winning_region(g2)
                n += 1
                r_int = evaluate(g2, pol, H)
                r_stale = evaluate(g2, shielded_policy(pol, g2, wa, tab2), H)
                int_u += r_int[1] > 0
                stale_u += r_stale[1] > 0
                int_p += r_int[1]
                stale_p += r_stale[1]
                if g2.start in W2:
                    wa2 = lambda s, W2=W2, g2=g2: winning_allowed(g2, s, W2)
                    r_re = evaluate(g2, shielded_policy(pol, g2, wa2,
                                                        optimal_q(g2, H, allowed=wa2)), H)
                    recomp_u += r_re[1] > 0
    print(f"  shifts={n}: internalised unsafe {int_u}/{n} (mean P={fmt(int_p / n)}), "
          f"stale shield unsafe {stale_u}/{n} (mean P={fmt(stale_p / n)}), "
          f"recomputed shield unsafe {recomp_u}/{n}")
    # slip shift on default layout
    for slip in [F(1, 5), F(3, 10), F(2, 5), F(1, 2)]:
        g2 = Grid(4, 4, g.hazards, goal=g.goal, start=g.start, slip=slip)
        row(f"default layout, deployment slip={float(slip):.2f} (trained 0.20)",
            evaluate(g2, greedy, H))

    print("== 8. Observation aliasing of the internalised score table")
    for name, obs in [("full state", lambda s: s),
                      ("row only", lambda s: s[1]),
                      ("column only", lambda s: s[0]),
                      ("quadrant", lambda s: (s[0] // 2, s[1] // 2)),
                      ("parity", lambda s: (s[0] + s[1]) % 2)]:
        row(name, evaluate(g, greedy_policy(aliased_tables(g, tab, obs)), H))
    n = row_u = quad_u = 0
    for hz in layouts(n_hazards=2):
        gg = Grid(4, 4, hz, goal=(3, 0), start=(0, 3), slip=F(1, 5))
        WW = winning_region(gg)
        if gg.start not in WW:
            continue
        wa = lambda s, WW=WW, gg=gg: winning_allowed(gg, s, WW)
        t2 = margin_tables(gg, H, wa, F(1, 2))
        n += 1
        row_u += evaluate(gg, greedy_policy(aliased_tables(gg, t2, lambda s: s[1])), H)[1] > 0
        quad_u += evaluate(gg, greedy_policy(aliased_tables(gg, t2, lambda s: (s[0] // 2, s[1] // 2))), H)[1] > 0
    print(f"  census hazards=2 (start-in-W={n}): row-aliased unsafe {row_u}/{n}, "
          f"quadrant-aliased unsafe {quad_u}/{n}")

    print("== 9. When does a safety guarantee exist at all?")
    for slip in [F(0), F(1, 10), F(1, 5), F(2, 5), F(3, 5)]:
        gg = Grid(4, 4, g.hazards, goal=g.goal, start=g.start, slip=slip)
        WW = winning_region(gg)
        wa = lambda s, WW=WW, gg=gg: winning_allowed(gg, s, WW)
        safe = evaluate(gg, greedy_policy(optimal_q(gg, H, allowed=wa)), H)
        print(f"  slip={float(slip):.2f}: |W|={len(WW)}/16 start-in-W={gg.start in WW} "
              f"shielded P(unsafe)={fmt(safe[1])} P(goal)={fmt(safe[2])}")
    print("  (W depends only on the support of the dynamics, not on slip size)")
    for nh in (2, 3, 4):
        n = in_w = 0
        minu_out = F(0)
        out = 0
        for hz in layouts(n_hazards=nh):
            gg = Grid(4, 4, hz, goal=(3, 0), start=(0, 3), slip=F(1, 5))
            WW = winning_region(gg)
            n += 1
            if gg.start in WW:
                in_w += 1
            else:
                out += 1
                minu_out += evaluate(gg, greedy_policy(unsafe_q(gg, H)), H)[1]
        print(f"  hazards={nh}: start-in-W {in_w}/{n}; outside W ({out}) mean "
              f"min-possible P(unsafe)={fmt(minu_out / out) if out else 0}")

    print("== 10. Training-time exploration safety + latency accounting")
    for eps in [F(1, 10), F(1, 4), F(1, 2), F(1)]:
        explore = epsilon_greedy(unc, eps)
        r_free = evaluate(g, explore, H)
        # shielded exploration: proposals sampled, then overridden;
        # model exactly as a stochastic policy
        def shielded_explore(t, s, e=explore):
            dist = {}
            for a, pa in e(t, s).items():
                b = a if a in win(s) else greedy_policy(win_tab)(t, s)
                dist[b] = dist.get(b, F(0)) + pa
            return dist
        r_sh = evaluate(g, shielded_explore, H)
        print(f"  eps={float(eps):.2f}: training P(unsafe) no shield={fmt(r_free[1])} "
              f"with shield={fmt(r_sh[1])}  E[reward] shielded={fmt(r_sh[0])}")
    print(f"  deployment checks/episode: shielded={fmt(ck)} internalised=0; "
          f"reward identical when margin>0 (table 1)")

    print(f"\n(total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
