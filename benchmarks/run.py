"""Ten exact tables for budgetmix-lab.  Run: python3 -m benchmarks.run"""

from fractions import Fraction as F

from budgetmix.core import (
    Instance, capped_utility, decay_maintenance, dp_best, dp_min_cost,
    greedy_budget, greedy_to_observed_target, greedy_to_target, hill_climb,
    main_instance, min_ratio, only_source, ratios, required_x,
    uniform_budget, uniform_to_target,
)


def d(x, places=4):
    return f"{float(x):.{places}f}"


def table1(inst):
    print("== 1. Cheapest way to meet every target (main instance) ==")
    print("required effective demos:", [str(x) for x in required_x(inst)])
    rows = []
    cost, counts = dp_min_cost(inst, max_cost=160)
    rows.append(("DP oracle", cost, counts, True))
    for name, kw in [
        ("greedy capped/cost", {}),
        ("greedy min-ratio/cost", {"utility": "min_ratio"}),
        ("greedy capped gain (ignore cost)", {"per_cost": False}),
        ("greedy uncapped/cost", {"utility": "uncapped"}),
    ]:
        spent, counts, ok = greedy_to_target(inst, **kw)
        rows.append((name, spent, counts, ok))
    for mode in ("spend", "count"):
        spent, counts, ok = uniform_to_target(inst, mode)
        rows.append((f"uniform {mode}", spent, counts, ok))
    for s, name in enumerate(("sim only", "novice only", "expert only")):
        spent, counts, ok = only_source(inst, s, max_count=200)
        rows.append((name, spent if ok else None, counts, ok))
    for name, spent, counts, ok in rows:
        print(f"{name:38s} cost={spent if ok else 'infeasible':>10} "
              f"counts={counts} min_ratio={d(min_ratio(inst, counts))}")


def table2(inst):
    print("\n== 2. Best min target-ratio under a total budget ==")
    print("budget  DP-min-ratio  DP-capped(min)  greedy(min)  uniform-spend(min)")
    for b in (6, 12, 18, 24, 36, 48, 72):
        v_min, c_min, _ = dp_best(inst, b, "min_ratio")
        _, c_cap, _ = dp_best(inst, b, "capped")
        g, _ = greedy_budget(inst, b)
        u, _ = uniform_budget(inst, b, "spend")
        print(f"{b:6d}  {d(v_min)} {c_min}  {d(min_ratio(inst, c_cap))} {c_cap}  "
              f"{d(min_ratio(inst, g))} {g}  {d(min_ratio(inst, u))} {u}")


def table3(inst):
    print("\n== 3. Source-cost thresholds: optimal mixture regimes ==")
    print("expert cost: DP cost/counts | greedy | uniform-spend | DP/uniform")
    for ce in (2, 3, 4, 5, 6, 8, 10, 14, 20):
        i2 = inst.with_costs((1, 3, ce))
        cost, counts = dp_min_cost(i2, max_cost=200)
        g, _, _ = greedy_to_target(i2)
        u, _, _ = uniform_to_target(i2, "spend")
        print(f"  {ce:3d}  {cost:4d} {counts}  greedy={g} uniform={u} "
              f"ratio={d(F(cost, u))}")
    print("novice cost: DP cost/counts")
    for cn in (1, 2, 3, 4, 6, 9):
        i2 = inst.with_costs((1, cn, 6))
        cost, counts = dp_min_cost(i2, max_cost=200)
        print(f"  {cn:3d}  {cost:4d} {counts}")


def table4(inst):
    print("\n== 4. Targets as a fraction of the plateau: cost explosion ==")
    for f in (F(1, 2), F(3, 5), F(7, 10), F(4, 5), F(17, 20), F(9, 10),
              F(19, 20)):
        i2 = inst.with_targets(tuple(f * p for p in inst.plateaus))
        cost, counts = dp_min_cost(i2, max_cost=400)
        g, _, _ = greedy_to_target(i2)
        print(f"  f={d(f, 2)}  required_x={[str(x) for x in required_x(i2)]} "
              f"DP={cost} {counts} greedy={g}")
    i2 = inst.with_targets((F(3, 5), F(3, 5), F(9, 10)))  # above plateau 17/20
    print("  target above plateau:", dp_min_cost(i2, max_cost=400),
          "(infeasible at any cost)")


def table5(inst):
    print("\n== 5. Transfer structure ==")
    variants = {
        "main (asymmetric)": inst.benefits,
        "diagonal (no transfer)": ((F(1), F(0), F(0)), (F(0), F(1), F(0)),
                                   (F(0), F(0), F(2))),
        "generalist (all equal)": tuple((F(1, 2),) * 3 for _ in range(3)),
        "negative sim->task3": ((F(1), F(1, 2), F(-1, 2)),
                                (F(1, 2), F(1), F(1, 2)),
                                (F(1, 4), F(1, 2), F(2))),
        "negative expert->task1": ((F(1), F(1, 2), F(0)),
                                   (F(1, 2), F(1), F(1, 2)),
                                   (F(-1), F(1, 2), F(2))),
    }
    for name, benefits in variants.items():
        i2 = inst.with_benefits(benefits)
        cost, counts = dp_min_cost(i2, max_cost=240)
        g, gc, gok = greedy_to_target(i2)
        us, _, usok = uniform_to_target(i2, "spend", max_cost=400)
        uc, _, _ = uniform_to_target(i2, "count")
        print(f"{name:26s} DP={cost} {counts} greedy={g if gok else 'stuck'} "
              f"{gc} uniform-spend={us if usok else '>400'} uniform-count={uc}")


def table6(inst):
    print("\n== 6. Surrogate error in hill climbing (step budget 12) ==")
    cases = [
        ("true surrogate", (F(1), F(1), F(1))),
        ("overestimate sim x2", (F(2), F(1), F(1))),
        ("overestimate sim x4", (F(4), F(1), F(1))),
        ("underestimate expert /2", (F(1), F(1), F(1, 2))),
        ("underestimate expert /4", (F(1), F(1), F(1, 4))),
        ("overestimate expert x2", (F(1), F(1), F(2))),
        ("overestimate novice x2", (F(1), F(2), F(1))),
    ]
    for name, factors in cases:
        cells = []
        for label, kw in [
            ("static batch", {}),
            ("adapt/step", {"adapt_decay": F(1, 2)}),
        ]:
            r = hill_climb(inst, 12, "greedy_batch",
                           surrogate_factors=factors, **kw)
            cells.append(f"{label}={r['spent']}{'' if r['reached'] else ' FAIL'}")
        r = hill_climb(inst, 12, "greedy_seq", surrogate_factors=factors,
                       adapt_decay=F(1, 2))
        cells.append(f"adapt/demo={r['spent']}{'' if r['reached'] else ' FAIL'}")
        print(f"{name:26s} " + "  ".join(cells))


def table7(inst):
    print("\n== 7. Per-step budget: batching, indivisibility, overshoot ==")
    print("step  greedy-batch  dp-step  uniform  greedy-carry  wasted(batch)")
    for b in (3, 6, 10, 12, 18, 24, 36, 60, 120):
        g = hill_climb(inst, b, "greedy_batch")
        dp = hill_climb(inst, b, "dp_step")
        u = hill_climb(inst, b, "uniform")
        gc = hill_climb(inst, b, "greedy_batch", carry=True)
        print(f"{b:4d}  {g['spent']:5d} ({g['steps']} steps)  {dp['spent']:5d}  "
              f"{u['spent']:5d}  {gc['spent']:5d}  {g['leftover_wasted']}")


def table8(inst):
    print("\n== 8. Census: 108 instances, greedy/uniform vs DP ==")
    n = greedy_opt = 0
    greedy_gaps, uniform_gaps, ratios_u = [], [], []
    worst = None
    for ce in (4, 6, 9):
        for cn in (2, 3):
            for b_sim2 in (F(1, 4), F(1, 2), F(1)):
                for b_exp3 in (F(1), F(3, 2), F(2)):
                    for tgt3 in (F(3, 5), F(7, 10)):
                        i2 = Instance(
                            inst.plateaus, inst.scales,
                            (F(3, 5), F(3, 5), tgt3), (1, cn, ce),
                            ((F(1), b_sim2, F(0)), (F(1, 2), F(1), F(1, 2)),
                             (F(1, 4), F(1, 2), b_exp3)))
                        cost, _ = dp_min_cost(i2, max_cost=200)
                        g, _, _ = greedy_to_target(i2)
                        u, _, _ = uniform_to_target(i2, "spend")
                        n += 1
                        greedy_gaps.append(g - cost)
                        uniform_gaps.append(u - cost)
                        ratios_u.append(F(cost, u))
                        greedy_opt += g == cost
                        if worst is None or g - cost > worst[0]:
                            worst = (g - cost, ce, cn, b_sim2, b_exp3, tgt3,
                                     cost, g, u)
    print(f"instances={n} greedy optimal={greedy_opt} "
          f"greedy gap avg={d(F(sum(greedy_gaps), n))} max={max(greedy_gaps)}")
    print(f"uniform-spend gap avg={d(F(sum(uniform_gaps), n))} "
          f"max={max(uniform_gaps)} DP/uniform avg={d(sum(ratios_u) / n)} "
          f"min={d(min(ratios_u))}")
    print("worst greedy case (gap, expert_cost, novice_cost, sim->t2, "
          f"expert->t3, target3, DP, greedy, uniform) = {worst}")


def table9(inst):
    print("\n== 9. Planning objective mismatch under a budget ==")
    for b in (12, 24, 36, 48):
        for obj in ("sum", "uncapped", "capped", "min_ratio"):
            _, counts, _ = dp_best(inst, b, obj)
            print(f"B={b:3d} {obj:10s} counts={counts} "
                  f"ratios={[d(r, 3) for r in ratios(inst, counts)]} "
                  f"min={d(min_ratio(inst, counts))} "
                  f"capped={d(capped_utility(inst, counts))}")


def table10(inst):
    print("\n== 10. Warm start, decay maintenance, biased evaluation ==")
    for base in ((0, 0, 0), (4, 0, 0), (0, 12, 0), (0, 0, 14), (4, 12, 0),
                 (2, 6, 7), (10, 10, 10)):
        i2 = inst.with_base(tuple(F(x) for x in base))
        cost, counts = dp_min_cost(i2, max_cost=160)
        g, _, _ = greedy_to_target(i2)
        print(f"base={base} DP={cost} {counts} greedy={g}")
    for decay in (F(1), F(9, 10), F(4, 5), F(2, 3), F(1, 2)):
        total_g, per_g = decay_maintenance(inst, decay, 8, "greedy")
        total_dp, _ = decay_maintenance(inst, decay, 8, "dp")
        print(f"decay={decay} maintenance 8 steps greedy={total_g} {per_g} "
              f"DP={total_dp}")
    for utility in ("capped", "uncapped", "min_ratio"):
        for eps in (F(-1, 5), F(-1, 10), F(0), F(1, 10), F(1, 5)):
            spent, counts, true_min = greedy_to_observed_target(
                inst, eps, utility=utility, max_cost=400)
            print(f"eval utility={utility:10s} eps={str(eps):>5} spent={spent} "
                  f"counts={counts} true_min_ratio={d(true_min)}")


def main():
    inst = main_instance()
    table1(inst)
    table2(inst)
    table3(inst)
    table4(inst)
    table5(inst)
    table6(inst)
    table7(inst)
    table8(inst)
    table9(inst)
    table10(inst)


if __name__ == "__main__":
    main()
