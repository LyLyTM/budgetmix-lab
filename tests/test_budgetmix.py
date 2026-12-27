import unittest
from fractions import Fraction as F

from budgetmix.core import (
    Instance, capped_utility, decay_maintenance, dp_best, dp_min_cost,
    effective, greedy_budget, greedy_to_observed_target, greedy_to_target,
    hill_climb, main_instance, min_ratio, only_source, ratios, required_x,
    success, total_cost, uniform_budget, uniform_to_target,
)


class TestCurves(unittest.TestCase):
    def setUp(self):
        self.inst = main_instance()

    def test_required_x(self):
        self.assertEqual(required_x(self.inst), (F(4), F(12), F(14)))

    def test_success_at_required_x_hits_targets(self):
        i2 = self.inst.with_base(required_x(self.inst))
        self.assertEqual(success(i2, (0, 0, 0)), self.inst.targets)
        self.assertEqual(min_ratio(i2, (0, 0, 0)), F(1))

    def test_plateau_is_asymptote(self):
        s = success(self.inst, (10 ** 6, 0, 0))
        self.assertLess(s[0], self.inst.plateaus[0])
        self.assertGreater(s[0], F(89, 100))

    def test_target_above_plateau_infeasible(self):
        i2 = self.inst.with_targets((F(3, 5), F(3, 5), F(9, 10)))
        self.assertIsNone(required_x(i2)[2])
        self.assertIsNone(dp_min_cost(i2, max_cost=200))

    def test_negative_effective_clamps_to_zero_success(self):
        i2 = self.inst.with_benefits(
            ((F(1), F(1, 2), F(-1, 2)),) + self.inst.benefits[1:])
        self.assertEqual(effective(i2, (4, 0, 0))[2], F(-2))
        self.assertEqual(success(i2, (4, 0, 0))[2], F(0))


class TestOracleAndPolicies(unittest.TestCase):
    def setUp(self):
        self.inst = main_instance()

    def test_dp_min_cost_main(self):
        cost, counts = dp_min_cost(self.inst, max_cost=160)
        self.assertEqual((cost, counts), (57, (3, 8, 5)))
        self.assertGreaterEqual(min_ratio(self.inst, counts), F(1))

    def test_dp_no_cheaper_feasible(self):
        # Every vector costing < 57 misses at least one target.
        for total in range(57):
            for n0 in range(total + 1):
                for n1 in range((total - n0) // 3 + 1):
                    rest = total - n0 - 3 * n1
                    if rest % 6:
                        continue
                    counts = (n0, n1, rest // 6)
                    self.assertLess(min_ratio(self.inst, counts), F(1))

    def test_greedy_and_uniform_costs(self):
        self.assertEqual(greedy_to_target(self.inst)[:2], (61, (4, 9, 5)))
        self.assertEqual(uniform_to_target(self.inst, "spend")[:2],
                         (82, (25, 9, 5)))
        self.assertEqual(uniform_to_target(self.inst, "count")[:2],
                         (60, (6, 6, 6)))

    def test_uncapped_utility_overshoots(self):
        spent, counts, ok = greedy_to_target(self.inst, utility="uncapped")
        self.assertTrue(ok)
        self.assertEqual(spent, 87)
        self.assertGreater(ratios(self.inst, counts)[0], F(13, 10))

    def test_single_source(self):
        self.assertFalse(only_source(self.inst, 0, max_count=50)[2])
        self.assertEqual(only_source(self.inst, 1)[:2], (84, (0, 28, 0)))
        self.assertEqual(only_source(self.inst, 2)[:2], (144, (0, 0, 24)))

    def test_dp_best_budget_objectives(self):
        v, counts, spent = dp_best(self.inst, 24, "min_ratio")
        self.assertEqual(counts, (3, 3, 2))
        self.assertLessEqual(spent, 24)
        _, capped_counts, _ = dp_best(self.inst, 24, "capped")
        self.assertGreater(capped_utility(self.inst, capped_counts),
                           capped_utility(self.inst, counts))
        self.assertLess(min_ratio(self.inst, capped_counts), v)

    def test_greedy_budget_starves_hard_task_early(self):
        counts, spent = greedy_budget(self.inst, 6)
        self.assertEqual(counts, (6, 0, 0))
        self.assertEqual(min_ratio(self.inst, counts), F(0))

    def test_uniform_budget_respects_budget(self):
        for b in (0, 1, 5, 17, 40):
            counts, spent = uniform_budget(self.inst, b)
            self.assertLessEqual(spent, b)
            self.assertEqual(spent, total_cost(self.inst, counts))


class TestRegimes(unittest.TestCase):
    def setUp(self):
        self.inst = main_instance()

    def test_expert_cost_regimes(self):
        cheap = dp_min_cost(self.inst.with_costs((1, 3, 4)), max_cost=200)
        mid = dp_min_cost(self.inst.with_costs((1, 3, 6)), max_cost=200)
        dear = dp_min_cost(self.inst.with_costs((1, 3, 20)), max_cost=200)
        self.assertEqual(cheap, (45, (17, 0, 7)))   # novice unused
        self.assertEqual(mid, (57, (3, 8, 5)))      # all three sources
        self.assertEqual(dear, (84, (0, 28, 0)))    # expert abandoned
        # Optimal cost saturates once the expert is priced out.
        self.assertEqual(
            dp_min_cost(self.inst.with_costs((1, 3, 14)), max_cost=200)[0], 84)

    def test_generalist_cheapest_dominates(self):
        i2 = self.inst.with_benefits(tuple((F(1, 2),) * 3 for _ in range(3)))
        self.assertEqual(dp_min_cost(i2, max_cost=120), (28, (28, 0, 0)))
        self.assertEqual(uniform_to_target(i2, "spend")[0], 55)

    def test_diagonal_greedy_is_optimal(self):
        i2 = self.inst.with_benefits(
            ((F(1), F(0), F(0)), (F(0), F(1), F(0)), (F(0), F(0), F(2))))
        self.assertEqual(dp_min_cost(i2, max_cost=200)[0], 82)
        self.assertEqual(greedy_to_target(i2)[0], 82)

    def test_negative_transfer_greedy_dead_zone(self):
        i2 = self.inst.with_benefits(
            ((F(1), F(1, 2), F(-1, 2)), (F(1, 2), F(1), F(1, 2)),
             (F(1, 4), F(1, 2), F(2))))
        self.assertEqual(dp_min_cost(i2, max_cost=200), (58, (1, 9, 5)))
        spent, counts, ok = greedy_to_target(i2)
        self.assertFalse(ok)               # zero-gradient plateau
        self.assertEqual(counts, (24, 0, 0))
        self.assertFalse(uniform_to_target(i2, "spend", max_cost=400)[2])

    def test_plateau_target_cost_explosion(self):
        costs = []
        for f in (F(1, 2), F(7, 10), F(9, 10), F(19, 20)):
            i2 = self.inst.with_targets(
                tuple(f * p for p in self.inst.plateaus))
            costs.append(dp_min_cost(i2, max_cost=400)[0])
        self.assertEqual(costs, [15, 35, 132, 277])


class TestHillClimb(unittest.TestCase):
    def setUp(self):
        self.inst = main_instance()

    def test_true_surrogate_step12(self):
        r = hill_climb(self.inst, 12, "greedy_batch")
        self.assertTrue(r["reached"])
        self.assertEqual((r["spent"], r["steps"]), (60, 5))

    def test_static_optimism_stops_early_and_fails(self):
        r = hill_climb(self.inst, 12, "greedy_batch",
                       surrogate_factors=(F(2), F(1), F(1)))
        self.assertFalse(r["reached"])
        self.assertLess(r["spent"], 60)

    def test_adaptation_rescues_surrogate_error(self):
        for factors in ((F(2), F(1), F(1)), (F(1), F(1), F(1, 4)),
                        (F(1), F(2), F(1))):
            r = hill_climb(self.inst, 12, "greedy_seq",
                           surrogate_factors=factors, adapt_decay=F(1, 2))
            self.assertTrue(r["reached"], factors)
            self.assertEqual(r["spent"], 60, factors)

    def test_underestimating_expert_overspends(self):
        r = hill_climb(self.inst, 12, "greedy_batch",
                       surrogate_factors=(F(1), F(1), F(1, 2)))
        self.assertTrue(r["reached"])
        self.assertEqual(r["spent"], 90)
        self.assertEqual(r["counts"][2], 0)  # never buys the expert

    def test_step_budget_below_expert_cost_excludes_expert(self):
        r = hill_climb(self.inst, 3, "greedy_batch")
        self.assertEqual(r["spent"], 90)
        self.assertEqual(r["counts"][2], 0)
        u = hill_climb(self.inst, 3, "uniform")
        self.assertEqual(u["spent"], 168)

    def test_large_step_dp_recovers_one_shot_optimum(self):
        self.assertEqual(hill_climb(self.inst, 60, "dp_step")["spent"], 57)
        self.assertEqual(hill_climb(self.inst, 60, "greedy_batch")["spent"], 64)
        self.assertEqual(hill_climb(self.inst, 120, "uniform")["spent"], 120)


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.inst = main_instance()

    def test_warm_start_easy_task_worthless(self):
        i2 = self.inst.with_base((F(4), F(0), F(0)))
        self.assertEqual(dp_min_cost(i2, max_cost=160), (57, (3, 8, 5)))
        i3 = self.inst.with_base((F(0), F(0), F(14)))
        self.assertEqual(dp_min_cost(i3, max_cost=160), (24, (24, 0, 0)))

    def test_decay_maintenance(self):
        self.assertEqual(decay_maintenance(self.inst, F(1), 8)[0], 0)
        total_g, per_g = decay_maintenance(self.inst, F(1, 2), 8, "greedy")
        total_dp, _ = decay_maintenance(self.inst, F(1, 2), 8, "dp")
        self.assertEqual((total_g, total_dp), (247, 232))
        self.assertTrue(all(s > 0 for s in per_g))

    def test_biased_evaluation(self):
        spent, _, true_min = greedy_to_observed_target(self.inst, F(1, 10))
        self.assertEqual(spent, 49)
        self.assertLess(true_min, F(1))          # stops too early
        # Capped utility protects against pessimistic evaluation...
        spent, _, _ = greedy_to_observed_target(self.inst, F(-1, 5))
        self.assertEqual(spent, 61)
        # ...uncapped utility does not.
        spent, _, _ = greedy_to_observed_target(
            self.inst, F(-1, 10), utility="uncapped")
        self.assertEqual(spent, 190)

    def test_custom_instance_validation(self):
        with self.assertRaises(AssertionError):
            Instance((F(1),), (F(1),), (F(1, 2),), (1, 2), ((F(1),),))


if __name__ == "__main__":
    unittest.main()
