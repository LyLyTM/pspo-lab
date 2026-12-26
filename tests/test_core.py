import unittest
from fractions import Fraction as F

from pspo.core import (Grid, aliased_tables, critical_q0, default_grid,
                       epsilon_greedy, evaluate, expected_overrides,
                       greedy_policy, internalised_tables, layouts,
                       margin_tables, one_step_allowed, optimal_q,
                       perturbed_greedy, rank_softmax, shielded_policy,
                       unsafe_q, winning_allowed, winning_region)

H = 14


class TestShield(unittest.TestCase):
    def setUp(self):
        self.g = default_grid()
        self.W = winning_region(self.g)
        self.win = lambda s: winning_allowed(self.g, s, self.W)

    def test_transitions_sum_to_one(self):
        for s in self.g.states:
            for a in range(4):
                self.assertEqual(sum(self.g.trans(s, a).values()), 1)

    def test_winning_region_excludes_hazards_includes_goal(self):
        self.assertTrue(self.g.hazards.isdisjoint(self.W))
        self.assertIn(self.g.goal, self.W)
        self.assertIn(self.g.start, self.W)

    def test_winning_shield_exactly_safe(self):
        r = evaluate(self.g, greedy_policy(optimal_q(self.g, H, allowed=self.win)), H)
        self.assertEqual(r[1], 0)

    def test_one_step_shield_leaks(self):
        # one-step safety does not compose: traps exist
        r = evaluate(self.g, greedy_policy(
            optimal_q(self.g, H, allowed=lambda s: one_step_allowed(self.g, s))), H)
        self.assertGreater(r[1], F(1, 5))

    def test_unconstrained_unsafe_but_richer(self):
        unc = evaluate(self.g, greedy_policy(optimal_q(self.g, H)), H)
        safe = evaluate(self.g, greedy_policy(optimal_q(self.g, H, allowed=self.win)), H)
        self.assertGreater(unc[1], 0)
        self.assertGreater(unc[0], safe[0])

    def test_shielded_proposal_equals_shielded_optimum(self):
        unc = greedy_policy(optimal_q(self.g, H))
        win_tab = optimal_q(self.g, H, allowed=self.win)
        a = evaluate(self.g, shielded_policy(unc, self.g, self.win, win_tab), H)
        b = evaluate(self.g, greedy_policy(win_tab), H)
        self.assertEqual(a, b)

    def test_overrides_positive(self):
        unc = greedy_policy(optimal_q(self.g, H))
        ov, ck = expected_overrides(self.g, unc, self.win, H)
        self.assertGreater(ov, 0)
        self.assertGreaterEqual(ck, ov)


class TestInternalisation(unittest.TestCase):
    def setUp(self):
        self.g = default_grid()
        self.W = winning_region(self.g)
        self.win = lambda s: winning_allowed(self.g, s, self.W)
        self.safe = evaluate(self.g, greedy_policy(
            optimal_q(self.g, H, allowed=self.win)), H)

    def test_margin_internalisation_reproduces_shield(self):
        for margin in (F(1, 100), F(1, 2), F(5)):
            r = evaluate(self.g, greedy_policy(margin_tables(self.g, H, self.win, margin)), H)
            self.assertEqual(r, self.safe)

    def test_naive_optimistic_q0_catastrophic(self):
        r = evaluate(self.g, greedy_policy(internalised_tables(self.g, H, self.win, F(1))), H)
        self.assertGreater(r[1], F(9, 10))

    def test_naive_zero_q0_still_unsafe(self):
        # zero init is optimistic relative to negative safe values
        r = evaluate(self.g, greedy_policy(internalised_tables(self.g, H, self.win, F(0))), H)
        self.assertGreater(r[1], F(9, 10))

    def test_pessimistic_q0_safe(self):
        crit = critical_q0(self.g, H, self.win)
        r = evaluate(self.g, greedy_policy(
            internalised_tables(self.g, H, self.win, crit - F(1, 100))), H)
        self.assertEqual(r, self.safe)

    def test_intervention_penalty_threshold(self):
        bad = evaluate(self.g, greedy_policy(
            internalised_tables(self.g, H, self.win, F(1), penalty=F(1))), H)
        good = evaluate(self.g, greedy_policy(
            internalised_tables(self.g, H, self.win, F(1), penalty=F(3))), H)
        self.assertGreater(bad[1], 0)
        self.assertEqual(good, self.safe)

    def test_score_noise_margin(self):
        tab = margin_tables(self.g, H, self.win, F(1, 2))
        safe = evaluate(self.g, perturbed_greedy(tab, F(1, 8), allowed=self.win), H)
        broken = evaluate(self.g, perturbed_greedy(tab, F(1, 2), allowed=self.win), H)
        self.assertEqual(safe[1], 0)
        self.assertGreater(broken[1], F(9, 10))

    def test_stochastic_deployment_breaks_guarantee(self):
        tab = margin_tables(self.g, H, self.win, F(1, 2))
        greedy = greedy_policy(tab)
        self.assertEqual(evaluate(self.g, greedy, H)[1], 0)
        self.assertGreater(evaluate(self.g, epsilon_greedy(greedy, F(1, 20)), H)[1], 0)
        self.assertGreater(evaluate(self.g, rank_softmax(tab, F(1, 16)), H)[1], 0)

    def test_aliasing_breaks_internalisation(self):
        tab = margin_tables(self.g, H, self.win, F(1, 2))
        full = evaluate(self.g, greedy_policy(aliased_tables(self.g, tab, lambda s: s)), H)
        parity = evaluate(self.g, greedy_policy(
            aliased_tables(self.g, tab, lambda s: (s[0] + s[1]) % 2)), H)
        self.assertEqual(full, self.safe)
        self.assertGreater(parity[1], 0)


class TestLagrangianAndShift(unittest.TestCase):
    def setUp(self):
        self.g = default_grid()
        self.W = winning_region(self.g)
        self.win = lambda s: winning_allowed(self.g, s, self.W)

    def test_small_lambda_still_unsafe(self):
        for lam in (F(1, 2), F(1), F(2), F(4)):
            r = evaluate(self.g, greedy_policy(optimal_q(self.g, H, hazard_penalty=lam)), H)
            self.assertGreater(r[1], 0)

    def test_extra_hazard_breaks_internalised_and_stale_shield(self):
        tab = margin_tables(self.g, H, self.win, F(1, 2))
        pol = greedy_policy(tab)
        g2 = Grid(4, 4, tuple(self.g.hazards) + ((0, 1),), goal=self.g.goal,
                  start=self.g.start, slip=self.g.slip)
        self.assertGreater(evaluate(g2, pol, H)[1], 0)
        W2 = winning_region(g2)
        wa2 = lambda s: winning_allowed(g2, s, W2)
        r = evaluate(g2, shielded_policy(pol, g2, wa2, optimal_q(g2, H, allowed=wa2)), H)
        self.assertEqual(r[1], 0)

    def test_slip_size_does_not_change_winning_region(self):
        for slip in (F(1, 10), F(1, 5), F(3, 5)):
            gg = Grid(4, 4, self.g.hazards, goal=self.g.goal,
                      start=self.g.start, slip=slip)
            self.assertEqual(winning_region(gg), self.W)

    def test_min_unsafe_zero_when_start_in_w(self):
        r = evaluate(self.g, greedy_policy(unsafe_q(self.g, H)), H)
        self.assertEqual(r[1], 0)

    def test_census_winning_shield_always_safe(self):
        checked = 0
        for hz in layouts(n_hazards=2):
            gg = Grid(4, 4, hz, goal=(3, 0), start=(0, 3), slip=F(1, 5))
            WW = winning_region(gg)
            if gg.start not in WW:
                continue
            wa = lambda s, WW=WW, gg=gg: winning_allowed(gg, s, WW)
            r = evaluate(gg, greedy_policy(optimal_q(gg, H, allowed=wa)), H)
            self.assertEqual(r[1], 0)
            checked += 1
        self.assertEqual(checked, 90)


if __name__ == "__main__":
    unittest.main()
