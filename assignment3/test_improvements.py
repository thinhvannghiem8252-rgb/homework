"""Numerical checks for the optional experiments, separate from course grading."""
import unittest
from assignment3.improvements import offline_q, history_q, model, collect_extra


class ImprovementTests(unittest.TestCase):
    def test_learning_rate_schedules_and_repeat_passes(self):
        data = [[('B2','w',2.0,'B1',True), ('B2','w',4.0,'B1',True)]]
        fixed = offline_q(data, 'fixed', 1)
        inverse = offline_q(data, 'inverse', 1)
        sqrt = offline_q(data, 'sqrt', 1)
        repeated = offline_q(data, 'fixed', 2)
        self.assertAlmostEqual(fixed.get_q_value('B2','w'), 2.5)
        self.assertAlmostEqual(inverse.get_q_value('B2','w'), 3.0)
        self.assertAlmostEqual(sqrt.get_q_value('B2','w'), 2.0 + 2.0 / 2**.5)
        self.assertAlmostEqual(repeated.get_q_value('B2','w'), 3.125)

    def test_history_updates_only_the_matching_context(self):
        data = [[('B2','g',2.0,'B3',False), ('B3','w',3.0,'B1',True)]]
        agent = history_q(data)
        self.assertAlmostEqual(agent.get_q_value(('B2','START'),'g'), 1.0)
        self.assertAlmostEqual(agent.get_q_value(('B3','B2'),'w'), 1.5)
        self.assertEqual(agent.get_q_value(('B3','B4'),'w'), 0.0)

    def test_conservative_penalty_does_not_change_count_model(self):
        data = [[('B2','g',2.0,'B3',False), ('B2','g',4.0,'B1',True)]]
        normal, cautious = model(data), model(data, conservative=True)
        self.assertEqual(normal.get_transition('B2','g'), cautious.get_transition('B2','g'))
        self.assertAlmostEqual(cautious.get_reward('B2','g'), 3.0 - 2 / 2**.5)
        self.assertAlmostEqual(cautious.get_reward('B3','w'), -2.0)

    def test_additional_sampling_respects_exact_step_budget(self):
        for targeted in (False, True):
            episodes = collect_extra(2026, targeted, steps=27)
            self.assertEqual(sum(map(len, episodes)), 27)
            self.assertTrue(all(len(item) == 5 for episode in episodes for item in episode))


if __name__ == '__main__':
    unittest.main()
