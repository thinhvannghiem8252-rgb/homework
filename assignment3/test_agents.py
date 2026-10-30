"""Small independent numerical checks; run from the assignment3 parent."""
import unittest
from assignment3.model_based import ModelBasedAgent
from assignment3.q_learning import QLearningAgent


class AgentTests(unittest.TestCase):
    def test_model_counts_and_unknown_default(self):
        a = ModelBasedAgent(['B1', 'B2', 'B3'], ['w', 'g'])
        a.learn_model([[('B2', 'w', 2, 'B3', False),
                        ('B2', 'w', -4, 'B1', True),
                        ('B2', 'w', 5, 'B3', False)]])
        self.assertEqual(a.get_transition('B2', 'w'), {'B1': 1/3, 'B2': 0, 'B3': 2/3})
        self.assertEqual(a.get_reward('B2', 'w'), 1.0)
        self.assertEqual(a.get_transition('B3', 'g'), {'B1': 1/3, 'B2': 1/3, 'B3': 1/3})
        self.assertEqual(a.get_reward('B3', 'g'), 0.0)
        returned = a.get_transition('B2', 'w')
        returned['B1'] = 100
        self.assertEqual(a.get_transition('B2', 'w')['B1'], 1/3)

    def test_synchronous_sweeps_and_terminal_continuation(self):
        a = ModelBasedAgent(['B1', 'B2', 'B3'], ['w'], gamma=.9)
        a.learn_model([[('B2','w',0,'B3',False), ('B3','w',1,'B1',True)]])
        a.run_value_iteration(max_iterations=1)
        self.assertEqual(a.get_value('B2'), 0.0)
        self.assertEqual(a.get_value('B3'), 1.0)
        self.assertEqual(a.get_value('B1'), 0.0)
        a.run_value_iteration(max_iterations=1)
        self.assertAlmostEqual(a.get_value('B2'), .9)
        self.assertEqual(a.get_value('B3'), 1.0)

    def test_relearn_resets_model_and_course_ties(self):
        a = ModelBasedAgent(['B1','B2'], ['i2','w','g','i1'])
        a.learn_model([[('B2','g',4,'B2',False)]])
        a.learn_model([])
        self.assertEqual(a.get_reward('B2','g'), 0)
        self.assertEqual(a.get_policy('B2'), 'w')
        b = QLearningAgent(['B1','B2'], ['i2','w','g','i1'])
        self.assertEqual(b.get_policy('B2'), 'w')

    def test_q_learning_done_bootstrap_and_order(self):
        b = QLearningAgent(['B1','B2'], ['w','g'], gamma=.9, alpha=.5)
        b.update('B2', 'w', 4, 'B2', False)
        self.assertEqual(b.get_q_value('B2','w'), 2.0)
        b.update('B2', 'g', 2, 'B2', False)
        self.assertAlmostEqual(b.get_q_value('B2','g'), 1.9)
        b.update('B2', 'w', -10, 'B1', True)
        self.assertEqual(b.get_q_value('B2','w'), -4.0)

    def test_offline_no_sampling_and_mode_irrelevant(self):
        episodes = [[('B2','w',2,'B2',False), ('B2','w',0,'B1',True)]]
        a = QLearningAgent(['B1','B2'],['w','g'],seed=1)
        b = QLearningAgent(['B1','B2'],['w','g'],seed=2)
        a.select_action = lambda _: self.fail('offline learning must not sample')
        a.learn(episodes, mode='fixed')
        b.learn(episodes, mode='decay')
        self.assertEqual(a.get_q_value('B2','w'), .5)
        self.assertEqual(a.q, b.q)


if __name__ == '__main__':
    unittest.main()
