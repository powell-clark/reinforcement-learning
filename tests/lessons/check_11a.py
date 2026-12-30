"""Known answers for Lesson 11A. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np

near = np.testing.assert_allclose


def test_model_is_what_was_observed(lesson):
    # One observation, state 0 to state 1 paying 1: the best estimate is that this always happens
    agent = lesson.DynaAgent(100, 2)
    agent.update_model(0, 0, 1.0, 1)
    near([agent.model_p[0, 0, 1], agent.model_r[0, 0]], [1, 1])
    # Then 3 more: to 2 paying 5, to 1 paying 3 and to 1 paying 1. State 1 has 3 of 4, and the mean reward is 10/4
    for reward, s_next in [(5.0, 2), (3.0, 1), (1.0, 1)]:
        agent.update_model(0, 0, reward, s_next)
    near([agent.model_p[0, 0, 1], agent.model_p[0, 0, 2], agent.model_r[0, 0]], [3 / 4, 1 / 4, 10 / 4])


def test_one_real_step(lesson):
    # V(0) moves a tenth of the way to 2 + 0.5 * V(1) = 4
    agent = lesson.DynaAgent(2, 1, alpha=0.1, gamma=0.5, planning_steps=0)
    agent.V[1] = 4.0
    agent.step(0, 0, 2.0, 1)
    near(agent.V, [0.4, 4.0])


def test_a_step_also_plans(lesson):
    # State 0 pays -1 and leads to state 1, which pays 10 and ends in state 2. Each is seen once. Only planning can then
    # find V(1) = 10 and V(0) = -1 + 0.95 * 10 = 8.5. The two real updates alone leave V(0) at -0.3
    np.random.seed(0)
    agent = lesson.DynaAgent(3, 1, alpha=0.3, gamma=0.95, planning_steps=400)
    agent.step(0, 0, -1.0, 1)
    agent.step(1, 0, 10.0, 2)
    near(agent.V, [8.5, 10.0, 0.0], atol=1e-6)


def test_planning_evaluates_the_given_policy(lesson):
    # State 0 leads to state 1, which is never left, whatever is done. Action 0 pays 0 and action 1 pays 1. Each is
    # tried once, and the policy takes action 1 a tenth of the time, so V(0) = 0.1, not 0.5 or 1.
    np.random.seed(0)
    agent = lesson.DynaAgent(2, 2, alpha=0.01, gamma=0.9, planning_steps=1, policy=[[0.9, 0.1], [0.9, 0.1]])
    agent.update_model(0, 0, 0.0, 1)
    agent.update_model(0, 1, 1.0, 1)
    values = []
    for _ in range(20000):
        agent.planning()
        values.append(agent.V[0])
    # One standard error of this average is 0.3 / sqrt(19000) = 0.002
    near(np.mean(values[1000:]), 0.1, atol=0.01)


def test_planning_never_uses_an_untried_action(lesson):
    # Only action 0 was tried in state 0, and it pays 1. An imagined action 1 would pay 0 and pull V(0) below 1.
    np.random.seed(0)
    agent = lesson.DynaAgent(2, 2, alpha=0.5, gamma=0.9, planning_steps=200)
    agent.update_model(0, 0, 1.0, 1)
    agent.planning()
    near(agent.V, [1.0, 0.0], atol=1e-9)


def test_printed_values_match_the_exact_ones(lesson):
    # V_exact must satisfy the policy's own Bellman equation, written out state by state
    P, R, V = lesson.P, lesson.R, lesson.V_exact
    for s in range(4):
        near(V[s], sum(p * (R[s, a] + 0.9 * P[s, a] @ V) for a, p in enumerate([0.9, 0.1])), rtol=1e-9)
    near(np.mean(lesson.late_V, axis=0), V, atol=0.3)


def test_model_error_growth(lesson):
    # Two steps from 1 with K = 2 and delta = 0.5. Real: 2, 4. Model: 2.5, then 2 * 2.5 + 0.5 = 5.5
    near(lesson.rollout_error(2.0, 0.5, 2), [0.5, 1.5])
    # Only K = 1 is linear, 20 * 0.01. Otherwise 0.01 * (K^20 - 1) / (K - 1): 0.8^20 = 0.01152922, 1.2^20 = 38.33760
    for K, by_hand in [(1.0, 0.2), (0.8, 0.04942354), (1.2, 1.866880)]:
        near(lesson.rollout_error(K, 0.01, 20)[-1], by_hand, rtol=1e-6)


def test_error_bound(lesson):
    # delta * (1 + K + K^2) at the third step
    near(lesson.error_bound(3.0, 0.1, 3), [0.1, 0.4, 1.3])


def test_chart_shows_errors_and_bounds(lesson):
    # For each K the measured errors come first, then the bound. Here the two are equal
    lines = [line.get_ydata() for line in lesson.ax.get_lines()]
    for drawn in (lines[::2], lines[1::2]):
        near([y[0] for y in drawn], [0.01] * 3)
        near([y[-1] for y in drawn], [0.04942354, 0.2, 1.866880], rtol=1e-6)


# Planted one at a time by `check_lessons.py 11a --prove`; the named test must catch each
FAULTS = [
    {'name': 'the model starts out believing in every transition', 'caught_by': 'test_model_is_what_was_observed',
     'find': 'self.counts = np.zeros(', 'replace': 'self.counts = np.ones('},
    {'name': 'the reward model is pulled towards zero', 'caught_by': 'test_model_is_what_was_observed',
     'find': '(r - self.model_r[s, a]) / n', 'replace': '(r - self.model_r[s, a]) * self.alpha'},
    {'name': 'the direct update overwrites V', 'caught_by': 'test_one_real_step',
     'find': 'def direct_rl(self, s, r, s_next):\n        """Direct temporal difference update."""\n        self.V[s] = self.V[s] + self.alpha * (r + self.gamma * self.V[s_next] - self.V[s])',
     'replace': 'def direct_rl(self, s, r, s_next):\n        """Direct temporal difference update."""\n        self.V[s] = r + self.gamma * self.V[s_next]'},
    {'name': 'a step never plans', 'caught_by': 'test_a_step_also_plans',
     'find': '        self.direct_rl(s, r, s_next)\n        self.planning()', 'replace': '        self.direct_rl(s, r, s_next)'},
    {'name': 'planning picks actions at random, not from the policy', 'caught_by': 'test_planning_evaluates_the_given_policy',
     'find': 'a = self.act(s)', 'replace': 'a = np.random.randint(self.n_actions)'},
    {'name': 'planning imagines actions that were never tried', 'caught_by': 'test_planning_never_uses_an_untried_action',
     'find': 'continue  # never tried here, so the model has nothing to simulate',
     'replace': 'self.model_p[s, a] = 1 / self.n_states'},
    {'name': 'the exact values leave out the discount', 'caught_by': 'test_printed_values_match_the_exact_ones',
     'find': 'np.eye(n_states) - gamma * P_pi', 'replace': 'np.eye(n_states) - gamma ** 2 * P_pi'},
    {'name': 'the model is put back on the real state at every step', 'caught_by': 'test_model_error_growth',
     'find': 'model = K * model + delta', 'replace': 'model = real + delta'},
    {'name': 'the bound starts at K instead of 1', 'caught_by': 'test_error_bound',
     'find': 'K ** np.arange(n_steps)', 'replace': 'K ** np.arange(1, n_steps + 1)'},
    {'name': 'every curve is drawn for the same system', 'caught_by': 'test_chart_shows_errors_and_bounds',
     'find': 'ax.plot(steps, error, ', 'replace': 'ax.plot(steps, delta * steps, '},
]
