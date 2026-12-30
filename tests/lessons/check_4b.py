"""Known answers for Lesson 4B. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np

near = np.testing.assert_allclose


class TinyEnv:
    """Plays episodes from a table {(state, action): (next state, reward, terminated, truncated)}."""

    def __init__(self, table, starts=(0,)):
        self.table, self.starts, self.episodes = table, starts, 0

    def reset(self, **_):
        self.state = self.starts[self.episodes % len(self.starts)]
        self.episodes += 1
        return self.state, {}

    def step(self, action):
        self.state, reward, terminated, truncated = self.table[self.state, int(action)]
        return self.state, reward, terminated, truncated, {}


def risky_next_step():
    """Every action in state 0 leads to state 1. There, any action ends the episode: action 0 costs 1, the others 9."""
    table = {(0, a): (1, 0, False, False) for a in range(4)}
    table.update({(1, a): (2, -1 if a == 0 else -9, True, False) for a in range(4)})
    return TinyEnv(table)


# With epsilon = 0.5, the policy in state 1 takes action 0 5/8 of the time, so an exploring policy expects
# -5/8 - 9 * 3/8 = -4 there. With gamma = 0.5 that is worth -2 from state 0. A policy that never explores again
# expects -1 in state 1, worth -0.5 from state 0.
def value_of_state_0(learn, alpha, episodes):
    np.random.seed(0)
    _, Q = learn(risky_next_step(), episodes=episodes, alpha=alpha, gamma=0.5, epsilon=0.5)
    return np.mean([Q[0][a] for a in range(4)])


def test_sarsa_values_include_exploration(lesson):
    # Sampled next actions leave noise of less than 0.1 in this average
    near(value_of_state_0(lesson.sarsa, 0.01, 6000), -2.0, atol=0.4)


def test_expected_sarsa_averages_over_the_policy(lesson):
    near(value_of_state_0(lesson.expected_sarsa, 0.1, 6000), -2.0, atol=1e-3)


def test_q_learning_values_leave_exploration_out(lesson):
    near(value_of_state_0(lesson.qlearning, 0.1, 6000), -0.5, atol=1e-6)


def test_td_zero_keeps_the_bootstrap_at_a_time_limit(lesson):
    # State 1 ends the episode with reward 10, so V(1) = 10. State 0 pays 1 and moves to state 1, where a time limit
    # cuts the episode off. The future is still worth V(1), so V(0) = 1 + 0.9 * 10 = 10, not 1.
    env = TinyEnv({(0, 0): (1, 1, False, True), (1, 0): (2, 10, True, False)}, starts=(0, 1))
    V = lesson.td_zero_prediction(env, lambda obs: 0, n_episodes=2000, alpha=0.1, gamma=0.9)
    near([V[1], V[0]], [10, 10], atol=1e-6)


def test_control_keeps_the_bootstrap_at_a_time_limit(lesson):
    # The same two states, where all four actions do the same thing, so every action is worth 10 in both
    table = {(0, a): (1, 1, False, True) for a in range(4)}
    table.update({(1, a): (2, 10, True, False) for a in range(4)})
    for learn in (lesson.sarsa, lesson.expected_sarsa, lesson.qlearning):
        np.random.seed(0)
        _, Q = learn(TinyEnv(table, starts=(0, 1)), episodes=4000, alpha=0.1, gamma=0.9, epsilon=1.0)
        near([[Q[s][a] for a in range(4)] for s in (0, 1)], np.full((2, 4), 10.0), atol=1e-6, err_msg=learn.__name__)


def test_exact_values(lesson):
    # Never exploring, the shortest route costs 1 a step for 13 steps: -(1 - 0.9^13) / 0.1. One step from the goal is -1.
    V = lesson.exact_policy_values(lesson.env, lesson.Q_ql, epsilon=0.0)
    near([V[36], V[35]], [-(1 - 0.9 ** 13) / 0.1, -1.0], rtol=1e-9)
    # While exploring, V must be the average of its own one-step targets, worked out here for state 35: 92.5% down to
    # the goal, 2.5% each for up to 23, right against the wall, and left to 34
    V = lesson.exact_policy_values(lesson.env, lesson.Q_ql, epsilon=0.1)
    near(V[35], -1 + 0.9 * 0.025 * (V[23] + V[35] + V[34]), rtol=1e-9)
    # State 36: 92.5% up to 24. Left and down stay at 36, but only right falls in the cliff, for 100
    near(V[36], 0.975 * -1 + 0.025 * -100 + 0.9 * (0.925 * V[24] + 0.075 * V[36]), rtol=1e-9)


def test_td_zero_is_close_to_the_exact_values(lesson):
    # The printed table: small steps and more data leave a smaller error along the route
    route = [36, *range(24, 36)]
    error = lambda V: np.sqrt(np.mean([(V[s] - lesson.V_exact[s]) ** 2 for s in route]))
    assert error(lesson.V_small_step) < 3 and error(lesson.V_small_step) < error(lesson.V_td0)


def test_what_each_method_learned(lesson):
    routes = [lesson.greedy_route(lesson.env, Q) for _, Q in lesson.runs_ql]
    assert all(total == -13 and states == [36, *range(24, 36), 47] for total, states in routes), \
        'Q-learning should find the shortest route, along the edge of the cliff'
    assert lesson.rewards_sarsa[:, -50:].mean() > lesson.rewards_ql[:, -50:].mean() + 10, \
        'Sarsa should collect more reward while exploring'
    assert lesson.heights['Q-learning'] == 1 and min(lesson.heights['Sarsa'], lesson.heights['Expected Sarsa']) > 1.5, \
        'the Sarsa routes should keep away from the edge'


def test_step_size_chart_shows_the_start_state(lesson):
    # The last chart drawn
    lines = lesson.ax.get_lines()
    assert len(lines) >= 4, 'the chart has no data on it'
    assert lesson.START == lesson.env.reset()[0], 'the chart measures a state that is not the start'
    last = [line.get_ydata()[-1] for line in lines]
    assert min(last) < 1e-6, 'no step size reaches the exact value of the start state'
    assert lines[-1].get_ydata()[1] < lines[0].get_ydata()[1], 'in this noise-free problem larger steps learn faster'


# Planted one at a time by `check_lessons.py 4b --prove`; the named test must catch each
FAULTS = [
    {'name': 'Sarsa bootstraps from the best action', 'caught_by': 'test_sarsa_values_include_exploration',
     'find': 'Q[obs_next][action_next]', 'replace': 'max(Q[obs_next][a] for a in range(4))'},
    {'name': 'Expected Sarsa forgets that random actions can be the best one',
     'caught_by': 'test_expected_sarsa_averages_over_the_policy',
     'find': '(1 - epsilon) * max(q_next) + (epsilon / n_actions) * sum(q_next)',
     'replace': '(1 - epsilon) * max(q_next) + epsilon * (sum(q_next) - max(q_next)) / (n_actions - 1)'},
    {'name': 'Q-learning bootstraps from the average action', 'caught_by': 'test_q_learning_values_leave_exploration_out',
     'find': "            obs_next, reward, terminated, truncated, _ = env.step(action)\n            done = terminated or truncated\n            episode_reward += reward\n\n            next_value = 0.0 if terminated else max(Q[obs_next][a] for a in range(4))",
     'replace': "            obs_next, reward, terminated, truncated, _ = env.step(action)\n            done = terminated or truncated\n            episode_reward += reward\n\n            next_value = 0.0 if terminated else np.mean([Q[obs_next][a] for a in range(4)])"},
    {'name': 'Sarsa leaves out the discount', 'caught_by': 'test_sarsa_values_include_exploration',
     'find': 'Q[obs_next][action_next]\n            td_error = reward + gamma * next_value',
     'replace': 'Q[obs_next][action_next]\n            td_error = reward + next_value'},
    {'name': 'Q-learning leaves out the discount', 'caught_by': 'test_q_learning_values_leave_exploration_out',
     'find': 'max(Q[obs_next][a] for a in range(4))\n            td_error = reward + gamma * next_value',
     'replace': 'max(Q[obs_next][a] for a in range(4))\n            td_error = reward + next_value'},
    {'name': 'Sarsa treats a time limit as the end', 'caught_by': 'test_control_keeps_the_bootstrap_at_a_time_limit',
     'find': '0.0 if terminated else Q[obs_next][action_next]', 'replace': '0.0 if done else Q[obs_next][action_next]'},
    {'name': 'Expected Sarsa treats a time limit as the end', 'caught_by': 'test_control_keeps_the_bootstrap_at_a_time_limit',
     'find': '0.0 if terminated else expected_q', 'replace': '0.0 if done else expected_q'},
    {'name': 'Q-learning treats a time limit as the end', 'caught_by': 'test_control_keeps_the_bootstrap_at_a_time_limit',
     'find': 'next_value = 0.0 if terminated else max(Q[obs_next][a] for a in range(4))\n            td_error',
     'replace': 'next_value = 0.0 if done else max(Q[obs_next][a] for a in range(4))\n            td_error'},
    {'name': 'a time limit is treated as the end', 'caught_by': 'test_td_zero_keeps_the_bootstrap_at_a_time_limit',
     'find': 'v_next = 0.0 if terminated else V[obs_next]', 'replace': 'v_next = 0.0 if done else V[obs_next]'},
    {'name': 'the exact values leave out the random actions', 'caught_by': 'test_exact_values',
     'find': 'probs = np.full(4, epsilon / 4)', 'replace': 'probs = np.zeros(4)'},
    {'name': 'TD(0) is compared at the wrong discount', 'caught_by': 'test_td_zero_is_close_to_the_exact_values',
     'find': 'V_small_step = td_zero_prediction(env, policy, n_episodes=5000, alpha=0.01)',
     'replace': 'V_small_step = td_zero_prediction(env, policy, n_episodes=5000, alpha=0.01, gamma=0.5)'},
    {'name': 'the two algorithms are swapped', 'caught_by': 'test_what_each_method_learned',
     'find': 'runs_ql = [qlearning(env) for _ in range(N_RUNS)]', 'replace': 'runs_ql = [sarsa(env) for _ in range(N_RUNS)]'},
    {'name': 'the chart measures the top-left corner', 'caught_by': 'test_step_size_chart_shows_the_start_state',
     'find': 'START = 36', 'replace': 'START = 0'},
]
