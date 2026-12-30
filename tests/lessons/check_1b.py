"""Known answers for Lesson 1B. `lesson` holds everything the finished notebook defined. The numbers are worked by hand, or
solved exactly here from Gymnasium's own transition table."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

near = np.testing.assert_allclose


def values(V, n):
    return [V[s] for s in range(n)]


# Two states, gamma 0.9. In state 0, staying pays 1, which is worth 1 / (1 - 0.9) = 10. In state 1, staying pays 0.5,
# worth 5, and moving to state 0 pays nothing now but is worth 0.9 * 10 = 9. So V* = (10, 9): stay in 0, move from 1.
P_TWO = {0: {0: {0: 1.0}, 1: {1: 1.0}}, 1: {0: {1: 1.0}, 1: {0: 1.0}}}
R_TWO = {0: {0: {0: 1.0}, 1: {1: 0.0}}, 1: {0: {1: 0.5}, 1: {0: 0.0}}}


class FrozenLake:
    """The slippery 4x4 map as matrices, read from Gymnasium and solved without the notebook's code."""

    def __init__(self):
        table = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=True).unwrapped.P
        self.P, self.r = np.zeros((16, 4, 16)), np.zeros((16, 4))
        for s in set(range(16)) - {5, 7, 11, 12, 15}:       # holes and goal: the episode is over
            for a in range(4):
                for prob, next_s, reward, _ in table[s][a]:
                    self.P[s, a, next_s] += prob
                    self.r[s, a] += prob * reward

    def probs(self, policy):
        return np.array([[policy[s].get(a, 0) if isinstance(policy[s], dict) else float(policy[s] == a)
                          for a in range(4)] for s in range(16)])

    def value(self, policy, gamma):
        pi = self.probs(policy)
        return np.linalg.solve(np.eye(16) - gamma * np.einsum('sa,sat->st', pi, self.P), (pi * self.r).sum(1))

    def success(self, policy, steps):
        pi, V = self.probs(policy), np.zeros(16)
        for _ in range(steps):
            V = (pi * (self.r + self.P @ V)).sum(1)
        return V[0]

    def optimal(self, gamma, r=None):
        V = np.zeros(16)
        for _ in range(5000):
            V = ((self.r if r is None else r) + gamma * self.P @ V).max(1)
        return V


def table_env(table):
    return SimpleNamespace(unwrapped=SimpleNamespace(P=table), observation_space=SimpleNamespace(n=len(table)),
                           action_space=SimpleNamespace(n=len(table[0])))


def test_how_the_ice_slips(lesson):
    # From state 14, left of the goal, "right" reaches the goal, slips up to 10, or slips down into the wall: 1/3 each.
    # It never goes back to 13.
    assert set(lesson.P[14][2]) == {10, 14, 15}
    near([lesson.P[14][2][s] for s in (10, 14, 15)], [1 / 3] * 3)
    near([lesson.R[14][2][s] for s in (10, 14, 15)], [0, 0, 1])


def test_nothing_follows_a_terminal_state(lesson):
    # The cliff walk: 13 steps at -1, then it is over. Gymnasium's table lets the walk go on from the goal for ever.
    P, R, _ = lesson.extract_mdp_from_env(gym.make('CliffWalking-v1'))
    V, _, _, _ = lesson.value_iteration(P, R, 0.99, 48, 4, max_iterations=5000)
    near(V[36], -(1 - 0.99 ** 13) / 0.01, atol=1e-3)


def test_rewards_for_the_same_next_state_are_averaged(lesson):
    # Half the time the move pays 0 and half the time 4, always ending in state 1: 2 on average
    P, R, _ = lesson.extract_mdp_from_env(table_env({0: {0: [(0.5, 1, 4, True), (0.5, 1, 0, True)]}, 1: {0: [(1.0, 1, 0, True)]}}))
    near([P[0][0][1], R[0][0][1]], [1, 2])


def test_policy_evaluation_averages_over_random_actions(lesson):
    # Stop and earn 1, or wait and earn nothing, half the time each: V = 0.5 * 1 + 0.5 * 0.5 V, so V = 2/3
    P, R = {0: {0: {1: 1.0}, 1: {0: 1.0}}, 1: {0: {1: 1.0}, 1: {1: 1.0}}}, {0: {0: {1: 1.0}, 1: {0: 0.0}}, 1: {0: {1: 0.0}, 1: {1: 0.0}}}
    V, _, _ = lesson.policy_evaluation(P, R, 0.5, {0: {0: 0.5, 1: 0.5}, 1: 0}, epsilon=1e-12)
    near(V[0], 2 / 3)
    near(values(lesson.V_random, 16), FrozenLake().value({s: {a: 0.25 for a in range(4)} for s in range(16)}, 0.99), atol=1e-4)


def test_policy_iteration_stops_at_the_optimum(lesson):
    for seed in range(20):
        np.random.seed(seed)
        policy, V, iterations, *rest = lesson.policy_iteration(P_TWO, R_TWO, 0.9, 2, 2)
        near(values(V, 2), [10, 9], atol=1e-4)
        assert policy == {0: 0, 1: 1} and rest[-1] and iterations <= 4, f'seed {seed}: {policy}, {iterations} iterations'


def test_policy_iteration_is_optimal_on_frozenlake(lesson):
    lake = FrozenLake()
    for gamma in (0.5, 0.7, 0.9):
        for seed in range(5):
            np.random.seed(seed)
            policy, *_ = lesson.policy_iteration(lesson.P, lesson.R, gamma, 16, 4)
            near(lake.value(policy, gamma), lake.optimal(gamma), atol=1e-9, err_msg=f'gamma {gamma}, seed {seed}')


def test_equally_good_actions_do_not_swap_for_ever(lesson):
    # Every move pays 1, so every policy is worth 10 and is already the best: the first look must be the last
    lead_to = {0: (0, 0), 1: (0, 0), 2: (1, 2)}
    P = {s: {a: {next_s: 1.0} for a, next_s in enumerate(ends)} for s, ends in lead_to.items()}
    policy, V, iterations, *rest = lesson.policy_iteration(P, P, 0.9, 3, 2)
    near(values(V, 3), [10] * 3, atol=1e-4)
    assert rest[-1] and iterations == 1, f'{iterations} iterations, converged: {rest[-1]}'


def test_policy_iteration_admits_when_it_was_cut_off(lesson):
    # Start both states on "move", worth 0. One improvement step picks "stay" in both, which is not optimal in state 1
    # and is worth (10, 5). The cap then stops it: no convergence, and V must belong to the policy returned.
    choice = np.random.choice
    np.random.choice = lambda options: 1
    try:
        policy, V, _, _, converged = lesson.policy_iteration(P_TWO, R_TWO, 0.9, 2, 2, max_iterations=1)
    finally:
        np.random.choice = choice
    assert policy == {0: 0, 1: 0} and not converged, f'{policy}, converged: {converged}'
    near(values(V, 2), [10, 5], atol=1e-4)


def test_value_iteration(lesson):
    V, policy, _, _ = lesson.value_iteration(P_TWO, R_TWO, 0.9, 2, 2)
    near(values(V, 2), [10, 9], atol=1e-4)
    assert policy == {0: 0, 1: 1}
    # Take 2 from every reward, and every value falls by 2 / (1 - 0.9) = 20. The best actions stay the same.
    R_less = {s: {a: {next_s: r - 2 for next_s, r in ends.items()} for a, ends in R_TWO[s].items()} for s in R_TWO}
    V, policy, _, _ = lesson.value_iteration(P_TWO, R_less, 0.9, 2, 2)
    near(values(V, 2), [-10, -11], atol=1e-4)
    assert policy == {0: 0, 1: 1}


def test_the_work_is_counted_correctly(lesson):
    # Two rounds with 10 and 5 evaluation sweeps: 15 * 16 backups, and two improvement steps of 16 * 4 each.
    # Ten value iteration sweeps and the final policy extraction: 11 * 16 * 4.
    assert lesson.policy_iteration_backups([(10, 1), (5, 2)]) == 368 and lesson.value_iteration_backups(10) == 704
    # Cut off after round 2, it evaluates the last policy once more, with no improvement step: 5 * 16 more
    assert lesson.policy_iteration_backups([(10, 1), (5, 2), (5, 2)]) == 448


def test_an_action_that_does_not_exist_is_never_chosen(lesson):
    # Only action 1 exists, and it costs 1 a step: -1 / (1 - 0.9) = -10
    P, R = {0: {1: {0: 1.0}}}, {0: {1: {0: -1.0}}}
    V, policy, _, _ = lesson.value_iteration(P, R, 0.9, 1, 2)
    near(V[0], -10, atol=1e-4)
    assert policy[0] == 1
    policy, V, _, _, converged = lesson.policy_iteration(P, R, 0.9, 1, 2)
    near(V[0], -10, atol=1e-4)
    assert policy[0] == 1 and converged


def test_a_limited_number_of_steps(lesson):
    # On firm ice the goal is 6 moves away: impossible in 5, certain in 6, and then discounted 5 times
    args = lesson.P_noslip, lesson.R_noslip
    near([lesson.finite_horizon_value(*args, 1.0, lesson.policy_noslip, steps) for steps in (5, 6, 100)], [0, 1, 1])
    near(lesson.finite_horizon_value(*args, 0.99, lesson.policy_noslip, 6), 0.99 ** 5)


def test_answers_for_frozenlake(lesson):
    lake = FrozenLake()
    best = lake.optimal(0.99)
    for V, policy in ((lesson.V_vi, lesson.policy_vi), (lesson.V_pi, lesson.policy_pi)):
        near(values(V, 16), best, atol=1e-4)
        near(lake.value(policy, 0.99), best, atol=1e-6)
    near(lesson.exact_success['Value Iteration Policy'], lake.success(lesson.policy_vi, 100))
    near(lesson.exact_success['Uniform Random Policy (baseline)'], lake.success(lesson.uniform_policy, 100))
    # Without discounting, V is the chance of ever reaching the goal: 14/17 on this map
    near(lesson.V_start[1.0], 14 / 17, atol=1e-6)
    # At gamma = 1, "up" ties for the best in the start state, yet the agent then never leaves the top row
    near([lesson.q_one[3], lesson.stuck_prob], [14 / 17, 0], atol=1e-6)


def test_the_map_shows_the_policy(lesson):
    arrows = dict(enumerate('←↓→↑'))
    for figure, policy in ((lesson.fig1, lesson.policy_pi), (lesson.fig2, lesson.policy_vi)):
        shown = [t.get_text() for t in figure.axes[0].texts]
        assert shown == [{5: 'H', 7: 'H', 11: 'H', 12: 'H', 15: 'G'}.get(s, arrows[policy[s]]) for s in range(16)], shown


def test_episodes_are_scored_and_cut_off_correctly(lesson):
    class Corridor:
        """Pays 1 on the third step and ends there. After `limit` steps it is cut off."""
        def __init__(self, limit):
            self.limit = limit

        def reset(self, seed=None):
            self.t = 0
            return 0, {}

        def step(self, action):
            self.t += 1
            return 0, float(self.t == 3), self.t == 3, self.t == self.limit, {}

    near(lesson.evaluate_policy_empirically({0: 0}, Corridor(9), n_episodes=2, gamma=0.5), [1, 1, 0.25])
    near(lesson.evaluate_policy_empirically({0: 0}, Corridor(2), n_episodes=2, gamma=0.5), [0, 0, 0])


def test_sampled_episodes_agree_with_the_exact_rate(lesson):
    # 74% succeed. With 500 episodes the standard error is 2%, so allow four of them.
    lake = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=True)
    near(lesson.evaluate_policy_empirically(lesson.policy_vi, lake, n_episodes=500)[0],
         FrozenLake().success(lesson.policy_vi, 100), atol=0.08)


def test_random_policies_draw_their_actions(lesson):
    # One step, and only action 1 pays. Chosen a quarter of the time, it pays in 25% of episodes, give or take 1%
    env = SimpleNamespace(reset=lambda seed=None: (0, {}), step=lambda action: (0, float(action == 1), True, False, {}))
    near(lesson.evaluate_policy_empirically({0: {0: 0.75, 1: 0.25}}, env, n_episodes=2000)[0], 0.25, atol=0.04)


def test_dqn_agents_are_scored_exactly(lesson):
    lake = FrozenLake()
    assert len(lesson.dqn_policies) >= 5, 'one or two training runs say little'
    near(lesson.dqn_scores, [(lake.value(p, 0.99)[0], lake.success(p, 100)) for p in lesson.dqn_policies], atol=1e-4)
    near(lesson.dqn_se, lesson.dqn_scores.std(axis=0, ddof=1) / np.sqrt(len(lesson.dqn_scores)))
    assert lesson.dqn_scores[:, 0].max() < lesson.dp_return + 1e-4, 'nothing can beat the optimal expected return'


def test_the_time_limit_does_not_change_the_reward(lesson):
    grid = lesson.GridWorld()
    grid.reset()
    steps = [grid.step(0)[1:4] for _ in range(20)]           # 20 moves up, into the wall
    near([reward for reward, _, _ in steps], [-0.01] * 20)
    assert [truncated for _, _, truncated in steps] == [False] * 19 + [True] and not any(done for _, done, _ in steps)
    grid.reset()
    last = [grid.step(a) for a in (1, 1, 1, 3, 3, 3)][-1]    # the shortest way to the goal
    assert last[0] == 15 and last[1] == 1 and last[2] and not last[3]


def test_q_learning_finds_the_shortest_way(lesson):
    near(lesson.ar_ql, 5 * -0.01 + 1)
    near(lesson.Q[0].max(), sum(-0.01 * 0.99 ** k for k in range(5)) + 0.99 ** 5, atol=0.01)


def test_q_learning_looks_past_a_time_limit(lesson):
    # One state that pays 1 for ever, cut off after every step: worth 1 / (1 - 0.5) = 2, not 1. If the episode really
    # ends after the step, it is worth 1.
    for ends, worth in ((False, 2), (True, 1)):
        env = SimpleNamespace(observation_space=gym.spaces.Discrete(1), action_space=gym.spaces.Discrete(1),
                              reset=lambda seed=None: (0, {}), step=lambda action: (0, 1.0, ends, not ends, {}))
        near(lesson.q_learning(env, 1000, gamma=0.5)[0], [[worth]], atol=1e-6)


def test_firm_ice_matches_the_map(lesson):
    # Moves to the goal, counted by hand on the map SFFF / FHFH / FFFH / HFFG
    moves = np.array([[6, 5, 4, 5], [5, 0, 3, 0], [4, 3, 2, 0], [0, 2, 1, 0]])
    by_hand = np.where(moves > 0, 0.99 ** (moves - 1.0), 0)
    near(np.reshape(values(lesson.V_noslip, 16), (4, 4)), by_hand, atol=1e-6)
    near(lesson.V_from_map, by_hand)


def test_changing_the_rewards(lesson):
    lake = FrozenLake()
    free, dearer_goal = lesson.rewards_tested[1, 0], lesson.rewards_tested[10, 0]
    costly, costly_dearer = lesson.rewards_tested[1, 0.04], lesson.rewards_tested[10, 0.04]
    all_times_ten = lesson.rewards_tested[10, 0.4]
    near([dearer_goal[0], all_times_ten[0]], [10 * free[0], 10 * costly[0]], atol=1e-6)
    open_states = lake.P.sum(2) > 0
    near([costly[0], costly_dearer[0]], [lake.optimal(0.99, g * lake.r - 0.04 * open_states)[0] for g in (1, 10)], atol=1e-6)
    assert free[1] == dearer_goal[1] and costly[1] == all_times_ten[1], 'scaling every reward must not change the best actions'
    assert costly[1] != costly_dearer[1], 'with a cost for moving, raising only the goal reward does change them'
    # The careful policy, 0 3 3 3 / 0 . 0 . / 3 1 0 . / . 2 1 ., takes 828/17 moves on average
    pi, step = lake.probs([0, 3, 3, 3, 0, 0, 0, 0, 3, 1, 0, 0, 0, 2, 1, 0]), 1.0 * open_states.any(1)
    moves = np.linalg.solve(np.eye(16) - np.einsum('sa,sat->st', pi, lake.P), step)[0]
    near([moves, costly_dearer[2]], [828 / 17] * 2, atol=1e-6)


# Planted one at a time by `check_lessons.py 1b --prove`; the named test must catch each
FAULTS = [
    {'name': 'the ice does not slip', 'caught_by': 'test_how_the_ice_slips',
     'find': "env = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=True)\n\nprint",
     'replace': "env = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=False)\n\nprint"},
    {'name': 'the ends of episodes are ignored', 'caught_by': 'test_nothing_follows_a_terminal_state',
     'find': 'terminal_states.add(next_s)', 'replace': 'pass'},
    {'name': 'the last reward listed wins', 'caught_by': 'test_rewards_for_the_same_next_state_are_averaged',
     'find': 'R[s][a][next_s] += prob * reward', 'replace': 'R[s][a][next_s] = prob * reward'},
    {'name': 'evaluation takes the best action, not the average', 'caught_by': 'test_policy_evaluation_averages_over_random_actions',
     'find': 'v_new = sum(pi_a * action_value(P, R, gamma, V, s, a)\n                        for a, pi_a in action_probs(policy, s).items())',
     'replace': 'v_new = max(action_value(P, R, gamma, V, s, a) for a in action_probs(policy, s))'},
    {'name': 'policy improvement compares with action 0, not with the old action', 'caught_by': 'test_policy_iteration_stops_at_the_optimum',
     'find': 'old_action = old_policy[s]', 'replace': 'old_action = 0'},
    {'name': 'ties are judged more finely than the values are known', 'caught_by': 'test_equally_good_actions_do_not_swap_for_ever',
     'find': 'tie_tolerance = 2 * gamma**2 * epsilon / (1 - gamma) if gamma < 1 else epsilon', 'replace': 'tie_tolerance = 1e-8'},
    {'name': 'policy iteration claims to converge at its cap', 'caught_by': 'test_policy_iteration_admits_when_it_was_cut_off',
     'find': 'return policy, V, max_iterations, eval_history, False', 'replace': 'return policy, V, max_iterations, eval_history, True'},
    {'name': 'policy iteration ignores gains that are far from small', 'caught_by': 'test_policy_iteration_is_optimal_on_frozenlake',
     'find': 'tie_tolerance = 2 * gamma**2 * epsilon / (1 - gamma) if gamma < 1 else epsilon', 'replace': 'tie_tolerance = 0.01'},
    {'name': 'value iteration never goes below 0', 'caught_by': 'test_value_iteration',
     'find': 'v_new = max(action_value(P, R, gamma, V, s, a) for a in range(n_actions))',
     'replace': 'v_new = max(0.0, *(action_value(P, R, gamma, V, s, a) for a in range(n_actions)))'},
    {'name': 'the improvement steps are not counted as work', 'caught_by': 'test_the_work_is_counted_correctly',
     'find': 'improvement_steps = eval_history[-1][1]', 'replace': 'improvement_steps = 0'},
    {'name': 'the arrows for down and right are swapped', 'caught_by': 'test_the_map_shows_the_policy',
     'find': "['←', '↓', '→', '↑']", 'replace': "['←', '→', '↓', '↑']"},
    {'name': 'a missing action is treated as worth 0', 'caught_by': 'test_an_action_that_does_not_exist_is_never_chosen',
     'find': 'return -np.inf', 'replace': 'return 0.0'},
    {'name': 'the limited horizon runs one step too long', 'caught_by': 'test_a_limited_number_of_steps',
     'find': 'for _ in range(horizon):', 'replace': 'for _ in range(horizon + 1):'},
    {'name': 'planning uses another discount', 'caught_by': 'test_answers_for_frozenlake',
     'find': 'V_vi, policy_vi, vi_iters, vi_history = value_iteration(P, R, gamma, 16, 4)',
     'replace': 'V_vi, policy_vi, vi_iters, vi_history = value_iteration(P, R, 0.9, 16, 4)'},
    {'name': 'the first reward is discounted', 'caught_by': 'test_episodes_are_scored_and_cut_off_correctly',
     'find': 'discount = 1.0', 'replace': 'discount = gamma'},
    {'name': 'every episode is the same one', 'caught_by': 'test_sampled_episodes_agree_with_the_exact_rate',
     'find': 'env.reset(seed=seed + episode)\n        episode_reward = 0', 'replace': 'env.reset(seed=seed)\n        episode_reward = 0'},
    {'name': 'random policies always take their likeliest action', 'caught_by': 'test_random_policies_draw_their_actions',
     'find': 'action = int(rng.choice(list(probs), p=list(probs.values())))', 'replace': 'action = int(max(probs, key=probs.get))'},
    {'name': 'DQN is scored without the discount', 'caught_by': 'test_dqn_agents_are_scored_exactly',
     'find': 'return (policy_evaluation(P, R, gamma, policy)[0][0],', 'replace': 'return (policy_evaluation(P, R, 1.0, policy)[0][0],'},
    {'name': 'running out of time is punished', 'caught_by': 'test_the_time_limit_does_not_change_the_reward',
     'find': 'reward = 1.0 if terminated else -0.01', 'replace': 'reward = 1.0 if terminated else -0.1 if truncated else -0.01'},
    {'name': 'Q-learning leaves out the discount', 'caught_by': 'test_q_learning_finds_the_shortest_way',
     'find': 'reward + gamma * best_next', 'replace': 'reward + best_next'},
    {'name': 'Q-learning treats a time limit as an ending', 'caught_by': 'test_q_learning_looks_past_a_time_limit',
     'find': 'best_next = 0.0 if terminated else', 'replace': 'best_next = 0.0 if terminated or truncated else'},
    # A whole move is caught by the notebook's own check already
    {'name': 'the shortest-path values are off by a hundredth of a move', 'caught_by': 'test_firm_ice_matches_the_map',
     'find': 'V_from_map[row, col] = gamma ** (d - 1)', 'replace': 'V_from_map[row, col] = gamma ** (d - 1 + 1e-2)'},
    {'name': 'the cost of a move is forgotten', 'caught_by': 'test_changing_the_rewards',
     'find': '(move_cost if s in non_terminal else 0.0)', 'replace': '0.0'},
    {'name': 'the average number of moves is cut off at 50', 'caught_by': 'test_changing_the_rewards',
     'find': '1.0, policy_new, 5000)', 'replace': '1.0, policy_new, 50)'},
]
