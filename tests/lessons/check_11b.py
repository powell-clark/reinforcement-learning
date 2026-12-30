"""Known answers for Lesson 11B. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import contextlib

import gymnasium as gym
import numpy as np

near = np.testing.assert_allclose
LIMIT = 12 * 2 * np.pi / 360        # the pole has fallen beyond this angle, 0.2094 radians


# ---------------------------------------------------------------- the forward model and MPC

def test_transitions_are_real_ones(lesson):
    # In CartPole a position moves by 0.02 times its speed. The first state after a reset would not fit.
    before = np.array([t[0] for t in lesson.transitions])
    after = np.array([t[2] for t in lesson.transitions])
    assert len(before) == 4000
    near(after[:, [0, 2]], before[:, [0, 2]] + 0.02 * before[:, [1, 3]], atol=1e-5)


def test_equations_are_those_of_the_environment(lesson):
    env = gym.make('CartPole-v1').unwrapped
    env.reset(seed=0)
    states = np.random.default_rng(0).uniform([-2, -2, -0.2, -2], [2, 2, 0.2, 2], size=(50, 4))
    for action in (0, 1):
        predicted, _ = lesson.CartPoleEquations().predict(states, [action] * 50)
        for state, answer in zip(states, predicted):
            env.state = state
            env.step(action)
            near(answer, env.state, atol=1e-12)


def test_each_model_learned_the_dynamics(lesson):
    # The speeds change by 0.2 or more in a step, so predicting "no change" would miss by more than that
    states = np.array([t[0] for t in lesson.transitions])
    actions = np.array([t[1] for t in lesson.transitions])
    truth, _ = lesson.CartPoleEquations().predict(states, actions)
    assert len(lesson.forward_models) == 5
    for model in lesson.forward_models:
        predicted, _ = model.predict(states, actions)
        gap = np.linalg.norm(predicted - truth, axis=1).mean()
        assert gap < 0.02, f'the mean one-step error is {gap:.3f}'


class Tilt:
    """Action 1 tilts the pole by 0.04, action 0 by -0.04. Its reward is wrong on purpose. Takes one state or many."""

    def predict(self, states, actions):
        states, actions = np.array(states, dtype=float), np.asarray(actions)
        states[..., 2] += np.where(actions == 1, 0.04, -0.04)
        return states, np.where(actions == 1, 2.0, 1.0)


def test_plan_scores(lesson):
    # From 0.15, with gamma = 0.5. Tilting twice gives 0.19, then 0.23: fallen, after two steps, so 1 + 0.5. Coming back
    # to 0.19 after the fall earns nothing. The other two stay up for all four steps, 1 + 0.5 + 0.25 + 0.125.
    plans = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0], [0, 1, 1, 1]])
    near(lesson.rollout_returns(Tilt(), np.array([0, 0, 0.15, 0]), plans, gamma=0.5), [1.5, 1.5, 1.875, 1.875])


class Drift:
    """Action 1 moves the cart by 0.5, action 0 by -0.5."""

    def predict(self, states, actions):
        states = np.array(states, dtype=float)
        states[:, 0] += np.where(np.asarray(actions) == 1, 0.5, -0.5)
        return states, np.ones(len(states))


def test_plans_end_at_the_edge_of_the_track(lesson):
    # From 1.5 the cart reaches 2.0, then 2.5, which is beyond 2.4: two steps, 1 + 0.5. The same on the other side
    for side, plan in ((1.5, [1, 1, 1]), (-1.5, [0, 0, 0])):
        near(lesson.rollout_returns(Drift(), np.array([side, 0, 0, 0]), np.array([plan]), gamma=0.5), [1.5])


def test_mpc_avoids_the_fall(lesson):
    # From 0.19, action 1 ends the episode at once
    np.random.seed(0)
    picked = [lesson.mpc_action(Tilt(), np.array([0, 0, 0.19, 0]), 2, horizon=4, n_candidates=32) for _ in range(50)]
    assert picked == [0] * 50, f'it tips the pole over in {sum(picked)} of 50 plans'


def test_errors_in_the_learned_reward_decide_nothing(lesson):
    # From upright, no plan of four steps can fall (4 * 0.04 = 0.16), so all are equally good and either action may come
    # first. The model's wrong reward says that action 1 pays double. 100 of 200, give or take 7.
    np.random.seed(0)
    ones = sum(lesson.mpc_action(Tilt(), np.zeros(4), 2, horizon=4, n_candidates=32) for _ in range(200))
    assert 65 < ones < 135, f'action 1 comes first in {ones} of 200 plans that are equally good'


def test_evaluation_counts_steps(lesson):
    # Always pushing right: count the steps with the equations of motion, written out once more
    expected = []
    for seed in lesson.EVAL_SEEDS:
        x, v, angle, spin = gym.make('CartPole-v1').reset(seed=seed)[0].astype(float)
        steps = 0
        while abs(angle) <= LIMIT and abs(x) <= 2.4:
            temp = (10 + 0.05 * spin ** 2 * np.sin(angle)) / 1.1
            turn = (9.8 * np.sin(angle) - np.cos(angle) * temp) / (0.5 * (4 / 3 - 0.1 * np.cos(angle) ** 2 / 1.1))
            x, v, angle, spin = (x + 0.02 * v, v + 0.02 * (temp - 0.05 * turn * np.cos(angle) / 1.1),
                                 angle + 0.02 * spin, spin + 0.02 * turn)
            steps += 1
        expected.append(steps)
    assert lesson.evaluate_policy(lambda state: 1) == expected
    # Pushing towards the side the pole is falling to keeps it up well past 30 steps
    assert lesson.evaluate_policy(lambda state: int(state[2] + state[3] > 0), max_steps=30) == [30] * 10


def test_printed_planner_scores(lesson):
    # Averages over five models or repeats and ten episodes, with wide margins. The cut-off is at 200
    for horizon in (8, 15, 30):
        fitted, true = np.mean(lesson.mpc_scores[horizon]), np.mean(lesson.true_scores[horizon])
        assert 2 * np.mean(lesson.random_returns) < fitted < true - 15 <= 185, f'{horizon} steps: {fitted:.0f} and {true:.0f}'
    assert np.mean(lesson.mcts_returns) > 180
    # What the last takeaway says
    short, middle, long = (np.mean(lesson.mpc_scores[horizon]) for horizon in (8, 15, 30))
    assert middle > short + 10 and long < middle + 10, f'8, 15 and 30 steps give {short:.0f}, {middle:.0f}, {long:.0f}'


def test_printed_dqn_scores(lesson):
    # Three training runs, scored four times each. Single runs vary a lot, so only their average is judged
    assert lesson.dqn_curves.shape == (3, 4)
    assert 80 < lesson.dqn_curves.mean() <= 200


# ---------------------------------------------------------------- Dyna-Q

def test_q_update(lesson):
    # Halfway from 0 to -1 + 0.5 * 4 = 1
    agent = lesson.DynaQAgent([0], alpha=0.5, gamma=0.5, planning_steps=0)
    agent.Q['b'][0] = 4.0
    agent.update('a', 0, -1.0, 'b')
    near(agent.Q['a'][0], 0.5)


def test_planning_carries_the_goal_back(lesson):
    # a pays -1 and leads to b, which pays 10 and ends. With no further real step, planning finds Q(b) = 10 and
    # Q(a) = -1 + 0.95 * 10 = 8.5
    np.random.seed(0)
    agent = lesson.DynaQAgent([0], alpha=0.3, gamma=0.95, planning_steps=400)
    agent.update('a', 0, -1.0, 'b')
    agent.update('b', 0, 10.0, 'goal')
    near([agent.Q['b'][0], agent.Q['a'][0]], [10.0, 8.5], atol=1e-6)


def test_greedy_path_length(lesson):
    # Right along the top row, then down the last column: 5 + 5 steps. Always up: never arrives, so the limit of 50
    agent = lesson.DynaQAgent([0, 1, 2, 3])
    for column in range(5):
        agent.Q[0, column][3] = 1.0
    for row in range(5):
        agent.Q[row, 5][1] = 1.0
    assert lesson.greedy_path_length(agent) == 10
    assert lesson.greedy_path_length(lesson.DynaQAgent([0, 1, 2, 3])) == 50


def test_episodes_are_counted_from_one(lesson):
    assert lesson.episodes_until([12, 10, 10], 10) == 2
    assert lesson.episodes_until([12, 14], 10) == np.inf


def test_dyna_q_needs_fewer_episodes(lesson):
    q_learning, dyna = lesson.episodes_needed[0], lesson.episodes_needed[10]
    assert len(q_learning) == len(dyna) == 30
    assert np.median(dyna) < np.median(q_learning) / 2 and np.mean(dyna < q_learning) > 0.8


# ---------------------------------------------------------------- tree search

class Chain(gym.Env):
    """Three steps. The first action fixes all three rewards, so every return in the tree is one exact number."""
    REWARDS = [(0.0, 0.0, 3.0), (4.0, 0.5, 0.0)]

    def __init__(self):
        self.action_space = gym.spaces.Discrete(2)
        self.t, self.first, self.state = 0, None, (0, None)

    def step(self, action):
        self.first = int(action) if self.t == 0 else self.first
        reward = self.REWARDS[self.first][self.t]
        self.t += 1
        self.state = (self.t, self.first)
        return self.state, reward, self.t == 3, False, {}


def chain_return(path, gamma=0.99):
    """The return from the last step of this path onward."""
    rewards = Chain.REWARDS[path[0]][len(path) - 1:]
    return sum(reward * gamma ** k for k, reward in enumerate(rewards))


@contextlib.contextmanager
def recorded(lesson, name):
    """Collects every tree node that the lesson's search makes."""
    cells = lesson.mcts_search.__globals__
    original, made = cells[name], []

    class Recorded(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

        @property
        def path(self):
            return () if self.parent is None else self.parent.path + (self.action,)

    cells[name] = Recorded
    try:
        yield made
    finally:
        cells[name] = original


def test_tree_search_backs_up_real_returns(lesson):
    # First action 0 is worth 0.99^2 * 3 = 2.9403 and action 1 is worth 4 + 0.99 * 0.5 = 4.495
    near([chain_return((0,)), chain_return((1,))], [2.9403, 4.495])
    np.random.seed(0)
    with recorded(lesson, 'MCTSNode') as made:
        assert lesson.mcts_search(Chain(), 2, n_simulations=60) == 1, 'it picks the action with the smaller return'
    assert len(made) > 6
    for node in made[1:]:
        near(node.value(), chain_return(node.path), atol=1e-9, err_msg=f'the node reached by {node.path}')


def test_ucb1_score(lesson):
    # Mean value 8 / 4 = 2, plus 3 * sqrt(ln(16) / 4) = 3 * 0.832555
    parent = lesson.MCTSNode(2)
    child = lesson.MCTSNode(2, parent=parent, action=0)
    parent.visits, child.visits, child.value_sum = 16, 4, 8.0
    near(child.ucb1(c=3), 2 + 3 * 0.832555, rtol=1e-6)


class Fork(gym.Env):
    """Action 0 pays 2 and ends. Action 1 pays 0, and then action 1 pays 3 and action 0 pays 0."""

    def __init__(self):
        self.action_space, self.t = gym.spaces.Discrete(2), 0

    def step(self, action):
        self.t += 1
        if self.t == 1:
            return 0, 2.0 * (action == 0), bool(action == 0), False, {}
        return 0, 3.0 * action, True, False, {}


def test_tree_search_looks_two_steps_ahead(lesson):
    # Random play after action 1 averages 1.485, less than 2. Looking further finds 0.99 * 3 = 2.97
    np.random.seed(0)
    picked = [lesson.mcts_search(Fork(), 2, n_simulations=200) for _ in range(20)]
    assert sum(picked) >= 18, f'it finds the better first action in {sum(picked)} of 20 searches'


def test_both_first_moves_are_explored(lesson):
    # From upright neither push is much better, so neither should be dropped after a visit or two of the 40
    np.random.seed(0)
    fewest = []
    for seed in range(10):
        env = gym.make('CartPole-v1')
        env.reset(seed=seed)
        with recorded(lesson, 'MCTSNode') as made:
            lesson.mcts_search(env, 2, n_simulations=40)
        fewest.append(min(child.visits for child in made[0].children.values()))
    assert np.mean(fewest) > 8, f'the less visited move gets {np.mean(fewest):.1f} of 40 visits'


def test_rollouts_from_one_state_differ(lesson):
    env = gym.make('CartPole-v1')
    env.reset(seed=0)
    env.action_space.seed(0)
    np.random.seed(0)
    returns = {lesson.rollout_policy(lesson.copy.deepcopy(env)) for _ in range(20)}
    assert len(returns) > 5, f'{len(returns)} different returns in 20 rollouts'


def cut_off_after_one_step():
    env = gym.make('CartPole-v1', max_episode_steps=1)
    env.reset(seed=0)
    return env


def test_a_time_limit_is_not_a_fall(lesson):
    # The environment stops after one step with the pole upright. The first step alone would be worth exactly 1.
    np.random.seed(0)
    with recorded(lesson, 'MCTSNode') as made:
        lesson.mcts_search(cut_off_after_one_step(), 2)
    values = [child.value() for child in made[0].children.values()]
    assert min(values) > 5, f'the first moves are valued at {values}'


class StubNet:
    """Priors that differ from state to state, and the true return still to come in Chain, times 1 - gamma."""
    PRIORS = {(0, None): [0.2, 0.8], (1, 0): [0.7, 0.3], (1, 1): [0.4, 0.6], (2, 0): [0.1, 0.9], (2, 1): [0.55, 0.45]}

    def evaluate(self, state):
        t, first = state
        return np.array(self.PRIORS[state]), 0.0 if t == 0 else 0.01 * chain_return((first,) + (0,) * t)


def test_priors_belong_to_each_state(lesson):
    with recorded(lesson, 'PUCTNode') as made:
        assert lesson.puct_search(Chain(), StubNet(), 2, n_simulations=60) == 1
    inner = [node for node in made if len(node.path) < 3]
    assert len(inner) == 7
    for node in inner:
        near(node.priors, StubNet.PRIORS[len(node.path), node.path[0] if node.path else None], err_msg=f'at {node.path}')
    for node in made[1:]:
        near(node.value(), 0.01 * chain_return(node.path), atol=1e-9, err_msg=f'the node reached by {node.path}')


def test_puct_score(lesson):
    # After 9 visits, with priors 0.2 and 0.8. Action 1 was tried 3 times with mean 0.5: 0.5 + 1.5 * 0.8 * 3 / 4 = 1.4.
    # Action 0 was not tried: 0 + 1.5 * 0.2 * 3 / 1 = 0.9
    node = lesson.PUCTNode(2)
    node.priors, node.visits = [0.2, 0.8], 9
    child = node.children[1] = lesson.PUCTNode(2, parent=node, action=1)
    child.visits, child.value_sum = 3, 1.5
    near([node.puct(0, c=1.5), node.puct(1, c=1.5)], [0.9, 1.4])


class OneStep(gym.Env):
    """Action 1 pays 100 and action 0 pays nothing. Then it ends."""
    action_space, state = gym.spaces.Discrete(2), 0

    def step(self, action):
        return 0, 100.0 * action, True, False, {}


def test_a_better_value_beats_a_better_prior(lesson):
    # The prior favours action 0, four to one, but action 1 is worth 0.01 * 100 = 1 and action 0 is worth 0
    assert lesson.puct_search(OneStep(), FixedNet([0.8, 0.2], 0.0), 2, n_simulations=60) == 1


class FixedNet:
    def __init__(self, priors, value):
        self.answer = np.array(priors), value

    def evaluate(self, state):
        return self.answer


def test_priors_guide_expansion_and_one_backup(lesson):
    # The likelier action comes first. It pays 4 and leads to a state valued 0.5: 0.01 * 4 + 0.99 * 0.5 = 0.535
    with recorded(lesson, 'PUCTNode') as made:
        lesson.puct_search(Chain(), FixedNet([0.1, 0.9], 0.5), 2, n_simulations=1)
    assert [node.path for node in made] == [(), (1,)], 'the first action tried is not the likelier one'
    near(made[1].value(), 0.535)


def test_a_time_limit_is_not_a_fall_for_puct(lesson):
    # The network values every state 0.5, so each first move is worth 0.01 + 0.99 * 0.5 = 0.505 or a little more
    with recorded(lesson, 'PUCTNode') as made:
        lesson.puct_search(cut_off_after_one_step(), FixedNet([0.5, 0.5], 0.5), 2, n_simulations=10)
    values = [child.value() for child in made[0].children.values()]
    assert len(values) == 2 and min(values) > 0.5, f'the first moves are valued at {values}'


# Planted one at a time by `check_lessons.py 11b --prove`; the named test must catch each
FAULTS = [
    {'name': 'the first state after a reset is stored as the next state', 'caught_by': 'test_transitions_are_real_ones',
     'find': "        transitions.append((state, action, next_state, reward))\n        state, _ = env.reset() if (terminated or truncated) else (next_state, None)",
     'replace': "        previous = state\n        state, _ = env.reset() if (terminated or truncated) else (next_state, None)\n        transitions.append((previous, action, state, reward))"},
    {'name': 'gravity pulls the pole upright', 'caught_by': 'test_equations_are_those_of_the_environment',
     'find': '(9.8 * sin - cos * temp)', 'replace': '(-9.8 * sin - cos * temp)'},
    {'name': 'the model returns the change instead of the next state', 'caught_by': 'test_each_model_learned_the_dynamics',
     'find': 'return (s + delta).cpu().numpy()', 'replace': 'return delta.cpu().numpy()'},
    {'name': 'a fallen pole can earn again', 'caught_by': 'test_plan_scores',
     'find': 'alive &= ~is_terminal(states)', 'replace': 'alive = ~is_terminal(states)'},
    {'name': 'the track is ten times as long', 'caught_by': 'test_plans_end_at_the_edge_of_the_track',
     'find': 'CARTPOLE_X_THRESHOLD = 2.4', 'replace': 'CARTPOLE_X_THRESHOLD = 24'},
    {'name': 'a fitted model is presented as the true equations', 'caught_by': 'test_printed_planner_scores',
     'find': 'mpc_score(CartPoleEquations(), horizon)', 'replace': 'mpc_score(forward_models[0], horizon)'},
    {'name': 'DQN is scored on the action it likes least', 'caught_by': 'test_printed_dqn_scores',
     'find': 'int(model.predict(s, deterministic=True)[0])', 'replace': '1 - int(model.predict(s, deterministic=True)[0])'},
    {'name': 'the planner picks the worst plan', 'caught_by': 'test_mpc_avoids_the_fall',
     'find': 'sequences[np.argmax(', 'replace': 'sequences[np.argmin('},
    {'name': 'the learned reward scores the plans', 'caught_by': 'test_errors_in_the_learned_reward_decide_nothing',
     'find': "        totals += discount * alive  # +1 for every step taken, including the one that ends the episode\n        states, _ = model.predict(states, actions)",
     'replace': "        states, learned = model.predict(states, actions)\n        totals += discount * alive * learned"},
    {'name': 'the evaluation runs past its limit', 'caught_by': 'test_evaluation_counts_steps',
     'find': 'total = 0.0\n        for _ in range(max_steps):', 'replace': 'total = 0.0\n        for _ in range(500):'},
    {'name': 'Q-learning leaves out the discount', 'caught_by': 'test_q_update',
     'find': 'self.gamma * best_next', 'replace': 'best_next'},
    {'name': 'planning does nothing', 'caught_by': 'test_planning_carries_the_goal_back',
     'find': 'for _ in range(self.planning_steps):', 'replace': 'for _ in range(0):'},
    {'name': 'the path length is one short', 'caught_by': 'test_greedy_path_length',
     'find': 'for step in range(1, max_steps + 1):', 'replace': 'for step in range(max_steps):'},
    {'name': 'episodes are counted from zero', 'caught_by': 'test_episodes_are_counted_from_one',
     'find': 'enumerate(path_lengths, start=1)', 'replace': 'enumerate(path_lengths)'},
    {'name': 'Q-learning is compared with itself', 'caught_by': 'test_dyna_q_needs_fewer_episodes',
     'find': 'DynaQAgent(env.actions, planning_steps=planning_steps)', 'replace': 'DynaQAgent(env.actions, planning_steps=0)'},
    {'name': 'every node on the path gets the value of the leaf', 'caught_by': 'test_tree_search_backs_up_real_returns',
     'find': '        value = reward + gamma * value\n', 'replace': ''},
    {'name': 'UCB1 leaves out the logarithm', 'caught_by': 'test_ucb1_score',
     'find': 'math.sqrt(math.log(self.parent.visits) / self.visits)', 'replace': 'math.sqrt(self.parent.visits / self.visits)'},
    {'name': 'PUCT leaves out the visits of the node', 'caught_by': 'test_puct_score',
     'find': 'math.sqrt(self.visits) / (1 + n)', 'replace': '1 / (1 + n)'},
    {'name': 'PUCT follows the priors and ignores the values', 'caught_by': 'test_a_better_value_beats_a_better_prior',
     'find': 'return q + c * self.priors[action]', 'replace': 'return c * self.priors[action]'},
    {'name': 'the tree search takes the least visited move', 'caught_by': 'test_tree_search_looks_two_steps_ahead',
     'find': 'returns_seen.append(backpropagate(root, path, value, gamma))\n\n    return max(',
     'replace': 'returns_seen.append(backpropagate(root, path, value, gamma))\n\n    return min('},
    {'name': 'the exploration bonus is not scaled to the returns', 'caught_by': 'test_both_first_moves_are_explored',
     'find': 'scale = (max(returns_seen) - min(returns_seen) if returns_seen else 0.0) or 1.0', 'replace': 'scale = 1.0'},
    {'name': 'every rollout replays the same actions', 'caught_by': 'test_rollouts_from_one_state_differ',
     'find': 'env.step(np.random.randint(env.action_space.n))', 'replace': 'env.step(env.action_space.sample())'},
    {'name': 'the tree search treats a time limit as a fall', 'caught_by': 'test_a_time_limit_is_not_a_fall',
     'find': '_, reward, done, _, _ = env.step(action)\n            child = MCTSNode',
     'replace': '_, reward, ended, cut, _ = env.step(action)\n            done = ended or cut\n            child = MCTSNode'},
    {'name': 'the priors of the root are used everywhere', 'caught_by': 'test_priors_belong_to_each_state',
     'find': '            node.priors, value = net.evaluate(env.unwrapped.state)',
     'replace': '            node.priors, value = root.priors, net.evaluate(env.unwrapped.state)[1]'},
    {'name': 'actions are tried in order, whatever the priors say', 'caught_by': 'test_priors_guide_expansion_and_one_backup',
     'find': 'max(range(n_actions), key=node.puct)', 'replace': 'max(range(n_actions), key=lambda a: a not in node.children)'},
    {'name': 'PUCT treats a time limit as a fall', 'caught_by': 'test_a_time_limit_is_not_a_fall_for_puct',
     'find': '_, reward, done, _, _ = env.step(action)\n            if action not in node.children',
     'replace': '_, reward, ended, cut, _ = env.step(action)\n            done = ended or cut\n            if action not in node.children'},
]
