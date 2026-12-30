"""Known answers for Lesson 8A. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import itertools
import types
from unittest import mock

import numpy as np

near = np.testing.assert_allclose
START, LEFT, RIGHT = np.eye(3)


class TwoSteps:
    """Two decisions. Action 0 pays 1 and leads left, action 1 pays 0 and leads right. Then the two actions pay
    6 and 2 on the left, 4 and 0 on the right, and the episode ends."""
    action_space = types.SimpleNamespace(n=2)

    def reset(self, **_):
        self.state = 'start'
        return START, {}

    def step(self, action):
        if self.state == 'start':
            self.state = 'right' if action else 'left'
            return (RIGHT if action else LEFT), float(1 - action), False, False, {}
        return START, {'left': (6.0, 2.0), 'right': (4.0, 0.0)}[self.state][action], True, False, {}


# With equal probabilities and gamma = 0.5, the second step is worth 4 on the left and 2 on the right. So at the start
# action 0 is worth 1 + 0.5*4 = 3 and action 1 is worth 0.5*2 = 1, on average 2: the gradient is 1/2 * (3 - 2) for
# action 0. Left and right are each reached half the time, one step later: 0.5 * 1/2 * 1/2 * (6 - 4) = 0.25 on the
# left, and 0.5 * 1/2 * 1/2 * (4 - 2) = 0.25 on the right.
GRADIENT = np.array([[0.5, -0.5], [0.25, -0.25], [0.25, -0.25]])


def one_update(lesson, actions):
    """What one episode with these actions adds to theta, starting from theta = 0, with step size 1."""
    with mock.patch('numpy.random.randn', lambda *shape: np.zeros(shape)), \
            mock.patch('numpy.random.choice', side_effect=list(actions)):
        _, theta = lesson.reinforce_with_baseline(TwoSteps(), episodes=1, gamma=0.5, alpha_policy=1.0, alpha_baseline=1.0)
    return theta


def test_average_update_is_the_gradient(lesson):
    # The four pairs of actions are equally likely, so their average is the exact expected update
    updates = [one_update(lesson, actions) for actions in itertools.product((0, 1), repeat=2)]
    near(np.mean(updates, axis=0), GRADIENT, atol=1e-12)


def test_each_action_is_weighted_by_what_came_after_it(lesson):
    # Actions 0, 0 pay 1 then 6. G_1 = 6 and G_0 = 1 + 0.5*6 = 4, and the second term is discounted once more
    near(one_update(lesson, (0, 0)), [[2, -2], [1.5, -1.5], [0, 0]], atol=1e-12)
    # The lesson's example: rewards 5 and 1 with gamma = 1. The second action is weighted by 1, not by 6
    grad, _ = lesson.episode_gradient([(START, 0, 5.0), (LEFT, 0, 1.0)], np.zeros((3, 2)), np.zeros(4), 1.0)
    near(grad, [[3, -3], [0.5, -0.5], [0, 0]], atol=1e-12)


def test_baseline_is_subtracted(lesson):
    # Returns 4 and 6 against a baseline of 4 everywhere: nothing at the start, 0.5 * (6 - 4) * 1/2 on the left
    trajectory = [(START, 0, 1.0), (LEFT, 0, 6.0)]
    grad_theta, grad_w = lesson.episode_gradient(trajectory, np.zeros((3, 2)), np.array([0.0, 0, 0, 4]), 0.5)
    near(grad_theta, [[0, 0], [0.5, -0.5], [0, 0]], atol=1e-12)
    near(grad_w, [0, 2, 0, 2], atol=1e-12)


def test_any_baseline_keeps_the_average_update(lesson):
    w = np.array([1.0, -2.0, 3.0, 5.0])
    grads = []
    for first, second in itertools.product((0, 1), repeat=2):
        env = TwoSteps()
        obs, _ = env.reset()
        obs_next, reward, *_ = env.step(first)
        trajectory = [(obs, first, reward), (obs_next, second, env.step(second)[1])]
        grads.append(lesson.episode_gradient(trajectory, np.zeros((3, 2)), w, 0.5)[0])
    near(np.mean(grads, axis=0), GRADIENT, atol=1e-12)


class AlwaysPaysOne:
    """One-step episodes that start on either side of zero in turn. Every action pays 1."""
    action_space = types.SimpleNamespace(n=2)
    side = 1.0

    def reset(self, **_):
        self.side = -self.side
        return np.array([self.side]), {}

    def step(self, action):
        return np.array([self.side]), 1.0, True, False, {}


def test_baseline_can_learn_the_average_return(lesson):
    # There is nothing to choose between the actions. Once the baseline says 1 everywhere, the policy stays still.
    after = [lesson.reinforce_with_baseline(AlwaysPaysOne(), episodes=n, alpha_policy=0.1, alpha_baseline=0.1, seed=0)[1]
             for n in (400, 440)]
    near(after[1], after[0], atol=1e-9)


def test_softmax_probabilities(lesson):
    near(lesson.softmax_policy(np.array([[0.0, np.log(3)]]), np.array([1.0])), [0.25, 0.75])
    near(lesson.softmax_policy(np.array([[2000.0, 0.0]]), np.array([1.0])), [1, 0], atol=1e-12)


def test_fitted_baseline(lesson):
    # Two steps that pay 1 each, told apart by the observation: G = 1 + 0.99 = 1.99, then 1
    near(lesson.fit_baseline([[(START[:2], 0, 1.0), (LEFT[:2], 0, 1.0)]], lesson.raw), [1.99, 1.0])
    # Return 3 on both sides of zero: all of it is the constant, and without one the best weight is 0
    sides = [[(np.array([1.0]), 0, 3.0)], [(np.array([-1.0]), 0, 3.0)]]
    near(lesson.fit_baseline(sides, lesson.with_constant), [0, 3], atol=1e-12)
    near(lesson.fit_baseline(sides, lesson.raw), [0], atol=1e-12)


def test_what_the_baseline_buys(lesson):
    # What the text says about the printed table
    none, raw, constant = (lesson.spread[k] for k in ('no baseline', 'raw observation', 'with a constant'))
    assert raw > 0.8 * none, 'without a constant the baseline should hardly help'
    assert constant < 0.4 * none, 'with a constant the baseline should remove most of the variance'


def actor_critic(lesson, w):
    agent = lesson.ActorCritic(len(w), 2, alpha_actor=1.0, alpha_critic=1.0)
    agent.theta, agent.w = np.zeros((len(w), 2)), np.array(w, dtype=float)
    return agent


def test_actor_critic_step(lesson):
    # V(start) = 4, V(left) = 10, reward 1, gamma 0.5: the TD error is 1 + 5 - 4 = 2. The actor's step is taken at t = 2,
    # so it is 0.25 * 2 * 1/2 for action 1. The critic's step carries no such factor.
    agent = actor_critic(lesson, [4, 10, 0])
    agent.update(START, 1, 1.0, LEFT, False, 2, gamma=0.5)
    near(agent.w, [6, 10, 0])
    near(agent.theta, [[-0.25, 0.25], [0, 0], [0, 0]])


def test_actor_critic_at_a_terminal_state(lesson):
    # Nothing follows, so the TD error is 1 - 4 = -3
    agent = actor_critic(lesson, [4, 10, 0])
    agent.update(START, 1, 1.0, LEFT, True, 0, gamma=0.5)
    near(agent.w, [1, 10, 0])
    near(agent.theta, [[1.5, -1.5], [0, 0], [0, 0]])


def test_td_error_is_right_only_on_average(lesson):
    # The lesson's example: V(start) = 5, and the next state is worth 10 or 0. The TD errors are +5 and -5.
    errors = []
    for s_next in (LEFT, RIGHT):
        agent = actor_critic(lesson, [5, 10, 0])
        agent.update(START, 0, 0.0, s_next, False, 0, gamma=1.0)
        errors.append(agent.w[0] - 5)
    near(errors, [5, -5])


class Clock:
    """Episodes of five steps that pay 1 each and are cut by a time limit. The observation counts every reset and step."""
    action_space = types.SimpleNamespace(n=2)

    def __init__(self):
        self.count, self.seeds, self.actions = 0, [], []

    def reset(self, seed=None):
        self.count += 1
        self.length = 0
        self.seeds.append(seed)
        return np.array([float(self.count)]), {}

    def step(self, action):
        self.count += 1
        self.length += 1
        self.actions.append(int(action))
        return np.array([float(self.count)]), 1.0, False, self.length == 5, {}

    def close(self):
        pass


class Recorder:
    """Stands in for the actor-critic and keeps what it is told."""
    calls = []

    def __init__(self, n_features, n_actions):
        pass

    def policy(self, x):
        return np.array([0.5, 0.5])

    def update(self, x, action, reward, x_next, terminated, t):
        self.calls.append((float(x[0]), int(action), float(reward), float(x_next[0]), bool(terminated), t))


def test_actor_critic_is_given_the_real_transitions(lesson):
    # The first reset only seeds the environment, so the episodes run from 2 to 7 and from 8 to 13
    env = Clock()
    gym = types.SimpleNamespace(make=lambda name: env)
    Recorder.calls = []
    with mock.patch.dict(lesson.train_actor_critic.__globals__, gym=gym, ActorCritic=Recorder):
        returns, _ = lesson.train_actor_critic(lesson.raw, episodes=2, seed=0)
    near(returns, [5, 5])
    assert set(env.actions) == {0, 1}
    steps = [(start + t, t) for start in (2, 8) for t in range(5)]
    assert Recorder.calls == [(n, a, 1, n + 1, False, t) for (n, t), a in zip(steps, env.actions)], \
        f'the actor-critic was told {Recorder.calls[:6]}'


def test_scoring_samples_the_frozen_policy(lesson):
    env = Clock()
    gym = types.SimpleNamespace(make=lambda name: env)
    with mock.patch.dict(lesson.play.__globals__, gym=gym):
        score = lesson.play(lambda obs: np.array([0.25, 0.75]), episodes=400)
    near(score, 5)
    assert env.seeds == list(range(1000, 1400))
    near(np.mean(env.actions), 0.75, atol=0.05, err_msg='actions are not drawn with the given probabilities')


# Planted one at a time by `check_lessons.py 8a --prove`; the named test must catch each
FAULTS = [
    {'name': 'later steps are not discounted', 'caught_by': 'test_average_update_is_the_gradient',
     'find': 'grad_theta += gamma**t * grad_log_pi * advantage', 'replace': 'grad_theta += grad_log_pi * advantage'},
    {'name': 'the baseline is fitted while the gradient is still being summed',
     'caught_by': 'test_average_update_is_the_gradient',
     'find': 'grad_w += x_t * advantage', 'replace': 'grad_w += x_t * advantage\n        w += 0.5 * x_t * advantage'},
    {'name': 'every action is weighted by the return of the whole episode',
     'caught_by': 'test_each_action_is_weighted_by_what_came_after_it',
     'find': 'advantage = G - x_t @ w',
     'replace': 'advantage = sum(gamma**k * r for k, (_, _, r) in enumerate(trajectory)) - x_t @ w'},
    {'name': 'the baseline is added', 'caught_by': 'test_baseline_is_subtracted',
     'find': 'advantage = G - x_t @ w', 'replace': 'advantage = G + x_t @ w'},
    {'name': 'the baseline depends on the action', 'caught_by': 'test_any_baseline_keeps_the_average_update',
     'find': 'x_t = features(obs_t)', 'replace': 'x_t = features(obs_t) * (1 + action_t)'},
    {'name': 'the baseline has no constant', 'caught_by': 'test_baseline_can_learn_the_average_return',
     'find': 'return np.append(obs, 1.0)', 'replace': 'return np.append(obs, 0.0)'},
    {'name': 'the policy prefers the worse action', 'caught_by': 'test_softmax_probabilities',
     'find': 'logits = obs @ theta', 'replace': 'logits = -obs @ theta'},
    {'name': 'the baseline is fitted to undiscounted returns', 'caught_by': 'test_fitted_baseline',
     'find': 'G = reward + gamma * G', 'replace': 'G = reward + G'},
    {'name': 'the comparison leaves the constant out', 'caught_by': 'test_what_the_baseline_buys',
     'find': "(with_constant, fit_baseline(fit_episodes, with_constant))", 'replace': '(raw, fit_baseline(fit_episodes, raw))'},
    {'name': "the actor's step is not discounted", 'caught_by': 'test_actor_critic_step',
     'find': 'self.alpha_actor * gamma**t * grad_log_pi', 'replace': 'self.alpha_actor * grad_log_pi'},
    {'name': 'a terminal state is given a future', 'caught_by': 'test_actor_critic_at_a_terminal_state',
     'find': 'V_next = 0 if terminated else self.value(obs_next)', 'replace': 'V_next = self.value(obs_next)'},
    {'name': 'the TD error forgets the value of the state it left', 'caught_by': 'test_td_error_is_right_only_on_average',
     'find': 'td_error = reward + gamma * V_next - V_s', 'replace': 'td_error = reward + gamma * V_next'},
    {'name': 'the actor-critic is told that a time limit is a terminal state',
     'caught_by': 'test_actor_critic_is_given_the_real_transitions',
     'find': 'agent.update(x, action, reward, x_next, terminated, t)',
     'replace': 'agent.update(x, action, reward, x_next, terminated or truncated, t)'},
    {'name': 'the actor-critic is told the other action', 'caught_by': 'test_actor_critic_is_given_the_real_transitions',
     'find': 'agent.update(x, action, reward, x_next, terminated, t)',
     'replace': 'agent.update(x, 1 - action, reward, x_next, terminated, t)'},
    {'name': 'the scored policy always takes its likeliest action', 'caught_by': 'test_scoring_samples_the_frozen_policy',
     'find': 'action = rng.choice(2, p=policy(obs))', 'replace': 'action = int(np.argmax(policy(obs)))'},
]
