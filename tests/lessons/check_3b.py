"""Known answers for Lesson 3B. `lesson` holds everything the finished notebook defined.

Short chains have returns worked by hand. Blackjack is solved here a second time, from lists of cards, so that the
notebook's own solution and its learned policies are judged by something it did not compute.
"""
import contextlib
import inspect
import io
import re
from functools import lru_cache

import gymnasium as gym
import numpy as np

near = np.testing.assert_allclose


# ---------------------------------------------------------------- Blackjack, solved from the rules

CARDS = {card: 1 / 13 for card in range(1, 10)} | {10: 4 / 13}      # 1 = ace. Drawn with replacement
STATES = [(s, d, 0) for s in range(4, 22) for d in range(1, 11)] + [(s, d, 1) for s in range(12, 22) for d in range(1, 11)]


def total(low, ace):
    """(sum, usable ace) for cards that add up to `low` with every ace counted as 1."""
    return (low + 10, 1) if ace and low + 10 <= 21 else (low, 0)


@lru_cache(maxsize=None)
def dealer_ends(low, ace, cards):
    """{final result: probability}. The result is the dealer's sum, 0 for a bust, or 'natural' for a two-card 21."""
    points = total(low, ace)[0]
    if cards >= 2 and points >= 17:
        return {0 if points > 21 else 'natural' if cards == 2 and points == 21 else points: 1.0}
    ends = {}
    for card, p in CARDS.items():
        for end, q in dealer_ends(low + card, ace or card == 1, min(cards + 1, 3)).items():
            ends[end] = ends.get(end, 0) + p * q
    return ends


def stick_value(points, natural, showing):
    ends = dealer_ends(showing, showing == 1, 1)
    if natural:         # Beats everything but another two-card 21
        return 1 - ends.get('natural', 0)
    return sum(p * np.sign(points - (21 if end == 'natural' else end)) for end, p in ends.items())


def exact(policy=None):
    """Mean return per hand, and {state: (stick, hit)}. policy(state) is the chance of a hit; None plays the best way."""
    values = {}

    @lru_cache(maxsize=None)
    def value(low, ace, natural, showing):
        points, usable = total(low, ace)
        stick = stick_value(points, natural, showing)
        hit = sum(p * (-1 if low + card > 21 else value(low + card, ace or card == 1, False, showing))
                  for card, p in CARDS.items())
        if not natural:
            values[points, showing, usable] = stick, hit
        chance = float(hit > stick) if policy is None else policy((points, showing, usable))
        return (1 - chance) * stick + chance * hit

    mean = sum(p * q * r * value(a + b, 1 in (a, b), sorted((a, b)) == [1, 10], showing)
               for a, p in CARDS.items() for b, q in CARDS.items() for showing, r in CARDS.items())
    for showing in CARDS:
        value(11, True, False, showing)     # A soft 21 of three cards or more, in case no path above met it
    return mean, values


# ---------------------------------------------------------------- small environments with known returns

class AnyAction:
    def seed(self, seed=None):
        pass

    def sample(self):
        return 0


class Chain:
    """Pays the given rewards in turn, whatever the action. Episode k uses the k-th list, and then they start again."""
    action_space = AnyAction()

    def __init__(self, *episodes, names=None):
        self.episodes, self.names, self.k, self.t = episodes, names, -1, 0
        self.player, self.dealer = [], [1, 1]       # What an exploring start writes to

    @property
    def unwrapped(self):
        return self

    def _get_obs(self):
        return self.names[self.t] if self.names else ('chain', self.t, 0)

    def reset(self, **_):
        self.k, self.t = self.k + 1, 0
        return self._get_obs(), {}

    def step(self, action):
        rewards = self.episodes[max(self.k, 0) % len(self.episodes)]
        self.t += 1
        return self._get_obs(), rewards[self.t - 1], self.t == len(rewards), False, {}


def train(control, env, seed, **options):
    """Older versions of the lesson took no seed."""
    if 'seed' in inspect.signature(control).parameters:
        return control(env, seed=seed, **options)
    np.random.seed(seed)
    return control(env, **options)


def tried(entry):
    """The value of the one action tried in a state that was visited once."""
    values = entry.values() if isinstance(entry, dict) else entry
    return max(values, key=abs)


# ---------------------------------------------------------------- tests

def test_returns_add_each_steps_own_reward(lesson):
    # From the end: 16, then -8 + 16 = 8, 4 + 8 = 12, 2 + 12 = 14, 1 + 14 = 15
    rewards, by_hand = [1, 2, 4, -8, 16], [15, 14, 12, 8, 16]
    for control, options in ((lesson.mc_control_exploring_starts, {}), (lesson.mc_control_epsilon_greedy, {'epsilon': 0.0})):
        Q = train(control, Chain(rewards), 0, n_episodes=1, **options)[0]
        near([tried(Q['chain', t, 0]) for t in range(1, 5)], by_hand[1:], err_msg=control.__name__)
        assert any(tried(entry) == by_hand[0] for entry in Q.values()), f'{control.__name__}: no state is worth 15'


def test_q_is_the_mean_of_the_returns(lesson):
    # One state, one action, with returns 6, 0 and -3: the mean is 1
    Q, counts, policy = {'s': [0.0, 0.0]}, {'s': [0, 0]}, {}
    for reward in (6, 0, -3):
        lesson.update_from_episode(Q, counts, policy, [('s', 1, reward)])
    near(Q['s'], [0, 1])
    assert counts['s'] == [0, 3], counts


def test_an_untried_action_is_tried_before_comparing(lesson):
    choose = lesson.greedy_action
    assert [choose([-1, 0], [1, 0]), choose([0.5, 0], [3, 0]), choose([0, -1], [0, 1])] == [1, 1, 0]
    assert [choose([0.2, 0.1], [1, 1]), choose([0.1, 0.2], [1, 1])] == [0, 1]


class Watched(gym.Wrapper):
    """Blackjack that notes, before every step, the state it is really in."""

    def __init__(self):
        super().__init__(gym.make('Blackjack-v1'))
        self.env.reset(seed=0)
        self.resets, self.finished, self.fresh, self.faults = 0, True, False, []
        self.states, self.starts, self.hidden = set(), set(), []

    def reset(self, **options):
        self.resets, self.finished, self.fresh = self.resets + 1, False, True
        return self.env.reset(**options)

    def step(self, action):
        game = self.env.unwrapped
        state = (*total(sum(game.player), 1 in game.player), game.dealer[0])
        state = state[0], state[2], state[1]
        if self.finished or state not in STATES or len(game.player) < 2 or len(game.dealer) != 2:
            self.faults.append((state, len(game.player)))
        self.states.add(state)
        if self.fresh:
            self.starts.add((state, action))
            self.hidden.append(game.dealer[1])
            self.fresh = False
        result = self.env.step(action)
        self.finished = result[2]
        return result


def test_exploring_starts_play_real_hands(lesson):
    env, n = Watched(), 12000
    Q = train(lesson.mc_control_exploring_starts, env, 7, n_episodes=n)[0]
    assert env.resets == n, f'{env.resets} resets for {n} episodes'
    assert not env.faults, f'{len(env.faults)} steps were taken in a finished or impossible hand'
    assert set(Q) == env.states == set(STATES), 'the states learned about are not the states played'
    assert len(env.starts) == 560, f'only {len(env.starts)} of the 560 state-action pairs were used as a start'
    near(np.mean(np.array(env.hidden) == 10), 4 / 13, atol=0.025, err_msg="the dealer's hidden card is not random")


def test_first_and_every_visit(lesson):
    # The episode of Lesson 3A: S1 comes up twice, with returns 12 and 9
    names = ['S0', 'S1', 'S2', 'S1', 'S3', 'end']
    estimate = [lesson.mc_prediction(Chain([0, 1, 2, -1, 10], names=names), lambda obs: 0, n_episodes=1, first_visit=first)
                for first in (True, False)]
    near([estimate[0][s] for s in ('S0', 'S1', 'S2', 'S3')], [12, 12, 11, 10])
    near([estimate[1][s] for s in ('S0', 'S1', 'S2', 'S3')], [12, 10.5, 11, 10])


def test_both_visits_agree_on_the_same_hands(lesson):
    # No Blackjack state repeats within a hand, so a difference can only come from different hands
    assert lesson.V_simple == lesson.V_simple_fv


def test_prediction_follows_the_policy_it_describes(lesson):
    assert [lesson.simple_policy(s) for s in STATES] == [int(s[0] < 20) for s in STATES], 'it should hit below 20'
    # The mean value of the states from 12 to 19 where it hits is -0.646, give or take 0.01 for 10,000 hands.
    # Policies that hit below 17, 14 or 12 give about -0.22, so this shows which policy was followed.
    values = exact(lambda s: s[0] < 20)[1]
    states = [(s, d, 0) for s in range(12, 20) for d in range(1, 11)]
    near(np.mean([lesson.V_simple[s] for s in states]), np.mean([values[s][1] for s in states]), atol=0.05)


def test_evaluation_gives_the_mean_and_its_standard_error(lesson):
    # Returns 3 and -1 in turn: mean 1, standard deviation 2, so 2 / sqrt(100) = 0.2 for 100 episodes
    near(lesson.evaluate_policy(Chain([1, 2], [-1, 0]), lambda obs: 0, n_episodes=100), [1, 0.2])


def test_baselines_are_what_they_are_called(lesson):
    baselines = dict(lesson.policies)
    play = {name: (lambda obs, p=p: p.get(obs, 0)) if isinstance(p, dict) else p for name, p in baselines.items()}
    hits = np.mean([play['Random'](STATES[i % 280]) for i in range(28000)])
    near(hits, 0.5, atol=0.02, err_msg='the random policy should hit half the time')
    for name, limit in (('Conservative (Hit <17)', 17), ('Aggressive (Hit <18)', 18)):
        assert [play[name](s) for s in STATES] == [int(s[0] < limit) for s in STATES], name
        near(lesson.scores[name][0], exact(lambda s: s[0] < limit)[0], atol=0.015, err_msg=name)
    near(lesson.scores['Random'][0], exact(lambda s: 0.5)[0], atol=0.015)


def test_learned_policies_get_their_own_scores(lesson):
    # The standard error of each score is 0.003. That cannot tell these policies apart, but the same hands can:
    # scoring a policy again with the notebook's seed must give the same number.
    for name, policy, seed in (('MC Exploring Starts', lesson.policy_opt, 1003),
                               ('MC Epsilon-Greedy', lesson.policy_eps, 1004), ('SB3 DQN', lesson.sb3_policy, 2000)):
        near(lesson.scores[name][0], exact(lambda s: policy.get(s, 0))[0], atol=0.015, err_msg=name)
        again = lesson.evaluate_policy(lesson.env, policy.get, n_episodes=lesson.N_EVAL, seed=seed)
        near(lesson.scores[name], again, rtol=1e-9, err_msg=f'{name} is scored with another policy')


def test_verdicts_follow_the_scores(lesson):
    # The standard error of each difference is 0.005, so a gap below 0.015 is not resolved
    scores = {'a': (0.10, 0.003), 'b': (0.08, 0.004), 'c': (0.09, 0.004)}
    assert [lesson.compare(*pair, scores) for pair in (('a', 'b'), ('b', 'a'), ('a', 'c'))] == \
        ['better', 'worse', 'not resolved']


def test_the_notebooks_exact_solution(lesson):
    values = exact()[1]
    assert sorted(lesson.START_STATES) == sorted(values) == sorted(STATES)
    near([lesson.action_values(*s) for s in STATES], [values[s] for s in STATES], atol=1e-12)
    # By hand: every card busts a hard 21, and only an ace saves a hard 20
    near(lesson.action_values(21, 5, 0)[1], -1)
    near(lesson.action_values(20, 5, 0)[1], (lesson.action_values(21, 5, 0)[0] - 12) / 13)


def test_states_that_differ_from_the_best_policy_are_counted(lesson):
    best = exact()[1]
    for policy in (lambda s: int(s[0] < 17), lesson.policy_opt.get, lesson.policy_eps.get):
        costs = [abs(stick - hit) for s, (stick, hit) in best.items() if policy(s) != (hit > stick)]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            lesson.compare_with_best('policy', policy)
        printed = [int(x) for x in re.findall(r'\d+(?= of )', out.getvalue())]
        assert printed == [len(costs), sum(c < 0.05 for c in costs)], (printed, len(costs))


def test_learned_policies_are_close_to_the_best(lesson):
    # Exact values, so no luck in the evaluation. The best policy earns -0.043 and hitting below 17 earns -0.076.
    # Over five training seeds both methods landed between -0.045 and -0.049.
    best = exact()[0]
    for policy in (lesson.policy_opt, lesson.policy_eps):
        mean = exact(lambda s: policy.get(s, 0))[0]
        assert best - 0.01 < mean <= best, f'the learned policy earns {mean:.4f} per hand, the best one {best:.4f}'


def test_heatmap_shows_the_policy(lesson):
    fig = lesson.visualize_policy(lesson.policy_eps)
    for ace in (0, 1):
        ax = fig.axes[ace]
        assert ax.get_title().endswith(('- No Usable Ace', '- Usable Ace')[ace]), ax.get_title()
        # What a learner reads: a letter in the cell, the player's sum on its left and the dealer's card below it
        rows, cols = [[t.get_text() for t in axis.get_ticklabels()] for axis in (ax.yaxis, ax.xaxis)]
        letters = {(int(rows[round(y)]), int(cols[round(x)]), ace): t.get_text() for t in ax.texts for x, y in [t.get_position()]}
        assert letters == {s: 'SH'[lesson.policy_eps[s]] for s in STATES if s[2] == ace}, 'a letter shows the wrong action'
        grid = ax.images[0].get_array()
        shown = {(row + 4, col + 1, ace): int(grid[row, col]) for row in range(18) for col in range(10)
                 if not np.ma.getmaskarray(grid)[row, col] and not np.isnan(grid[row, col])}
        assert shown == {s: lesson.policy_eps[s] for s in STATES if s[2] == ace}, \
            'a colour shows the wrong action, or an action for a state that cannot occur'


def test_dqn_table_holds_the_networks_actions(lesson):
    # One-hot: 32 places for the sum, then 11 for the dealer's card, then 2 for the ace
    for state in STATES:
        x = np.zeros(45)
        x[[state[0], 32 + state[1], 43 + state[2]]] = 1
        assert lesson.sb3_policy[state] == int(lesson.sb3_model.predict(x, deterministic=True)[0]), state


# Planted one at a time by `check_lessons.py 3b --prove`; the named test must catch each
FAULTS = [
    {'name': 'every step is credited with the last reward', 'caught_by': 'test_returns_add_each_steps_own_reward',
     'find': "G = reward + G  # Each step's own reward, γ=1", 'replace': 'G = trajectory[-1][2] + G'},
    {'name': 'Q moves by a fixed step instead of averaging', 'caught_by': 'test_q_is_the_mean_of_the_returns',
     'find': '(G - Q[state][action]) / counts[state][action]', 'replace': '(G - Q[state][action]) * 0.1'},
    {'name': 'an untried action counts as worth 0', 'caught_by': 'test_an_untried_action_is_tried_before_comparing',
     'find': 'if counts[action] == 0:', 'replace': 'if False:'},
    {'name': 'exploring starts never deal a new hand', 'caught_by': 'test_exploring_starts_play_real_hands',
     'find': '    env.reset(seed=seed)\n    player_sum', 'replace': '    player_sum'},
    {'name': 'exploring starts record a state that was not played', 'caught_by': 'test_exploring_starts_play_real_hands',
     'find': 'return game._get_obs()', 'replace': 'return player_sum, dealer_card, 1 - usable_ace'},
    {'name': 'first-visit counts every visit', 'caught_by': 'test_first_and_every_visit',
     'find': 'if (not first_visit) or is_first_occurrence[t]:', 'replace': 'if True:'},
    {'name': 'the two kinds of visit are compared on different hands',
     'caught_by': 'test_both_visits_agree_on_the_same_hands',
     'find': 'first_visit=True, seed=0)', 'replace': 'first_visit=True, seed=1)'},
    {'name': 'prediction follows a policy that hits below 14',
     'caught_by': 'test_prediction_follows_the_policy_it_describes',
     'find': 'mc_prediction(env, simple_policy, n_episodes=10000, seed=0)',
     'replace': 'mc_prediction(env, lambda obs: int(obs[0] < 14), n_episodes=10000, seed=0)'},
    {'name': 'the simple policy hits below 12', 'caught_by': 'test_prediction_follows_the_policy_it_describes',
     'find': 'return 1 if player_sum < 20 else 0', 'replace': 'return 1 if player_sum < 12 else 0'},
    {'name': 'the spread of one hand is given as the standard error',
     'caught_by': 'test_evaluation_gives_the_mean_and_its_standard_error',
     'find': 'np.std(returns) / np.sqrt(n_episodes)', 'replace': 'np.std(returns)'},
    {'name': 'the random baseline always sticks', 'caught_by': 'test_baselines_are_what_they_are_called',
     'find': "('Random', random_policy)", 'replace': "('Random', {i: np.random.randint(2) for i in range(1000)})"},
    {'name': 'one learned policy is scored in place of the other',
     'caught_by': 'test_learned_policies_get_their_own_scores',
     'find': "('MC Exploring Starts', policy_opt)", 'replace': "('MC Exploring Starts', policy_eps)"},
    {'name': 'a verdict is given whatever the noise', 'caught_by': 'test_verdicts_follow_the_scores',
     'find': 'if abs(diff) < 3 * se_diff:', 'replace': 'if False:'},
    {'name': 'a bust is worth 0', 'caught_by': 'test_the_notebooks_exact_solution',
     'find': 'hit += (-1 if total > 21', 'replace': 'hit += (0 if total > 21'},
    {'name': 'states that agree are counted as different',
     'caught_by': 'test_states_that_differ_from_the_best_policy_are_counted',
     'find': 'if policy(state) != int(hit > stick):', 'replace': 'if policy(state) == int(hit > stick):'},
    {'name': 'too few hands to learn from', 'caught_by': 'test_learned_policies_are_close_to_the_best',
     'find': 'n_episodes=500000, seed=2)', 'replace': 'n_episodes=5000, seed=2)'},
    {'name': 'the heatmap shows actions for impossible states', 'caught_by': 'test_heatmap_shows_the_policy',
     'find': 'grid_ace = np.full((18, 10), np.nan)', 'replace': 'grid_ace = np.zeros((18, 10))'},
    {'name': 'the letters on the heatmap are swapped', 'caught_by': 'test_heatmap_shows_the_policy',
     'find': "text = 'H' if grid[i, j] == 1 else 'S'", 'replace': "text = 'S' if grid[i, j] == 1 else 'H'"},
    {'name': 'both heatmap panels have the same title', 'caught_by': 'test_heatmap_shows_the_policy',
     'find': "f'{title} - {ace_label}'", 'replace': "f'{title} - Usable Ace'"},
    {'name': 'the heatmap is labelled upside down', 'caught_by': 'test_heatmap_shows_the_policy',
     'find': 'ax.set_yticklabels(range(4, 22))', 'replace': 'ax.set_yticklabels(range(21, 3, -1))'},
    {'name': "the DQN's actions are matched to the wrong states",
     'caught_by': 'test_dqn_table_holds_the_networks_actions',
     'find': 'zip(START_STATES, sb3_actions)', 'replace': 'zip(START_STATES[::-1], sb3_actions)'},
]
