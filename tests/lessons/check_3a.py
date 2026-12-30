"""Known answers for Lesson 3A. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np

near = np.testing.assert_allclose

STATES, REWARDS = ['S0', 'S1', 'S2', 'S1', 'S3'], [0, 1, 2, -1, 10]


def test_first_visit_returns(lesson):
    # From the end: 10, then -1 + 10 = 9, 2 + 9 = 11, 1 + 11 = 12, 0 + 12 = 12. S1 keeps only its first visit, 12.
    got = lesson.returns_by_state(STATES, REWARDS, first_visit=True)
    assert got == {'S0': [12], 'S1': [12], 'S2': [11], 'S3': [10]}, got


def test_every_visit_returns(lesson):
    # The same returns, and S1 keeps both of its visits, in order. The average for S1 is 10.5.
    got = lesson.returns_by_state(STATES, REWARDS)
    assert got == {'S0': [12], 'S1': [12, 9], 'S2': [11], 'S3': [10]}, got


def test_returns_are_discounted(lesson):
    # With gamma = 1/2: 10, then -1 + 5 = 4, 2 + 2 = 4, 1 + 2 = 3, 0 + 1.5 = 1.5
    got = lesson.returns_by_state(STATES, REWARDS, gamma=0.5)
    assert got == {'S0': [1.5], 'S1': [3, 4], 'S2': [4], 'S3': [10]}, got


def test_only_every_visit_is_biased(lesson):
    # An episode lasts L steps with probability 1/2^L, and E[L] = 2. First-visit averages L. Every-visit averages
    # L(L+1)/2 over L visits, which for one episode is (L+1)/2, so 1.5 on average. For n episodes it is 2 - 1/(n+1).
    # Standard errors at 100,000 experiments: at most 0.005
    for n in (1, 2, 5, 10):
        first, every = lesson.loop_estimates(n)
        near([first.mean(), every.mean()], [2, 2 - 1 / (n + 1)], atol=0.02, err_msg=f'{n} episodes')


def test_neither_kind_of_visit_always_has_the_lower_error(lesson):
    # First-visit is an average of n independent lengths, each with variance 2, so its squared error is 2/n.
    # For one episode, every-visit has E[((L+1)/2 - 2)^2] = Var(L)/4 + (1/2)^2 = 3/4.
    error = {n: [np.mean((x - 2) ** 2) for x in lesson.loop_estimates(n)] for n in (1, 5, 10, 100)}
    near(error[1], [2, 0.75], atol=0.1)
    near([error[n][0] for n in (5, 10, 100)], [0.4, 0.2, 0.02], rtol=0.05)
    assert error[1][1] < error[1][0] and error[5][1] < error[5][0], 'every-visit is ahead for few episodes'
    assert error[10][0] < error[10][1] and error[100][0] < error[100][1], 'first-visit is ahead for more'


LEFT, RIGHT = 0, 1
PI, MU = np.array([0.9, 0.1]), np.array([0.5, 0.5])     # Ratios 1.8 for left and 0.2 for right


def test_importance_sampling_by_hand(lesson):
    # Left pays 1 and right pays 0. Ordinary divides 1.8 per left by the number of returns, 2.
    # Weighted divides it by the ratios' sum: 3.6, 2.0 or 0.4.
    actions = np.array([[LEFT, LEFT], [LEFT, RIGHT], [RIGHT, RIGHT]])
    ordinary, weighted = lesson.importance_sampling(actions, 1.0 * (actions == LEFT), PI, MU)
    near(ordinary, [1.8, 0.9, 0], atol=1e-12)
    near(weighted, [1, 0.9, 0], atol=1e-12)


def test_only_the_weighted_estimate_is_biased(lesson):
    # True value 0.9. Ordinary: mean 0.9, variance 0.81/n. Weighted, from the cases above: 0.5 for one return, and
    # 1/4 * 1 + 1/2 * 0.9 + 1/4 * 0 = 0.7 for two, with variance 1/4 + 0.81/2 - 0.49 = 0.165.
    for n, mean, variance in ((1, 0.5, 0.25), (2, 0.7, 0.165)):
        ordinary, weighted = lesson.run_experiments(n, PI, MU)
        near([ordinary.mean(), ordinary.var()], [0.9, 0.81 / n], atol=0.015)
        near([weighted.mean(), weighted.var()], [mean, variance], atol=0.01)
    ordinary, weighted = lesson.run_experiments(100, PI, MU)
    near([ordinary.mean(), weighted.mean()], [0.9, 0.9], atol=0.005)
    assert weighted.var() < ordinary.var() / 10, 'weighting should cut the variance here'


def test_zero_ratios_give_zero(lesson):
    # A target that always goes left, and data in which right was taken every time: 0/0 is set to 0
    ordinary, weighted = lesson.importance_sampling(np.array([[RIGHT, RIGHT]]), np.array([[0.0, 0.0]]),
                                                    np.array([1.0, 0.0]), MU)
    assert ordinary.tolist() == [0] and weighted.tolist() == [0], (ordinary, weighted)


# Planted one at a time by `check_lessons.py 3a --prove`; the named test must catch each
FAULTS = [
    {'name': 'first-visit keeps every visit', 'caught_by': 'test_first_visit_returns',
     'find': 'if not first_visit or states[t] not in states[:t]:', 'replace': 'if True:'},
    {'name': 'every-visit skips repeats', 'caught_by': 'test_every_visit_returns',
     'find': 'if not first_visit or states[t] not in states[:t]:', 'replace': 'if states[t] not in states[:t]:'},
    {'name': 'the discount is left out', 'caught_by': 'test_returns_are_discounted',
     'find': 'G = rewards[t] + gamma * G', 'replace': 'G = rewards[t] + G'},
    {'name': 'every-visit is made to look unbiased', 'caught_by': 'test_only_every_visit_is_biased',
     'find': 'every = (steps * (steps + 1) / 2).sum(axis=1) / steps.sum(axis=1)', 'replace': 'every = first'},
    {'name': 'every-visit is made to look better at every length',
     'caught_by': 'test_neither_kind_of_visit_always_has_the_lower_error',
     'find': 'every = (steps * (steps + 1) / 2).sum(axis=1) / steps.sum(axis=1)', 'replace': 'every = 2 + (first - 2) / 2'},
    {'name': 'the two estimators are swapped', 'caught_by': 'test_importance_sampling_by_hand',
     'find': 'return ordinary, weighted', 'replace': 'return weighted, ordinary'},
    {'name': 'the ratio is upside down', 'caught_by': 'test_only_the_weighted_estimate_is_biased',
     'find': 'target[actions] / behavior[actions]', 'replace': 'behavior[actions] / target[actions]'},
    {'name': 'zero ratios give no number', 'caught_by': 'test_zero_ratios_give_zero',
     'find': 'np.divide(weighted_sum, total, out=np.zeros_like(total), where=total > 0)',
     'replace': 'weighted_sum / total'},
]
