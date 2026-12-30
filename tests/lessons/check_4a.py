"""Known answers for Lesson 4A. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np

near = np.testing.assert_allclose


def test_only_bootstrapping_adds_bias_and_only_sampling_adds_variance(lesson):
    # Both ends of the chart: DP, which averages over the model, comes first and MC, which uses real returns, last
    assert np.ravel(lesson.variance)[0] == 0, 'a DP backup is an average, so it has no sampling variance'
    assert np.ravel(lesson.bias_sq)[-1] == 0, 'a complete return does not use V, so it is unbiased'


def test_targets_from_a_fair_guess(lesson):
    # From E, true value 5/6, with V(D) = 1/2. TD is 1 or 1/2: mean 3/4, variance 1/16, bias 3/4 - 5/6 = -1/12.
    # MC is 1 with probability 5/6: variance 5/6 * 1/6 = 5/36.
    stats = lesson.target_stats(0.5)
    near(stats['DP'], [1 / 144, 0])
    near(stats['TD'], [1 / 144, 1 / 16])
    near(stats['MC'], [0, 5 / 36], atol=1e-12)


def test_targets_from_a_bad_guess(lesson):
    # With V(D) = 0, TD is 1 or 0: mean 1/2, variance 1/4, bias 1/2 - 5/6 = -1/3. MC does not change.
    stats = lesson.target_stats(0.0)
    near(stats['DP'], [1 / 9, 0])
    near(stats['TD'], [1 / 9, 1 / 4])
    near(stats['MC'], [0, 5 / 36], atol=1e-12)


def test_sampled_targets_agree(lesson):
    # Standard errors at 40,000 samples: 0.0013 for TD and 0.0019 for MC
    td, mc = lesson.sample_targets(0.5, n=40000, seed=1)
    near(td.mean(), 3 / 4, atol=0.006)
    near(mc.mean(), 5 / 6, atol=0.009)
    near(mc.var(), 5 / 36, atol=0.006)


# Planted one at a time by `check_lessons.py 4a --prove`; the named test must catch each
FAULTS = [
    {'name': 'the DP target is given sampling variance',
     'caught_by': 'test_only_bootstrapping_adds_bias_and_only_sampling_adds_variance',
     'find': "'DP': ((expected - truth) ** 2, 0.0)", 'replace': "'DP': ((expected - truth) ** 2, td_outcomes.var())"},
    {'name': 'TD is called unbiased', 'caught_by': 'test_targets_from_a_fair_guess',
     'find': "'TD': ((expected - truth) ** 2, td_outcomes.var())", 'replace': "'TD': (0.0, td_outcomes.var())"},
    {'name': 'the guess for V is ignored', 'caught_by': 'test_targets_from_a_bad_guess',
     'find': 'td_outcomes = np.array([1.0, v_d])', 'replace': 'td_outcomes = np.array([1.0, 0.5])'},
    {'name': 'the walk is not fair', 'caught_by': 'test_sampled_targets_agree',
     'find': 'rng.random() < 0.5', 'replace': 'rng.random() < 0.6'},
]
