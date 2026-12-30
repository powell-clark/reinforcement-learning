"""Known answers for Lesson 9A. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np

near = np.testing.assert_allclose


def test_clipped_objective_values(lesson):
    # Clip range 0.2. A good action gains nothing past ratio 1.2; a bad one gains nothing below 0.8,
    # but an update that made a bad action more likely is still charged in full.
    ratios = np.array([0.5, 1.0, 1.5])
    near(lesson.ppo_clip(ratios, 1.0), [0.5, 1.0, 1.2])
    near(lesson.ppo_clip(ratios, -1.0), [-0.8, -1.0, -1.5])


def test_clipped_loss_uses_probability_ratio(lesson):
    # Ratios 1.5 and 0.5 with advantages 2 and -1: min(3, 2.4) = 2.4 and min(-0.5, -0.8) = -0.8, so the loss is -0.8
    loss = lesson.PPOObjective(clip_eps=0.2).ppo_loss(np.log([0.6, 0.1]), np.log([0.4, 0.2]), np.array([2.0, -1.0]))
    near(loss, -0.8)


def test_total_loss_signs(lesson):
    # Policy loss -1 (ratio 1, advantage 1), value loss 0.5 * 4 = 2, entropy bonus 0.01 * ln 2, which is subtracted
    zero, one = np.zeros(2), np.ones(2)
    total = lesson.PPOObjective().total_loss(zero, zero, one, 3 * one, one, np.full((2, 2), 0.5))
    near(total, 1 - 0.01 * np.log(2), rtol=1e-6)


def test_kl_penalty_is_a_cost(lesson):
    # Surrogate 1, KL 0.1, beta 2: loss = -(1 - 0.2) = -0.8
    loss = lesson.AdaptiveKLPPOObjective(beta=2.0).kl_penalty_loss(np.zeros(2), np.zeros(2), np.ones(2), 0.1)
    near(loss, -0.8)


def test_beta_follows_the_measured_kl(lesson):
    # Target 0.01: halve below 0.01 / 1.5, double above 0.015, otherwise leave alone
    objective = lesson.AdaptiveKLPPOObjective(beta=1.0, target_kl=0.01)
    near([objective.update_beta(kl) for kl in (0.002, 0.03, 0.009, 0.02)], [0.5, 1.0, 1.0, 2.0])


# Planted one at a time by `check_lessons.py 9a --prove`; the named test must catch each
FAULTS = [
    {'name': 'the clipped plot takes the larger term, so nothing is ever held back', 'caught_by': 'test_clipped_objective_values',
     'find': 'return np.minimum(ratio * advantage, clipped * advantage)',
     'replace': 'return np.maximum(ratio * advantage, clipped * advantage)'},
    {'name': 'the ratio is a difference of log-probabilities', 'caught_by': 'test_clipped_loss_uses_probability_ratio',
     'find': "ratio = np.exp(log_pi_new - log_pi_old)\n        clipped",
     'replace': "ratio = log_pi_new - log_pi_old\n        clipped"},
    {'name': 'the entropy bonus is added to the loss, which punishes exploration', 'caught_by': 'test_total_loss_signs',
     'find': 'actor_loss = self.ppo_loss(log_pi_new, log_pi_old, advantages)\n        critic_loss = self.value_loss(values, returns)\n        entropy = self.entropy_bonus(probs)\n        return actor_loss + self.value_coeff * critic_loss - entropy',
     'replace': 'actor_loss = self.ppo_loss(log_pi_new, log_pi_old, advantages)\n        critic_loss = self.value_loss(values, returns)\n        entropy = self.entropy_bonus(probs)\n        return actor_loss + self.value_coeff * critic_loss + entropy'},
    {'name': 'the KL penalty rewards large policy changes', 'caught_by': 'test_kl_penalty_is_a_cost',
     'find': 'loss = -(surrogate - self.beta * kl)', 'replace': 'loss = -(surrogate + self.beta * kl)'},
    {'name': 'beta moves the wrong way', 'caught_by': 'test_beta_follows_the_measured_kl',
     'find': 'self.beta /= 2', 'replace': 'self.beta *= 2'},
]
