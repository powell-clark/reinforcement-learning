"""Known answers for Lesson 9B. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np
import torch

near = np.testing.assert_allclose

# Three steps with gamma = lambda = 0.5, so the trace decays by 0.25 a step.
# The deltas are 1 + 0.5*2 - 1 = 1,  1 + 0.5*3 - 2 = 0.5,  5 + 0.5*4 - 3 = 4.
VALUES, NEXT_VALUES, REWARDS = [1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [1, 1, 5]


def gae(lesson, terminated, ended):
    return lesson.compute_gae(VALUES, NEXT_VALUES, REWARDS, terminated, ended, gamma=0.5, lambda_=0.5)


def test_gae_within_one_episode(lesson):
    # A2 = 4, A1 = 0.5 + 0.25*4 = 1.5, A0 = 1 + 0.25*1.5 = 1.375. The last step bootstraps from V(s_3) = 4.
    advantages, _ = gae(lesson, [False] * 3, [False] * 3)
    near(advantages, [1.375, 1.5, 4.0])


def test_value_targets_come_from_raw_advantages(lesson):
    advantages, targets = gae(lesson, [False] * 3, [False] * 3)
    near(targets, [2.375, 3.5, 7.0])
    near(targets, advantages + np.array(VALUES))


def test_time_limit_cuts_the_trace_but_keeps_the_bootstrap(lesson):
    # Cut off after step 1: A1 = 0.5 with nothing from step 2, A0 = 1 + 0.25*0.5
    advantages, _ = gae(lesson, [False] * 3, [False, True, False])
    near(advantages, [1.125, 0.5, 4.0])


def test_terminal_state_is_worth_nothing(lesson):
    # Really over after step 1: delta_1 = 1 - 2 = -1, A0 = 1 - 0.25
    advantages, _ = gae(lesson, [False, True, False], [False, True, False])
    near(advantages, [0.75, -1.0, 4.0])


def test_action_log_probability(lesson):
    # The density of the raw sample, summed over the action's dimensions
    torch.manual_seed(1)
    agent = lesson.PPOAgent(3, 2)
    state = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    with torch.no_grad():
        mean, std = [x.cpu().numpy().ravel() for x in agent.actor(torch.tensor(state).unsqueeze(0).to(lesson.device))]
    for _ in range(20):
        action, log_prob = agent.select_action(state)
        expected = -0.5 * ((action - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)
        near(log_prob, expected.sum(), rtol=1e-4)


def test_update_optimises_the_clipped_objective(lesson):
    # One full-batch step. Old log-probabilities are set so that the ratios are 1.5, 0.5, 1.5 and 0.5. With
    # advantages 1, 1, -1, -1 the kept terms are 1.2, 0.5, -1.5 and -0.8, whose mean is -0.15.
    torch.manual_seed(2)
    agent = lesson.PPOAgent(3, 2, entropy_coeff=0.01)
    states = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
    actions = np.array([[0.5, -0.5], [2.0, 0.1], [-1.5, 0.3], [0.0, 1.0]], dtype=np.float32)
    s = torch.tensor(states).to(lesson.device)
    with torch.no_grad():
        mean, std = agent.actor(s)
        dist = torch.distributions.Normal(mean, std)
        now = dist.log_prob(torch.tensor(actions).to(lesson.device)).sum(1).cpu().numpy()
        entropy = 2 * 0.5 * np.log(2 * np.pi * np.e)        # two dimensions, standard deviation 1
        values = agent.critic(s).cpu().numpy()
    old = now - np.log([1.5, 0.5, 1.5, 0.5])
    actor_loss, critic_loss = agent.update(states, actions, old, values + 2.0, np.array([1.0, 1.0, -1.0, -1.0]),
                                           epochs=1, batch_size=4)
    near(actor_loss, 0.15 - 0.01 * entropy, rtol=1e-3)
    near(critic_loss, 4.0, rtol=1e-4)


def test_rollout_keeps_real_transitions(lesson):
    # Read from the last rollout. HalfCheetah never terminates; it is cut off every 1000 steps.
    ended = np.array(lesson.episode_ends)
    assert len(ended) == lesson.timesteps_per_batch, 'the rollout is not one batch long'
    assert ended.any() and not np.any(lesson.terminateds), 'time limits are missing, or recorded as terminations'
    follows = np.all(lesson.next_states[:-1] == lesson.states[1:], axis=1)
    np.testing.assert_array_equal(follows, ~ended[:-1],
                                  'the next state must be the real one, never the first after a reset')


def test_rollout_stores_the_unclipped_sample(lesson):
    # The standard deviation is near 1 on limits of [-1, 1], so many raw samples lie outside
    raw = np.abs(np.array(lesson.actions))
    assert raw.max() > 1.0, 'the stored actions were clipped, so their log-probabilities are wrong'
    assert np.abs(lesson.env_action).max() <= 1.0, 'the environment was sent an action outside its limits'


def test_update_learns_a_known_best_action(lesson):
    # One-step problem whose best action is known: the reward falls with squared distance from the target
    torch.manual_seed(3)
    np.random.seed(3)
    agent, target = lesson.PPOAgent(3, 2), np.array([0.5, -0.5])
    state = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    start = np.abs(agent.mean_action(state) - target).max()
    for _ in range(40):
        samples = [agent.select_action(state) for _ in range(256)]
        actions = np.array([a for a, _ in samples])
        rewards = -((actions - target) ** 2).sum(axis=1)
        agent.update(np.tile(state, (256, 1)), actions, np.array([p for _, p in samples]), rewards,
                     (rewards - rewards.mean()) / rewards.std())
    end = np.abs(agent.mean_action(state) - target).max()
    assert start > 0.3 and end < 0.15, f'the mean action is {end:.2f} from the best one, after starting {start:.2f} away'


def test_training_uses_every_step_and_the_right_advantages(lesson):
    # The score against a random policy is not tested. One run of 20480 steps cannot settle it: in this environment,
    # correct code beat random in 6 to 10 of 10 episodes depending on the seed, and code with the advantages
    # reversed managed 10 of 10 at seed 0.
    assert lesson.steps_collected == lesson.model.num_timesteps == 20480
    raw = lesson.advantages
    near(lesson.normalized_advantages, (raw - raw.mean()) / raw.std(), rtol=1e-5)


# Planted one at a time by `check_lessons.py 9b --prove`; the named test must catch each
FAULTS = [
    {'name': 'a rollout cut in mid-episode bootstraps from the wrong state', 'caught_by': 'test_gae_within_one_episode',
     'find': 'deltas = rewards + gamma * bootstrap * next_values - values',
     'replace': 'deltas = rewards + gamma * bootstrap * np.append(values[1:], values[-1]) - values'},
    {'name': 'the critic is trained on normalised advantages', 'caught_by': 'test_value_targets_come_from_raw_advantages',
     'find': 'value_targets = advantages + values',
     'replace': 'value_targets = (advantages - advantages.mean()) / (advantages.std() + 1e-8) + values'},
    {'name': 'advantages leak from one episode into the one before', 'caught_by': 'test_time_limit_cuts_the_trace_but_keeps_the_bootstrap',
     'find': 'gamma * lambda_ * trace[t] * gae', 'replace': 'gamma * lambda_ * gae'},
    {'name': 'a terminal state is given a future', 'caught_by': 'test_terminal_state_is_worth_nothing',
     'find': 'bootstrap = 1.0 - np.asarray(terminated, dtype=np.float64)', 'replace': 'bootstrap = np.ones(len(rewards))'},
    {'name': 'log-probabilities are averaged over action dimensions', 'caught_by': 'test_action_log_probability',
     'find': 'dist.log_prob(action).sum(-1)', 'replace': 'dist.log_prob(action).mean(-1)'},
    {'name': 'the update takes the larger of the two terms', 'caught_by': 'test_update_optimises_the_clipped_objective',
     'find': '-torch.min(ratio * advantages_batch', 'replace': '-torch.max(ratio * advantages_batch'},
    {'name': 'the first state after a reset is stored as the next state', 'caught_by': 'test_rollout_keeps_real_transitions',
     'find': '            state, _ = env.reset()\n', 'replace': '            state, _ = env.reset()\n            next_states[-1] = state\n'},
    {'name': 'the clipped action is stored for the update', 'caught_by': 'test_rollout_stores_the_unclipped_sample',
     'find': 'actions.append(action)', 'replace': 'actions.append(env_action)'},
    {'name': 'the actor never takes a step', 'caught_by': 'test_update_learns_a_known_best_action',
     'find': 'self.actor_opt.step()', 'replace': 'pass'},
    {'name': 'training rewards bad actions', 'caught_by': 'test_training_uses_every_step_and_the_right_advantages',
     'find': 'normalized_advantages = (advantages - advantages.mean())', 'replace': 'normalized_advantages = -(advantages - advantages.mean())'},
]
