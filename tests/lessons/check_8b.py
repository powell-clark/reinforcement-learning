"""Known answers for Lesson 8B. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
from unittest import mock

import numpy as np
import torch

near = np.testing.assert_allclose
LOG_2PI = np.log(2 * np.pi)


def known_agent(lesson, value=10.0, mean=0.0, entropy_coeff=0.0):
    """An agent whose critic says `value` and whose actor has this mean, whatever the state, with standard deviation 1."""
    torch.manual_seed(0)
    agent = lesson.A2CAgent(3, 2, entropy_coeff=entropy_coeff)
    with torch.no_grad():
        for layer, bias in ((agent.critic.net[-1], value), (agent.actor.mean, mean)):
            layer.weight.zero_()
            layer.bias.fill_(bias)
    return agent


def step(agent, reward, terminated, action=(1.0, 2.0)):
    """One update on a batch of one transition, with gamma = 0.5. Returns the critic loss and the actor loss."""
    state = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    return agent.update([state], [np.array(action, dtype=np.float32)], [reward], [state], [terminated], gamma=0.5)


# The critic says 10. Reward 1 and a next state worth 10 give the target 1 + 0.5*10 = 6 and the TD error -4.
# At a terminal state the target is 1 and the TD error -9.
def test_only_a_terminal_state_ends_the_bootstrap(lesson):
    near(step(known_agent(lesson), 1.0, False)[0], 16, rtol=1e-5)
    near(step(known_agent(lesson), 1.0, True)[0], 81, rtol=1e-5)


def test_actor_loss(lesson):
    # Action (1, 2) under two standard normals: log pi = -(1 + 4)/2 - ln(2 pi). The TD error is -4.
    # Entropy: 1/2 ln(2 pi e) in each of the two dimensions, so 1 + ln(2 pi), subtracted with weight 0.1.
    _, loss = step(known_agent(lesson, entropy_coeff=0.1), 1.0, False)
    near(loss, -(-2.5 - LOG_2PI) * -4 - 0.1 * (1 + LOG_2PI), rtol=1e-5)


def test_losses_are_averaged_over_the_batch(lesson):
    # The step above, and action (0, 0) into a terminal state: log pi = -ln(2 pi) and a TD error of -9.
    # Critic: (16 + 81) / 2. Policy term: -((2.5 + ln 2 pi) * 4 + ln 2 pi * 9) / 2.
    agent, state = known_agent(lesson, entropy_coeff=0.1), np.zeros(3, dtype=np.float32)
    actions = [np.array(a, dtype=np.float32) for a in ((1, 2), (0, 0))]
    critic_loss, actor_loss = agent.update([state] * 2, actions, [1.0, 1.0], [state] * 2, [False, True], gamma=0.5)
    near(critic_loss, 48.5, rtol=1e-5)
    near(actor_loss, -(10 + 13 * LOG_2PI) / 2 - 0.1 * (1 + LOG_2PI), rtol=1e-5)


def test_entropy_bonus_widens_the_policy(lesson):
    # A critic of 0 and no reward leave a TD error of 0, so only the entropy term moves the actor
    agent = known_agent(lesson, value=0.0, entropy_coeff=0.1)
    step(agent, 0.0, False)
    assert (agent.actor.log_std > 0).all(), 'the policy became narrower'


def test_critic_moves_toward_the_target(lesson):
    # The critic says 10 and the target is 6. Adam's first step has the size of the learning rate, 0.001
    agent = known_agent(lesson)
    step(agent, 1.0, False)
    near(agent.critic.net[-1].bias.item(), 9.999, atol=1e-5)


def test_selected_actions(lesson):
    # Mean 5, standard deviation 1. The raw sample is kept, although LunarLander clips actions to [-1, 1]
    agent = known_agent(lesson, mean=5.0)
    state = np.zeros(3, dtype=np.float32)
    near(agent.select_action(state, deterministic=True), [5, 5])
    samples = np.array([agent.select_action(state) for _ in range(4000)])
    near(samples.mean(0), [5, 5], atol=0.1)
    near(samples.std(0), [1, 1], atol=0.1)


class CounterEnv:
    """Episodes of ten steps that end as told. Every observation is a new number, so each transition can be traced."""

    def __init__(self, terminated):
        self.terminated, self.n, self.taken = terminated, 0, []

    def reset(self, **_):
        self.n += 1
        self.length = 0
        return np.array([self.n]), {}

    def step(self, action):
        self.n += 1
        self.length += 1
        end = self.length == 10
        self.taken.append((self.n - 1, self.n, end and self.terminated))
        return np.array([self.n]), 1.0, end and self.terminated, end and not self.terminated, {}


class Recorder:
    """Stands in for the agent and keeps every batch that it is given."""

    def __init__(self):
        self.batches = []

    def select_action(self, state):
        return np.zeros(2)

    def update(self, states, actions, rewards, next_states, terminated):
        self.batches.append([(int(s[0]), int(n[0]), bool(t)) for s, n, t in zip(states, next_states, terminated)])


def test_every_step_is_trained_on_once(lesson):
    # 20 episodes of 10 steps, all shorter than a batch of 64: 200 = 3 * 64 + 8
    env, agent = CounterEnv(terminated=True), Recorder()
    returns, collected, trained = lesson.train_a2c(env, agent, num_episodes=20, batch_size=64)
    assert [len(b) for b in agent.batches] == [64, 64, 64, 8], f'batches of {[len(b) for b in agent.batches]}'
    assert sum(agent.batches, []) == env.taken, 'the transitions trained on are not the ones that were played'
    assert (collected, trained) == (200, 200) and list(returns) == [10.0] * 20


def test_time_limits_are_not_stored_as_endings(lesson):
    env, agent = CounterEnv(terminated=False), Recorder()
    lesson.train_a2c(env, agent, num_episodes=20, batch_size=64)
    assert not any(t for _, _, t in sum(agent.batches, [])), 'a time limit was stored as a terminal state'
    assert sum(agent.batches, []) == env.taken, 'the transitions trained on are not the ones that were played'


class OneStep:
    """One-step problem with a known best action: the reward falls with squared distance from (0.5, -0.5)."""
    state = np.array([0.3, -0.2, 0.5], dtype=np.float32)

    def reset(self, **_):
        return self.state, {}

    def step(self, action):
        return self.state, -float(((action - np.array([0.5, -0.5])) ** 2).sum()), True, False, {}


def test_training_finds_a_known_best_action(lesson):
    torch.manual_seed(1)
    agent = lesson.A2CAgent(3, 2, lr=3e-3)
    lesson.train_a2c(OneStep(), agent, num_episodes=16000, batch_size=64)
    near(agent.select_action(OneStep.state, deterministic=True), [0.5, -0.5], atol=0.2)


class Landing:
    """Three-step episodes that pay 2 a step and are cut by a time limit, with one leg on the ground if the seed is odd."""
    seeds = []

    def reset(self, seed=None):
        self.seeds.append(seed)
        self.odd, self.steps = seed % 2, 0
        return np.zeros(8), {}

    def step(self, action):
        self.steps += 1
        state = np.zeros(8)
        state[6] = self.odd
        return state, 2.0, False, self.steps == 3, {}

    def close(self):
        pass


def test_evaluation(lesson):
    with mock.patch.dict(lesson.evaluate.__globals__, make_env=Landing):
        returns, flying = lesson.evaluate(lambda state: np.zeros(2))
    assert Landing.seeds == list(range(1000, 1020)), 'the evaluation episodes are not the ones named in the text'
    near(returns, np.full(20, 6.0))
    assert flying == 10, f'{flying} episodes counted as still flying, where 10 have a leg on the ground and 10 do not'


def test_library_is_trained_for_the_same_steps(lesson):
    # It fills its last batch of 64, so it may take up to 63 steps more
    assert lesson.steps_trained == lesson.steps_collected
    extra = np.subtract(lesson.library_steps, lesson.steps_collected)
    assert len(extra) == 3 and (0 <= extra).all() and (extra < 64).all(), f'the library trained for {extra} more steps'


def test_library_has_our_settings(lesson):
    ours, theirs = lesson.agent, lesson.model
    layers = lambda net: [m.out_features if isinstance(m, torch.nn.Linear) else type(m).__name__ for m in net]
    assert layers(theirs.policy.mlp_extractor.policy_net) == layers(ours.actor.net), 'the actors differ'
    assert layers(theirs.policy.mlp_extractor.value_net) == layers(ours.critic.net[:-1]), 'the critics differ'
    optimizer, group = theirs.policy.optimizer, ours.actor_opt.param_groups[0]
    assert type(optimizer) is type(ours.actor_opt), 'the optimizers differ'
    for key in ('lr', 'betas', 'eps', 'weight_decay'):
        assert optimizer.param_groups[0][key] == group[key], f'{key} differs'
    # One-step advantages, neither normalised nor clipped, at update()'s own discount
    assert (theirs.ent_coef, theirs.n_steps, theirs.gamma) == (ours.entropy_coeff, lesson.batch_size, 0.99)
    assert (theirs.gae_lambda, theirs.normalize_advantage, theirs.max_grad_norm) == (0, False, float('inf'))


def test_what_the_text_says_of_the_results(lesson):
    for name, results in (('ours', lesson.agent_results), ('the library', lesson.library_results)):
        assert len(results) == 3
        for returns, flying in results:
            assert returns.mean() > lesson.random_result[0].mean(), f'{name}: a trained agent does not beat random play'
            assert flying > 10, f'{name}: a trained agent does not stay in the air'
            assert returns.max() < 100, f'{name}: a trained agent landed'
        gap = np.mean([returns.mean() for returns, _ in results]) - lesson.engines_off_result[0].mean()
        assert abs(gap) < 50, f'{name}: the average is {gap:.0f} from that of never firing an engine'
    assert lesson.engines_off_result[1] == 0, 'a lander with its engines off cannot stay in the air'


# Planted one at a time by `check_lessons.py 8b --prove`; the named test must catch each
FAULTS = [
    {'name': 'a terminal state is given a future', 'caught_by': 'test_only_a_terminal_state_ends_the_bootstrap',
     'find': 'gamma * next_values * (1 - terminated_t)', 'replace': 'gamma * next_values'},
    {'name': 'log-probabilities are averaged over action dimensions', 'caught_by': 'test_actor_loss',
     'find': 'dist.log_prob(actions_t).sum(dim=1)', 'replace': 'dist.log_prob(actions_t).mean(dim=1)'},
    {'name': 'the policy term is summed over the batch', 'caught_by': 'test_losses_are_averaged_over_the_batch',
     'find': 'actor_loss = -(log_probs * advantages).mean()', 'replace': 'actor_loss = -(log_probs * advantages).sum()'},
    {'name': 'the library trains without the entropy bonus', 'caught_by': 'test_library_has_our_settings',
     'find': 'ent_coef=0.01', 'replace': 'ent_coef=0.0'},
    {'name': 'the entropy bonus is added to the loss, which punishes exploration',
     'caught_by': 'test_entropy_bonus_widens_the_policy',
     'find': '- self.entropy_coeff * entropy', 'replace': '+ self.entropy_coeff * entropy'},
    {'name': 'the critic never takes a step', 'caught_by': 'test_critic_moves_toward_the_target',
     'find': 'self.critic_opt.step()', 'replace': 'pass'},
    {'name': 'the clipped action is stored for the update', 'caught_by': 'test_selected_actions',
     'find': 'return action.cpu().numpy()[0]', 'replace': 'return action.clamp(-1, 1).cpu().numpy()[0]'},
    {'name': 'the last part of every episode is thrown away', 'caught_by': 'test_every_step_is_trained_on_once',
     'find': '        episode_return = 0\n',
     'replace': '        episode_return = 0\n        states, actions, rewards, next_states, terminations = [], [], [], [], []\n'},
    {'name': 'a time limit is stored as a terminal state', 'caught_by': 'test_time_limits_are_not_stored_as_endings',
     'find': 'terminations.append(terminated)', 'replace': 'terminations.append(done)'},
    {'name': 'training makes good actions less likely', 'caught_by': 'test_training_finds_a_known_best_action',
     'find': 'actor_loss = -(log_probs * advantages).mean()', 'replace': 'actor_loss = (log_probs * advantages).mean()'},
    {'name': 'a lander standing on the ground is counted as flying', 'caught_by': 'test_evaluation',
     'find': 'truncated and not terminated and not left_leg and not right_leg', 'replace': 'truncated and not terminated'},
    {'name': 'the library is trained for fewer steps', 'caught_by': 'test_library_is_trained_for_the_same_steps',
     'find': 'model.learn(total_timesteps=env_steps)', 'replace': 'model.learn(total_timesteps=5000)'},
    {'name': "the library's actions are reversed when it is scored", 'caught_by': 'test_what_the_text_says_of_the_results',
     'find': 'model.predict(state, deterministic=True)[0]', 'replace': '-model.predict(state, deterministic=True)[0]'},
]
