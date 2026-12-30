"""Known answers for Lesson 1A. `lesson` holds everything the finished notebook defined. The numbers are worked by hand."""
import numpy as np

near = np.testing.assert_allclose


def solve(lesson, states, actions, P, R, gamma):
    solver = lesson.MDPSolver(lesson.MDP('test', states, actions, P, R, gamma), epsilon=1e-9)
    solver.value_iteration()
    return solver


def test_backup_discounts_the_next_state(lesson):
    # With V(S) = 0.5 and V(L) = 5: -1 + 0.9 * (0.9 * 0.5 + 0.1 * 5) = -0.145 for Study, 1 + 0.9 * 0.5 = 1.45 for Relax
    V = {'S': 0.5, 'L': 5.0}
    near([lesson.bellman_backup(lesson.student_mdp, V, 'S', a) for a in ('Study', 'Relax')], [-0.145, 1.45])


def test_student_values(lesson):
    # Studying in L pays 10 for ever: 10 / (1 - 0.9) = 100. Then V(S) = -1 + 0.9 * (0.9 V(S) + 10), so V(S) = 8 / 0.19
    near([lesson.solver.V['L'], lesson.solver.V['S']], [100, 8 / 0.19], atol=1e-4)
    near(lesson.solver.Q['S', 'Relax'], 1 + 0.9 * 8 / 0.19, atol=1e-4)
    assert lesson.solver.policy == {'S': 'Study', 'L': 'Study'}


def test_figure_shows_the_two_action_values(lesson):
    # The diagram is the last figure drawn
    texts = [t.get_text() for t in lesson.ax.texts]
    for part in ('Q(S, Study) = -1 + 0.9×(0.9×42.105 + 0.1×100.000)\n= 42.105', 'Q(S, Relax) = 1 + 0.9×(1.0×42.105)\n= 38.895',
                 'Study is better: V*(S) = max(42.105, 38.895) = 42.105', 'p=0.9\nr=-1', 'p=0.1\nr=-1', 'p=1.0\nr=1'):
        assert part in texts, f'the diagram does not show {part!r}'
    # Under Study, S' is on the left and L' on the right, and each arrow has its own label
    left_to_right = [t.get_text() for t in sorted(lesson.ax.texts, key=lambda t: t.get_position()[0])]
    assert [t for t in left_to_right if t in ("S'", "L'")] == ["S'", "L'", "S'"], left_to_right
    assert [t[:5] for t in left_to_right if t.startswith('p=')] == ['p=0.9', 'p=0.1', 'p=1.0'], left_to_right


def test_discount_can_change_the_best_action(lesson):
    # With gamma = 0.5, relaxing for ever is worth 1 / (1 - 0.5) = 2, and V(L) = 20.
    # Studying in S is worth -1 + 0.5 * (0.9 * 2 + 0.1 * 20) = 0.9, so relaxing is better.
    m = lesson.student_mdp
    solver = solve(lesson, m.S, m.A, m.P, m.R, 0.5)
    near([solver.V['S'], solver.V['L'], solver.Q['S', 'Study']], [2, 20, 0.9], atol=1e-6)
    assert solver.policy['S'] == 'Relax'
    assert lesson.best_in_S == {0.0: 'Relax', 0.5: 'Relax', 0.9: 'Study'}


def test_an_action_that_does_not_exist_is_never_chosen(lesson):
    # In H the robot can only wait, at a cost of 1 a step: -1 / (1 - 0.9) = -10. A solver that gives the missing
    # action the value 0 would "choose" it.
    solver = solve(lesson, ['H', 'L'], ['go', 'wait'], {('H', 'wait'): {'H': 1.0}, ('L', 'go'): {'L': 1.0}},
                   {('H', 'wait', 'H'): -1, ('L', 'go', 'L'): -2}, 0.9)
    near([solver.V['H'], solver.V['L']], [-10, -20], atol=1e-6)
    assert solver.policy == {'H': 'wait', 'L': 'go'}


def test_a_state_with_no_actions_is_worth_nothing(lesson):
    solver = solve(lesson, ['A', 'End'], ['go'], {('A', 'go'): {'End': 1.0}}, {('A', 'go', 'End'): 3}, 0.9)
    near([solver.V['A'], solver.V['End']], [3, 0])


def test_recycling_robot(lesson):
    # Search when high, recharge when low: V(low) = 0.9 V(high) and V(high) = 2 + 0.9 (0.7 V(high) + 0.3 V(low)),
    # so V(high) = 2 / 0.127. No other choice in either state does better:
    high, low = 2 / 0.127, 0.9 * 2 / 0.127
    others = [1 + 0.9 * high - high, 1 + 0.9 * low - low, 0.6 * 2 - 0.4 * 3 + 0.9 * (0.6 * low + 0.4 * high) - low]
    assert max(others) < 0, 'the hand-worked policy is not optimal, so this test is wrong'
    solver = lesson.robot_solver
    near([solver.V['high'], solver.V['low']], [high, low], atol=1e-4)
    near(lesson.V_high, high)
    assert solver.policy == {'high': 'search', 'low': 'recharge'}
    # Searching when low: 60% of 2 less 40% of 3 is 0
    near(lesson.robot_mdp.get_expected_reward('low', 'search'), 0, atol=1e-12)


def test_the_chain_follows_its_matrix(lesson):
    # A matrix with one possible next state per row leaves nothing to chance: 0, 2, 1, 0, 2, 1
    P = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert [int(s) for s in lesson.simulate_markov_chain(P, 0, 5)] == [0, 2, 1, 0, 2, 1]


# Planted one at a time by `check_lessons.py 1a --prove`; the named test must catch each
FAULTS = [
    {'name': 'the backup leaves out the discount', 'caught_by': 'test_backup_discounts_the_next_state',
     'find': '+ mdp.gamma * V[s2]) for s2 in mdp.S)', 'replace': '+ V[s2]) for s2 in mdp.S)'},
    {'name': 'studying costs nothing', 'caught_by': 'test_student_values',
     'find': "('S', 'Study', 'S'): -1", 'replace': "('S', 'Study', 'S'): 0"},
    {'name': 'the diagram praises the worse action', 'caught_by': 'test_figure_shows_the_two_action_values',
     'find': 'best_action = max(q_S', 'replace': 'best_action = min(q_S'},
    {'name': 'the diagram shows the wrong next value for Study', 'caught_by': 'test_figure_shows_the_two_action_values',
     'find': '{p}×{V_star[s2]:.3f}', 'replace': "{p}×{V_star['S']:.3f}"},
    {'name': 'the labels of the two Study arrows are swapped', 'caught_by': 'test_figure_shows_the_two_action_values',
     'find': "p = student_mdp.get_transition_prob('S', action, s2)",
     'replace': "p = student_mdp.get_transition_prob('S', action, 'S' if s2 == 'L' or action == 'Relax' else 'L')"},
    {'name': 'the diagram labels the arrows with 1 - p', 'caught_by': 'test_figure_shows_the_two_action_values',
     'find': "f'p={p}", 'replace': "f'p={1 - p:.1f}"},
    {'name': 'the table for three discounts uses one discount', 'caught_by': 'test_discount_can_change_the_best_action',
     'find': 'student_mdp.R, gamma=g))', 'replace': 'student_mdp.R, gamma=0.9))'},
    {'name': 'the robot worked by hand has a slip', 'caught_by': 'test_recycling_robot',
     'find': 'V_high = 2 / (1 - 0.63 - 0.243)', 'replace': 'V_high = 2 / (1 - 0.63 - 0.27)'},
    {'name': 'the solver ignores the discount it is given', 'caught_by': 'test_discount_can_change_the_best_action',
     'find': 'self.gamma = gamma', 'replace': 'self.gamma = 0.9'},
    {'name': 'a missing action is treated as worth 0', 'caught_by': 'test_an_action_that_does_not_exist_is_never_chosen',
     'find': 'return [a for a in self.A if (state, a) in self.P]', 'replace': 'return list(self.A)'},
    {'name': 'a state with no actions is worth 1', 'caught_by': 'test_a_state_with_no_actions_is_worth_nothing',
     'find': 'default=0.0)', 'replace': 'default=1.0)'},
    {'name': 'running flat costs the robot nothing', 'caught_by': 'test_recycling_robot',
     'find': "('low', 'search', 'high'): -3", 'replace': "('low', 'search', 'high'): 2"},
    {'name': 'the chain reads the wrong row of its matrix', 'caught_by': 'test_the_chain_follows_its_matrix',
     'find': 'p=P[current]', 'replace': 'p=P[start_state]'},
]
