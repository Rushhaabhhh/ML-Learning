from ml_masterclass.probabilistic_rl.mdp_rl import GridWorldMDP, q_learning, sarsa, value_iteration

def test_gridworld_algorithms_value_a_path_to_the_goal():
    env = GridWorldMDP()
    values = value_iteration(env)
    assert values[(2,3)] > values[(0,0)] > 0
    assert max(q_learning(env)[(0,0)]) > 0
    assert max(sarsa(env)[(0,0)]) > 0
