from ml_masterclass.probabilistic_rl.bandits import EpsilonGreedyBandit, ThompsonSamplingBandit, UCB1Bandit

def test_bandits_learn_a_deterministically_rewarded_arm():
    for strategy in [EpsilonGreedyBandit(3), UCB1Bandit(3), ThompsonSamplingBandit(3)]:
        recent = []
        for _ in range(300):
            arm = strategy.select_arm()
            strategy.update(arm, float(arm == 2))
            recent.append(arm)
        assert recent[-80:].count(2) > 55
