"""One-pass, sequential tabular Q-learning; no planning/RL dependencies."""

import random


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        order = {a: i for i, a in enumerate(("w", "g", "i1", "i2"))}
        self.actions = sorted(list(actions), key=lambda a: order.get(a, 99))
        if not self.states or not self.actions or not 0 <= gamma < 1:
            raise ValueError("Nonempty states/actions and 0 <= gamma < 1 required")
        if not 0 < alpha <= 1 or not 0 <= epsilon_min <= epsilon <= 1:
            raise ValueError("Invalid learning/exploration rate")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.q = {s: dict.fromkeys(self.actions, 0.0) for s in self.states}

    def learn(self, episodes: list, mode: str = "fixed"):
        """Use the given order once. mode never changes offline behavior."""
        for episode in episodes:
            for transition in episode:
                self.update(*transition)

    def update(self, state, action, reward, next_state, done: bool):
        target = float(reward)
        if not done:
            target += self.gamma * max(self.q[next_state].values())
        old = self.q[state][action]
        self.q[state][action] = (1.0 - self.alpha) * old + self.alpha * target

    def get_q_value(self, state, action) -> float:
        return float(self.q[state][action])

    def get_policy(self, state):
        return max(self.actions, key=lambda a: self.q[state][a])

    def select_action(self, state):
        """Optional online epsilon-greedy action, separate from offline learn."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_epsilon(self):
        """Called once AFTER each online episode, only in decaying mode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
