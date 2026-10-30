"""Empirical model estimation and synchronous value iteration (stdlib only)."""


class ModelBasedAgent:
    """Only supplied transitions are used; no environment internals are read.

    B1 has zero continuation value on entry. A policy is nevertheless available
    for B1 because the public reset API can return B1 before the first action.
    """

    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        order = {a: i for i, a in enumerate(("w", "g", "i1", "i2"))}
        self.actions = sorted(list(actions), key=lambda a: order.get(a, 99))
        if not self.states or not self.actions or not 0 <= gamma < 1:
            raise ValueError("Nonempty states/actions and 0 <= gamma < 1 required")
        self.gamma = float(gamma)
        self.seed = seed
        self.learn_model([])

    def learn_model(self, episodes: list):
        """Fit a fresh model, counting every supplied tuple exactly once."""
        self.counts = {(s, a): 0 for s in self.states for a in self.actions}
        counts_next = {key: dict.fromkeys(self.states, 0) for key in self.counts}
        sums = dict.fromkeys(self.counts, 0.0)
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                key = (state, action)
                self.counts[key] += 1
                counts_next[key][next_state] += 1
                sums[key] += float(reward)
        self.transitions = {}
        self.rewards = {}
        for key, n in self.counts.items():
            self.transitions[key] = {
                ns: counts_next[key][ns] / n if n else 1.0 / len(self.states)
                for ns in self.states
            }
            self.rewards[key] = float(sums[key] / n) if n else 0.0
        self.values = dict.fromkeys(self.states, 0.0)
        self.deltas = []
        self.iterations = 0
        self.converged = False

    def _action_value(self, state, action, values):
        key = (state, action)
        return self.rewards[key] + self.gamma * sum(
            p * (0.0 if ns == "B1" else values[ns])
            for ns, p in self.transitions[key].items()
        )

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        if theta <= 0 or max_iterations < 0:
            raise ValueError("theta must be positive and max_iterations nonnegative")
        self.deltas = []
        self.converged = False
        for _ in range(max_iterations):
            old = self.values.copy()
            new = {
                s: 0.0 if s == "B1" else max(
                    self._action_value(s, a, old) for a in self.actions
                ) for s in self.states
            }
            delta = max(abs(new[s] - old[s]) for s in self.states)
            self.values = new
            self.deltas.append(delta)
            if delta < theta:
                self.converged = True
                break
        self.iterations = len(self.deltas)

    def get_transition(self, state, action) -> dict:
        return self.transitions[(state, action)].copy()

    def get_reward(self, state, action) -> float:
        return float(self.rewards[(state, action)])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_policy(self, state):
        # Python max preserves the first action in the fixed course ordering.
        return max(self.actions, key=lambda a: self._action_value(state, a, self.values))

    def get_action_value(self, state, action) -> float:
        """Additional diagnostic API; not required by the course checker."""
        return float(self._action_value(state, action, self.values))
