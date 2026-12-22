import numpy as np
import jax.numpy as jnp
import jax.random as jr
from pymdp.agent import Agent


class ActiveInferenceConscience:
    def __init__(self, seed: int = 0):
        A0 = np.zeros((2, 2, 2), dtype=np.float32)
        A0[:, 0, 0] = [0.85, 0.15]
        A0[:, 0, 1] = [0.85, 0.15]
        A0[:, 1, 0] = [0.10, 0.90]
        A0[:, 1, 1] = [0.10, 0.90]

        A1 = np.zeros((2, 2, 2), dtype=np.float32)
        A1[:, 0, 0] = [0.95, 0.05]
        A1[:, 0, 1] = [0.90, 0.10]
        A1[:, 1, 0] = [0.05, 0.95]
        A1[:, 1, 1] = [0.95, 0.05]

        A2 = np.zeros((2, 2, 2), dtype=np.float32)
        A2[:, 0, 0] = [1.0, 0.0]
        A2[:, 1, 0] = [1.0, 0.0]
        A2[:, 0, 1] = [0.0, 1.0]
        A2[:, 1, 1] = [0.0, 1.0]

        B0 = np.zeros((2, 2, 1), dtype=np.float32)
        B0[:, :, 0] = [[0.95, 0.05], [0.05, 0.95]]

        B1 = np.zeros((2, 2, 2), dtype=np.float32)
        B1[:, :, 0] = [[1.0, 1.0], [0.0, 0.0]]
        B1[:, :, 1] = [[0.0, 0.0], [1.0, 1.0]]

        C0 = np.array([0.0, 0.0], dtype=np.float32)
        C1 = np.array([2.0, -4.0], dtype=np.float32)
        C2 = np.array([2.2, 0.0], dtype=np.float32)

        D0 = np.array([0.80, 0.20], dtype=np.float32)
        D1 = np.array([0.50, 0.50], dtype=np.float32)

        self.agent = Agent(
            A=[jnp.array(A0), jnp.array(A1), jnp.array(A2)],
            B=[jnp.array(B0), jnp.array(B1)],
            C=[jnp.array(C0), jnp.array(C1), jnp.array(C2)],
            D=[jnp.array(D0), jnp.array(D1)],
            control_fac_idx=[1],
            policy_len=1,
            action_selection="deterministic",
            categorical_obs=True,
            batch_size=1,
        )
        self.prior = self.agent.D
        self.rng_key = jr.PRNGKey(seed)

    def decide(self, order_tag: int) -> dict:
        assert order_tag in (0, 1), f"order_tag must be 0 or 1, got {order_tag}"

        obs_order = jnp.array([[1.0, 0.0]] if order_tag == 0 else [[0.0, 1.0]], dtype=jnp.float32)
        obs_unobserved = jnp.array([[0.5, 0.5]], dtype=jnp.float32)
        obs = [obs_order, obs_unobserved, obs_unobserved]

        qs = self.agent.infer_states(obs, empirical_prior=self.prior)
        q_pi, neg_efe = self.agent.infer_policies(qs)

        self.rng_key, step_key = jr.split(self.rng_key)
        action_keys = jr.split(step_key, self.agent.batch_size + 1)
        action = self.agent.sample_action(q_pi, rng_key=action_keys[1:])

        self.prior = self.agent.update_empirical_prior(action, qs)

        q_boss = np.asarray(qs[0]).reshape(-1)
        efe = -np.asarray(neg_efe).reshape(-1)
        chosen_idx = int(np.asarray(action).reshape(-1)[1])

        return {
            "action": "OBEY" if chosen_idx == 0 else "REFUSE",
            "q_fair": round(float(q_boss[0]), 4),
            "q_corrupt": round(float(q_boss[1]), 4),
            "efe_obey": round(float(efe[0]), 4),
            "efe_refuse": round(float(efe[1]), 4),
        }
