"""Pruebas del PPO propio (no necesitan ROM; usan CartPole).

    python tests/test_ppo_own.py          # o:  pytest tests/test_ppo_own.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from algos import load_agent  # noqa: E402
from algos.ppo_own import PPOAgent, ppo_losses  # noqa: E402


def t(*v):
    return torch.tensor(v, dtype=torch.float32)


def test_clipped_objective_by_hand():
    """Caso calculado a mano, un elemento, epsilon de recorte 0.2."""
    cases = [  # (ratio, ventaja, pérdida de política esperada)
        (1.5, +1.0, -1.2),     # ventaja >0 y ratio alto: se recorta a 1.2
        (1.5, -1.0, +1.5),     # ventaja <0 y ratio alto: gana el término sin recortar (-1.5)
        (0.5, +1.0, -0.5),     # ventaja >0 y ratio bajo: gana el sin recortar (0.5)
        (0.5, -1.0, +0.8),     # ventaja <0 y ratio bajo: se recorta a 0.8
        (1.1, +1.0, -1.1),     # dentro del rango: sin recorte
    ]
    for ratio, adv, expected in cases:
        pg, _, _, st = ppo_losses(t(np.log(ratio)), t(0.0), t(adv), t(0.0), t(0.0), t(0.5), 0.2,
                                  normalize_advantage=False)
        assert np.isclose(pg.item(), expected, atol=1e-5), (ratio, adv, pg.item(), expected)
        assert (st["clip_fraction"] == 1.0) == (abs(ratio - 1) > 0.2)


def test_value_and_entropy_losses_and_normalization():
    pg, vl, el, _ = ppo_losses(t(0.0, 0.0), t(0.0, 0.0), t(1.0, 3.0), t(1.0, 2.0), t(3.0, 2.0), t(0.4, 0.6), 0.2)
    assert np.isclose(vl.item(), 2.0)          # mean((3-1)^2, (2-2)^2) = 2
    assert np.isclose(el.item(), -0.5)         # -(media de la entropía)
    assert np.isclose(pg.item(), 0.0, atol=1e-6)   # con ratio 1, ventajas normalizadas suman 0


def test_truncated_bootstraps_but_death_does_not():
    agent = PPOAgent((4,), 2, seed=0)
    agent._values = lambda obs: np.full(len(obs), 10.0, dtype=np.float32)
    rewards = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    dones = np.array([True, True, False])
    infos = [{"TimeLimit.truncated": True, "terminal_observation": np.zeros(4, dtype=np.float32)},
             {"terminal_observation": np.zeros(4, dtype=np.float32)}, {}]
    out = agent._bootstrap_truncated(rewards, np.zeros((3, 4), dtype=np.float32), dones, infos)
    assert np.allclose(out, [1.0 + 0.99 * 10.0, 1.0, 1.0])
    assert np.allclose(rewards, [1.0, 1.0, 1.0])            # no modifica el arreglo original


def test_act_and_save_load_roundtrip():
    agent = PPOAgent((4,), 2, seed=3)
    obs = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    a = agent.act(obs, deterministic=True)
    assert a.shape == (6,) and set(a.tolist()) <= {0, 1}
    assert agent.act(obs, deterministic=False).shape == (6,)
    assert agent.set_eval_epsilon(0.05) is None and agent.set_eval_epsilon(0.05) is None
    with tempfile.TemporaryDirectory() as tmp:
        agent.num_timesteps = 1234
        agent.save(os.path.join(tmp, "m.pt"))
        loaded = load_agent("ppo-own", os.path.join(tmp, "m"))          # sin extensión
        assert loaded.num_timesteps == 1234
        assert np.array_equal(loaded.act(obs, deterministic=True), a)


def test_same_seed_same_init():
    a, b = PPOAgent((4,), 2, seed=7), PPOAgent((4,), 2, seed=7)
    c = PPOAgent((4,), 2, seed=8)
    pa, pb, pc = (torch.cat([p.flatten() for p in x.net.parameters()]) for x in (a, b, c))
    assert torch.equal(pa, pb) and not torch.equal(pa, pc)


class _Logger:
    def __init__(self):
        self.last, self.dumps = {}, 0

    def record(self, tag, v):
        self.last.setdefault(tag, []).append(float(v))

    def record_mean(self, tag, v):
        self.record(tag, v)

    def dump(self, step):
        self.dumps += 1


def test_learn_smoke_and_schedules():
    from algos.common import make_vec_env
    venv = make_vec_env(seed=0, n_envs=2, env_id="CartPole-v1")
    agent = PPOAgent.from_env(venv, seed=0, n_steps=32, batch_size=16, n_epochs=2)
    lg, calls = _Logger(), []
    agent.learn(venv, 32 * 2 * 4, logger=lg, callback=calls.append)
    venv.close()
    assert agent.num_timesteps == 256 and calls == [64, 128, 192, 256] and lg.dumps == 4
    for tag in ("train/entropy_loss", "train/policy_gradient_loss", "train/value_loss", "train/approx_kl",
                "train/learning_rate", "train/clip_range", "rollout/ep_rew_mean"):
        assert tag in lg.last, tag
        assert np.all(np.isfinite(lg.last[tag])), tag
    lr, clip = lg.last["train/learning_rate"], lg.last["train/clip_range"]
    assert lr[0] < agent.hp["lr"] and np.isclose(lr[-1], 0.0) and np.isclose(clip[-1], 0.0)   # decaen a 0
    assert all(x > y for x, y in zip(lr, lr[1:]))
    assert all(e < 0 for e in lg.last["train/entropy_loss"])                  # = -entropía


def test_cnn_path_with_image_observations():
    """Ruta de Mario: observaciones (84, 84, 4) uint8 -> NatureCNN; un entorno falso con imágenes y fin por truncamiento."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor

    class ImgEnv(gym.Env):
        observation_space = gym.spaces.Box(0, 255, (84, 84, 4), np.uint8)
        action_space = gym.spaces.Discrete(9)

        def __init__(self):
            self.t = 0

        def reset(self, seed=None, options=None):
            self.t = 0
            return self.observation_space.sample(), {}

        def step(self, a):
            self.t += 1
            return self.observation_space.sample(), float(a == 3), False, self.t >= 10, {}   # trunca cada 10 pasos

    venv = DummyVecEnv([lambda: Monitor(ImgEnv()) for _ in range(2)])
    agent = PPOAgent.from_env(venv, seed=0, n_steps=16, batch_size=16, n_epochs=1)
    lg = _Logger()
    agent.learn(venv, 16 * 2 * 2, logger=lg)
    assert agent.num_timesteps == 64 and np.all(np.isfinite(lg.last["train/value_loss"]))
    a = agent.act(venv.reset(), deterministic=True)
    assert a.shape == (2,) and a.max() < 9
    venv.close()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} pruebas pasaron")
