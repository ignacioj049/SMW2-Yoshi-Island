"""Pruebas de las piezas compartidas de algos/ (no necesitan ROM ni emulador; usan CartPole).

    python tests/test_algos_common.py          # o:  pytest tests/test_algos_common.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from algos import ALGOS, load_agent, own_algos  # noqa: E402
from algos.buffers import ReplayBuffer, RolloutBuffer  # noqa: E402
from algos.common import (EpisodeTracker, TBLogger, epsilon_at, linear_schedule, make_encoder,  # noqa: E402
                          next_run_dir, obs_to_tensor, real_next_obs, terminated_flags)


def reference_gae(rewards, values, dones, last_value, gamma, lam):
    """GAE directo (sumas explícitas), para un solo entorno: sirve de referencia independiente."""
    n = len(rewards)
    adv = np.zeros(n)
    for t in range(n):
        total, coef = 0.0, 1.0
        for k in range(t, n):
            nxt = last_value if k == n - 1 else values[k + 1]
            nonterm = 1.0 - dones[k]
            delta = rewards[k] + gamma * nxt * nonterm - values[k]
            total += coef * delta
            coef *= gamma * lam
            if dones[k]:
                break
        adv[t] = total
    return adv


def test_gae_matches_reference():
    rng = np.random.default_rng(0)
    n, envs = 12, 3
    rb = RolloutBuffer(n, envs, (2,), np.float32, gamma=0.97, gae_lambda=0.9)
    r, v = rng.normal(size=(n, envs)), rng.normal(size=(n, envs))
    d = (rng.random((n, envs)) < 0.2).astype(np.float32)
    last = rng.normal(size=envs)
    for t in range(n):
        rb.add(np.zeros((envs, 2)), np.zeros(envs), r[t], d[t], v[t], np.zeros(envs))
    assert rb.full
    rb.compute_gae(last)
    for e in range(envs):
        ref = reference_gae(r[:, e], v[:, e], d[:, e], last[e], 0.97, 0.9)
        assert np.allclose(rb.advantages[:, e], ref, atol=1e-5), e
    assert np.allclose(rb.returns, rb.advantages + rb.values)


def test_gae_lambda_one_is_discounted_return():
    rb = RolloutBuffer(3, 1, (1,), np.float32, gamma=0.5, gae_lambda=1.0)
    for r in (1.0, 2.0, 4.0):
        rb.add(np.zeros((1, 1)), np.zeros(1), np.array([r]), np.zeros(1), np.zeros(1), np.zeros(1))
    rb.compute_gae(np.array([8.0]))
    # retorno = 1 + 0.5*2 + 0.25*4 + 0.125*8 = 4.0 (valores 0, así que ventaja = retorno)
    assert np.isclose(rb.returns[0, 0], 4.0)


def test_rollout_batches_cover_everything_once():
    rb = RolloutBuffer(4, 2, (1,), np.float32)
    for t in range(4):
        rb.add(np.full((2, 1), t), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2))
    rb.compute_gae(np.zeros(2))
    seen = sum(len(b["obs"]) for b in rb.batches(3, np.random.default_rng(0)))
    assert seen == 8


def test_replay_buffer_circular_and_terminated():
    rb = ReplayBuffer(5, (2,), np.float32, seed=0)
    for i in range(8):
        rb.add(np.full((1, 2), i), np.full((1, 2), i + 1), np.array([i % 3]), np.array([float(i)]),
               np.array([i == 7]))
    assert len(rb) == 5 and rb.pos == 3
    batch = rb.sample(64)
    assert set(np.unique(batch["obs"][:, 0])) <= {3, 4, 5, 6, 7}          # los 3 más viejos se sobrescribieron
    assert np.all(batch["next_obs"][:, 0] == batch["obs"][:, 0] + 1)
    assert set(np.unique(batch["terminated"])) <= {0.0, 1.0}


def test_terminated_and_terminal_obs():
    dones = np.array([True, True, False])
    infos = [{"TimeLimit.truncated": True, "terminal_observation": np.array([9.0])},
             {"terminal_observation": np.array([7.0])}, {}]
    assert terminated_flags(dones, infos).tolist() == [False, True, False]     # truncado NO es muerte
    nxt = real_next_obs(np.array([[0.0], [0.0], [5.0]]), dones, infos)
    assert nxt.ravel().tolist() == [9.0, 7.0, 5.0]


def test_schedules():
    assert linear_schedule(1.0)(1.0) == 1.0 and linear_schedule(1.0)(0.5) == 0.5 and linear_schedule(1.0)(0.0) == 0.0
    assert epsilon_at(0, 100, 1.0, 0.05, 0.3) == 1.0
    assert np.isclose(epsilon_at(15, 100, 1.0, 0.05, 0.3), 0.525)
    assert epsilon_at(30, 100, 1.0, 0.05, 0.3) == 0.05 and epsilon_at(99, 100, 1.0, 0.05, 0.3) == 0.05


def test_encoder_shapes():
    import torch
    cnn = make_encoder((84, 84, 4))
    x = obs_to_tensor(np.zeros((2, 84, 84, 4), dtype=np.uint8))
    assert x.shape == (2, 4, 84, 84) and cnn(x).shape == (2, 512)
    mlp = make_encoder((4,))
    assert mlp(obs_to_tensor(np.zeros((3, 4), dtype=np.float32))).shape == (3, 64)
    assert isinstance(cnn(x), torch.Tensor)


def test_logger_and_run_dir():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    with tempfile.TemporaryDirectory() as tmp:
        assert next_run_dir(tmp, "x_s0").endswith("x_s0_1")
        d = next_run_dir(tmp, "x_s0")
        lg = TBLogger(d)
        tr = EpisodeTracker(lg)
        n = tr.update([{"episode": {"r": 3.0, "l": 10, "max_x": 500}}, {}])
        assert n == 1
        tr.log()
        lg.dump(1000)
        lg.close()
        assert next_run_dir(tmp, "x_s0").endswith("x_s0_2")
        ea = EventAccumulator(d)
        ea.Reload()
        tags = set(ea.Tags()["scalars"])
        assert {"episode/max_x", "rollout/ep_rew_mean"} <= tags


def test_train_own_and_load_agent_roundtrip():
    """Cadena completa con el agente plantilla: train_own -> .pt -> load_agent -> act (en CartPole)."""
    import train_own
    with tempfile.TemporaryDirectory() as tmp:
        train_own.main(["--algo", "random-own", "--env", "CartPole-v1", "--steps", "2000", "--seed", "1",
                        "--runs", os.path.join(tmp, "runs"), "--models", os.path.join(tmp, "models")])
        final = os.path.join(tmp, "models", "random-own_cartpole_s1_2000")
        assert os.path.exists(final + ".pt")
        assert len(os.listdir(os.path.join(tmp, "models", "ckpt"))) == 3            # 500, 1000, 1500
        agent = load_agent("random-own", final)                                    # sin extensión
        acts = agent.act(np.zeros((5, 4), dtype=np.float32), deterministic=False)
        assert acts.shape == (5,) and set(acts.tolist()) <= {0, 1}
        assert agent.set_eval_epsilon(0.05) is None and agent.eval_epsilon == 0.05


def test_sb3_adapter():
    """El adaptador de SB3 ofrece la misma interfaz (se omite si SB3 no está instalado)."""
    try:
        import gymnasium as gym
        from stable_baselines3 import DQN, PPO
    except ImportError:
        print("  (omitida: SB3 no instalado)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        env = gym.make("CartPole-v1")
        ppo = PPO("MlpPolicy", env, n_steps=64, batch_size=32, device="cpu")
        ppo.learn(64)
        ppo.save(os.path.join(tmp, "ppo_m"))
        dqn = DQN("MlpPolicy", env, buffer_size=200, learning_starts=10, device="cpu")
        dqn.learn(50)
        dqn.save(os.path.join(tmp, "dqn_m"))
        a = load_agent("ppo", os.path.join(tmp, "ppo_m"))
        b = load_agent("dqn", os.path.join(tmp, "dqn_m"))
        obs = np.zeros((2, 4), dtype=np.float32)
        assert a.act(obs).shape == (2,) and b.act(obs, deterministic=True).shape == (2,)
        assert a.set_eval_epsilon(0.05) is None
        assert b.set_eval_epsilon(0.05) is not None and b.model.exploration_rate == 0.05


def test_registry():
    assert set(own_algos()) >= {"ppo-own", "dqn-own", "qrdqn-own", "random-own"}
    assert set(ALGOS) >= {"ppo", "dqn", "qrdqn", "ppo-own", "dqn-own", "qrdqn-own"}


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} pruebas pasaron")
