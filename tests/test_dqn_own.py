import os
import sys
import tempfile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from algos import load_agent
from algos.dqn_own import DQNAgent


class OneStepEnv(gym.Env):
    def __init__(self, truncated=False):
        self.observation_space = gym.spaces.Box(-10, 10, (1,), np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.truncated = truncated

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([-5.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([3.0], dtype=np.float32), 2.0, not self.truncated, self.truncated, {}


def small_agent(**hp):
    return DQNAgent((1,), 2, buffer_size=100, **hp)


def constant_q(net, values):
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[-1].bias.copy_(torch.tensor(values))


def test_bootstrap_uses_terminal_observation_and_only_terminated():
    for truncated in (False, True):
        env = DummyVecEnv([lambda: OneStepEnv(truncated)])
        agent = small_agent(gamma=0.5)
        agent.q_target = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            agent.q_target.weight.copy_(torch.tensor([[1.0], [2.0]]))
        agent.learn(env, 1)
        batch = agent.replay_buffer.sample(1)
        assert batch["next_obs"].item() == 3.0
        assert bool(batch["terminated"].item()) == (not truncated)
        expected = 5.0 if truncated else 2.0
        torch.testing.assert_close(agent._compute_targets(batch), torch.tensor([expected]))
        env.close()


def test_actions_are_greedy_or_exploratory_and_reproducible():
    a, b = small_agent(seed=17), small_agent(seed=17)
    for agent in (a, b):
        constant_q(agent.q_net, [0.0, 5.0])
        agent.set_eval_epsilon(1.0)
    obs = np.zeros((256, 1), dtype=np.float32)
    assert np.all(a.act(obs, deterministic=True) == 1)
    actions = a.act(obs)
    assert set(actions) == {0, 1} and actions.dtype == np.int64
    assert np.array_equal(actions, b.act(obs))
    a.set_eval_epsilon(0.0)
    assert np.all(a.act(obs) == 1)


def test_huber_update_warmup_frequency_target_copy_and_callback():
    env = DummyVecEnv([OneStepEnv])
    agent = small_agent(learning_starts=2, train_freq=2, gradient_steps=2,
                        target_update_interval=5, lr=0.1, gamma=0.5)
    constant_q(agent.q_net, [0.0, 0.0])
    constant_q(agent.q_target, [8.0, 8.0])
    seen = []

    def checkpoint(step):
        seen.append(step)
        if step <= 3:
            assert agent.n_updates == 0
        if step == 4:
            assert agent.n_updates == 2
            assert torch.any(agent.q_net[-1].bias > 0)
            torch.testing.assert_close(agent.q_target[-1].bias, torch.tensor([8.0, 8.0]))
        if step == 5:
            for online, target in zip(agent.q_net.parameters(), agent.q_target.parameters()):
                torch.testing.assert_close(online, target)

    assert agent.learn(env, 5, callback=checkpoint) is agent
    assert seen == [1, 2, 3, 4, 5]
    assert agent.exploration_rate == agent.hp["eps_final"]
    assert all(p.grad is None for p in agent.q_target.parameters())
    env.close()


def test_huber_loss_matches_hand_calculation():
    env = DummyVecEnv([OneStepEnv])
    agent = small_agent(learning_starts=100)
    constant_q(agent.q_net, [0.0, 0.0])
    agent.learn(env, 1)
    assert np.isclose(agent._train_step(), 1.5)
    env.close()


def test_image_input_and_single_environment_requirement():
    agent = DQNAgent((84, 84, 4), 9, buffer_size=10)
    actions = agent.act(np.zeros((2, 84, 84, 4), dtype=np.uint8), deterministic=True)
    assert actions.shape == (2,) and np.all((0 <= actions) & (actions < 9))
    env = DummyVecEnv([OneStepEnv, OneStepEnv])
    try:
        small_agent().learn(env, 1)
    except ValueError as error:
        assert "n_envs=1" in str(error)
    else:
        raise AssertionError("debe rechazar más de un entorno")
    finally:
        env.close()


def test_cartpole_train_save_load_and_tensorboard():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import train_own

    with tempfile.TemporaryDirectory() as tmp:
        runs, models = os.path.join(tmp, "runs"), os.path.join(tmp, "models")
        train_own.main(["--algo", "dqn-own", "--env", "CartPole-v1", "--steps", "2200",
                        "--buffer", "500", "--runs", runs, "--models", models])
        path = os.path.join(models, "dqn-own_cartpole_s0_2200")
        agent = load_agent("dqn-own", path)
        assert agent.num_timesteps == 2200 and agent.n_updates == 50
        assert len(os.listdir(os.path.join(models, "ckpt"))) == 3
        obs = np.zeros((4, 4), dtype=np.float32)
        copy_path = os.path.join(tmp, "copy.pt")
        agent.save(copy_path)
        restored = load_agent("dqn-own", copy_path)
        for net in ("q_net", "q_target"):
            for a, b in zip(getattr(agent, net).parameters(), getattr(restored, net).parameters()):
                torch.testing.assert_close(a, b)
        assert len(restored.optimizer.state) > 0
        agent.set_eval_epsilon(1.0)
        restored.set_eval_epsilon(1.0)
        assert np.array_equal(agent.act(obs), restored.act(obs))
        assert np.array_equal(agent.act(obs, True), restored.act(obs, True))
        ea = EventAccumulator(os.path.join(runs, "dqn-own_cartpole_s0_1"))
        ea.Reload()
        assert {"train/loss", "train/n_updates", "rollout/exploration_rate", "rollout/ep_rew_mean"} <= set(ea.Tags()["scalars"])
        assert ea.Scalars("train/n_updates")[-1].value == 50


if __name__ == "__main__":
    torch.set_num_threads(2)
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} pruebas pasaron")
