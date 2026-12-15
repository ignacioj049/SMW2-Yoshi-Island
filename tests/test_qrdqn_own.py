"""Pruebas de QR-DQN propio. Ejecutar con python tests/test_qrdqn_own.py, sin ROM."""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from algos import build_agent, load_agent
from algos.common import make_vec_env
from algos.qrdqn_own import QRDQNAgent, quantile_huber_loss


def test_quantile_huber_loss_and_gradient_by_hand():
    predictions = torch.tensor([[0.0, 2.0]], requires_grad=True)
    targets = torch.tensor([[-0.5, 3.0]], requires_grad=True)
    # tau = (1/4, 3/4). Errores (-0.5, 3) y (-2.5, 1).
    # [(3/4 * 1/8 + 1/4 * 5/2) + (1/4 * 2 + 3/4 * 1/2)] / 2 = 51/64.
    loss = quantile_huber_loss(predictions, targets)
    torch.testing.assert_close(loss, torch.tensor(51 / 64))
    loss.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[1 / 16, -1 / 4]]))
    assert targets.grad is None


def test_actions_and_targets_use_means_and_the_correct_network():
    agent = QRDQNAgent((1,), 2, n_quantiles=2, gamma=0.5)
    with torch.no_grad():
        for net in (agent.q_net, agent.q_target):
            net[1].weight.zero_()
        # La acción 1 tiene el mayor cuantil individual, pero menor media en la red online.
        agent.q_net[1].bias.copy_(torch.tensor([3., 5., -8., 10.]))
        agent.q_target[1].bias.copy_(torch.tensor([-8., 10., 3., 5.]))
    obs = np.zeros((3, 1), dtype=np.float32)
    agent.set_eval_epsilon(0.0)
    assert np.all(agent.act(obs) == 0)
    agent.set_eval_epsilon(1.0)
    assert np.all(agent.act(obs, deterministic=True) == 0)
    batch = dict(next_obs=obs, rewards=[1., 2., 3.], terminated=[0., 1., 0.])
    targets = agent._compute_targets(batch)
    torch.testing.assert_close(targets, torch.tensor([[2.5, 3.5], [2., 2.], [4.5, 5.5]]))
    assert not targets.requires_grad


def test_image_quantiles():
    agent = QRDQNAgent((84, 84, 4), 9)
    with torch.no_grad():
        assert agent.q_net(torch.zeros(2, 4, 84, 84)).shape == (2, 9, 200)
    assert agent.act(np.zeros((2, 84, 84, 4), dtype=np.uint8), deterministic=True).shape == (2,)


def test_cartpole_training_target_copy_and_checkpoint():
    env = make_vec_env(env_id="CartPole-v1", seed=7)
    try:
        agent = build_agent("qrdqn-own", env, seed=7, buffer_size=32, batch_size=4,
                            learning_starts=2, train_freq=2, target_update_interval=9, n_quantiles=8)
        assert agent.optimizer.param_groups[0]["eps"] == 0.01 / 4
        before = agent.q_net[1].weight.detach().clone()
        agent.learn(env, 9)
        assert agent.n_updates == 3
        assert not torch.equal(agent.q_net[1].weight, before)
        for online, target in zip(agent.q_net.parameters(), agent.q_target.parameters()):
            torch.testing.assert_close(online, target)
            assert target.grad is None
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "qrdqn.pt")
            agent.save(path)
            restored = load_agent("qrdqn-own", path)
        assert restored.num_timesteps == 9 and restored.n_updates == 3
        assert restored.optimizer.state
        obs = env.reset()
        torch.testing.assert_close(agent.q_net(torch.from_numpy(obs)), restored.q_net(torch.from_numpy(obs)))
    finally:
        env.close()


if __name__ == "__main__":
    torch.set_num_threads(2)
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} pruebas pasaron")
