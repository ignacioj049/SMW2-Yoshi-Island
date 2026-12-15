"""Prueba make_env.py con un emulador simulado y un Monitor simulado (sin ROM ni torch).

    python tests/test_make_env.py

El Monitor simulado se comporta como el de Stable-Baselines3: al terminar el episodio lee
info[clave] para cada clave de INFO_KEYS y falla (KeyError) si falta alguna.
"""
import os
import sys
import types
import json
import tempfile
from pathlib import Path

import gymnasium as gym

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from test_wrappers import MockSMW  # noqa: E402


class FakeMonitor(gym.Wrapper):
    def __init__(self, env, filename=None, info_keywords=()):
        super().__init__(env)
        self.keys = info_keywords

    def reset(self, **kw):
        self.r, self.l = 0.0, 0
        return self.env.reset(**kw)

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.r, self.l = self.r + r, self.l + 1
        if term or trunc:
            info = dict(info)
            info["episode"] = {"r": self.r, "l": self.l, **{k: info[k] for k in self.keys}}
        return obs, r, term, trunc, info


def install_stubs(**mock_kwargs):
    retro = types.ModuleType("stable_retro")
    retro.make = lambda game, render_mode=None: MockSMW(**mock_kwargs)
    sb3 = types.ModuleType("stable_baselines3")
    common = types.ModuleType("stable_baselines3.common")
    mon = types.ModuleType("stable_baselines3.common.monitor")
    mon.Monitor = FakeMonitor
    sys.modules.update({"stable_retro": retro, "stable_baselines3": sb3,
                        "stable_baselines3.common": common, "stable_baselines3.common.monitor": mon})
    sys.modules.pop("make_env", None)
    import make_env
    return make_env


def run_episode(env, action=1, limit=3000):
    env.reset()
    for _ in range(limit):
        _, _, term, trunc, info = env.step(action)
        if term or trunc:
            return info
    raise AssertionError("el episodio no terminó")


def test_default_env_and_monitor_keys():
    mk = install_stubs(rescue_t=140)
    env = mk.make_env("balanced", seed=0, preprocess=True)
    assert env.observation_space.shape == (84, 84, 1)
    info = run_episode(env)
    ep = info["episode"]
    for k in mk.INFO_KEYS:
        assert k in ep, f"falta {k} en el episodio"
    print(f"ok  make_env v{mk.ENV_VERSION}: Monitor recibe todas las claves {mk.INFO_KEYS}")


def test_rescue_mode_param_and_default():
    mk = install_stubs(rescue_t=140)
    assert mk.RESCUE_MODE in ("none", "bonus", "gate")
    gate = run_episode(mk.make_env("balanced", seed=0, preprocess=False, rescue_mode="gate",
                                   stall_steps=10_000, max_steps=60))
    none = run_episode(mk.make_env("balanced", seed=0, preprocess=False, rescue_mode="none",
                                   stall_steps=10_000, max_steps=60))
    assert gate["ep_rescues"] == none["ep_rescues"] == 1
    assert abs(gate["ep_r_damage"]) < 1e-6 and abs(none["ep_r_damage"] - (-5.0)) < 1e-6
    print(f"ok  rescue_mode se aplica (gate: riesgo {gate['ep_r_damage']:.1f}; none: {none['ep_r_damage']:.1f}); "
          f"por defecto: {mk.RESCUE_MODE}")


def test_profiles_exist():
    mk = install_stubs()
    for p in ("speed", "balanced", "cautious"):
        mk.make_env(p, seed=0, preprocess=False)
    print("ok  perfiles speed / balanced / cautious")


def test_detector_uses_active_integration():
    mk = install_stubs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.json"
        mk.retro.data = types.SimpleNamespace(get_file_path=lambda game, name: str(path))
        for detector, info in (("health", {}), ("sram", {"baby_state": {"type": "<u2"}})):
            path.write_text(json.dumps({"info": info}))
            assert mk.baby_detector_in_use() == detector
    print("ok  el detector registrado corresponde a la integracion activa")


def _find(env, cls_name):
    while env is not None:
        if type(env).__name__ == cls_name:
            return env
        env = getattr(env, "env", None)
    raise AssertionError(f"no encontré {cls_name}")


def test_rescue_thresholds_scale_with_frame_skip():
    mk = install_stubs()
    agent = _find(mk.make_env("balanced", seed=0, preprocess=False, frame_skip=4), "BabyMarioRescue")
    human = _find(mk.make_env("balanced", seed=0, preprocess=False, frame_skip=1), "BabyMarioRescue")
    assert (agent.stable_steps, agent.max_lost_steps) == (12, 300), "con frame_skip=4 no debe cambiar nada (v1.1)"
    assert (human.stable_steps, human.max_lost_steps) == (48, 1200)
    assert mk.baby_detector_in_use() in ("sram", "health", "desconocido")
    print("ok  umbrales del detector: 12/300 pasos con frame_skip=4 (igual que v1.1) y 48/1200 con frame_skip=1")


if __name__ == "__main__":
    test_default_env_and_monitor_keys()
    test_rescue_mode_param_and_default()
    test_profiles_exist()
    test_detector_uses_active_integration()
    test_rescue_thresholds_scale_with_frame_skip()
    print("\nTodas las pruebas pasaron.")
