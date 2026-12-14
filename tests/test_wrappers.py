"""Pruebas de la LÓGICA de wrappers.py con un emulador simulado (no necesita ROM ni torch).

    python tests/test_wrappers.py

No prueba el emulador real: solo que, dadas las variables de RAM esperadas,
la recompensa, el cierre de mensajes y las reglas de episodio hacen lo que dicen.
"""
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wrappers import (ACTION_SET, BabyMarioRescue, DiscreteActions, EpisodeRules, FrameSkip,
                      GrayResize, MultiRewardShaping, RandomNoopStart, SkipMessageBox)

BUTTONS = ["B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"]


class MockSMW(gym.Env):
    """Imita las variables de la integración: x avanza con RIGHT, cuadro de mensaje en t=20
    (se cierra pulsando A), moneda en t=60, golpe en t=100 (luego health baja) y muerte en 0."""
    buttons = BUTTONS

    def __init__(self, warp_at=None, hit=True, msg=True, rescue_t=None, sram=False, slow_countdown=False,
                 hit_recoil=True):
        self.observation_space = gym.spaces.Box(0, 255, (224, 256, 3), np.uint8)
        self.action_space = gym.spaces.MultiBinary(12)
        self.warp_at, self.hit, self.msg = warp_at, hit, msg
        self.hit_recoil = hit_recoil
        self.rescue_t, self.sram, self.slow = rescue_t, sram, slow_countdown     # rescate de Baby Mario

    def reset(self, seed=None, options=None):
        self.t, self.x, self.health, self.coins = 0, 7, 109, 0
        self.recoil, self.mode, self.box, self.a_frames, self.hit_t = 0, 15, 0, 0, None
        self.rescued = False
        return np.zeros((224, 256, 3), np.uint8), {}

    def step(self, a):
        a = np.asarray(a)
        if self.box:
            if a[BUTTONS.index("A")]:
                self.a_frames += 1
            if self.a_frames >= 5:
                self.box = 0
        else:
            self.t += 1
            if a[BUTTONS.index("RIGHT")]:
                self.x += 1
            if a[BUTTONS.index("LEFT")]:
                self.x = max(self.x - 1, 0)
            if self.msg and self.t == 20:
                self.box, self.a_frames = 9, 0
            if self.t == 60:
                self.coins = 1
            if self.warp_at and self.t == self.warp_at:
                self.x += 300
            if self.hit and self.t == 100:
                self.hit_t, self.recoil = self.t, 8 if self.hit_recoil else 0
            if self.hit_t and self.t > self.hit_t:
                self.recoil = max(self.recoil - 2, 0)
                if self.rescue_t and self.t >= self.rescue_t:
                    self.rescued = True
                if not self.rescued:                                  # cuenta regresiva
                    dec = (1 if self.t % 8 == 0 else 0) if self.slow else 2
                    self.health = max(self.health - dec, 0)
                elif self.t >= self.rescue_t + 10 and self.t % 2 == 0:  # tras el rescate sube
                    self.health = min(self.health + 1, 109)
                if self.health == 0:
                    self.mode = 18
        info = dict(camera_x=self.x, health=self.health, coins=self.coins, lives=3,
                    game_mode=self.mode, recoil=self.recoil, message_box=self.box,
                    red_coins=0, flowers=0)
        if self.sram:
            starting = self.t < 6 and not self.hit_t                      # nivel iniciando: Baby aún no montado
            info["baby_state"] = 0x0000 if (starting or (self.hit_t and not self.rescued)) else 0x8000
        return np.zeros((224, 256, 3), np.uint8), 0.0, False, False, info


def stack(env, rescue_mode="none", rescue_kwargs=None, **rules):
    env = SkipMessageBox(env)
    env = DiscreteActions(env)
    env = FrameSkip(env, 4)
    env = RandomNoopStart(env, seed=0)
    env = EpisodeRules(env, **rules)
    env = BabyMarioRescue(env, **(rescue_kwargs or {}))
    return MultiRewardShaping(env, rescue_mode=rescue_mode)


BIG = dict(stall_steps=10_000, max_steps=10_000)


def trace(env, n_steps, action=1):
    """Corre n pasos con una acción fija y devuelve la lista de infos."""
    env.reset()
    out = []
    for _ in range(n_steps):
        _, _, term, trunc, info = env.step(action)
        out.append(dict(info))
        if term or trunc:
            break
    return out


def run(env, policy, max_t=3000):
    env.reset()
    for t in range(max_t):
        obs, r, term, trunc, info = env.step(policy(t))
        if term or trunc:
            return t, term, trunc, info
    raise AssertionError("el episodio no terminó")


def test_action_set():
    env = DiscreteActions(MockSMW())
    assert env.action_space.n == len(ACTION_SET) == 9
    a = env.action(3)                                        # RIGHT + B
    assert a[BUTTONS.index("RIGHT")] == 1 and a[BUTTONS.index("B")] == 1 and a.sum() == 2
    assert env.action(0).sum() == 0
    right = sum("RIGHT" in c for c in ACTION_SET)
    left = sum("LEFT" in c for c in ACTION_SET)
    assert right == left == 3, "el conjunto de acciones debe ser simétrico"
    print("ok  acciones discretas y simétricas")


def test_message_box_closed():
    env = SkipMessageBox(MockSMW(hit=False))
    env.reset()
    skipped_total = 0
    for _ in range(40):
        _, _, term, trunc, info = env.step(np.zeros(12, np.int8))
        skipped_total += info["skipped"]
        assert info["message_box"] == 0, "no debe devolver el control con el cuadro abierto"
    assert skipped_total > 0
    print(f"ok  cuadro de mensaje cerrado automáticamente ({skipped_total} pasos usados)")


def test_death_and_reward():
    env = stack(MockSMW(), stall_steps=400, max_steps=3000)
    t, term, trunc, info = run(env, lambda t: 1)             # siempre DERECHA
    assert term and not trunc and info["end_reason"] == "death", info["end_reason"]
    assert info["ep_hits"] == 1, info["ep_hits"]
    assert abs(info["ep_r_damage"] - (-5 - 20)) < 1e-6, info["ep_r_damage"]
    assert info["ep_r_items"] == 1.0, info["ep_r_items"]
    assert info["ep_r_progress"] > 0
    print(f"ok  golpe (-5), muerte (-20) y moneda (+1) | episodio de {t+1} pasos")


def test_progress_only_new_maxima():
    env = stack(MockSMW(hit=False, msg=False), stall_steps=10_000, max_steps=10_000)
    _, info0 = env.reset()
    x_start = info0["camera_x"]
    maxx = x_start
    for a in [1] * 15 + [2] * 15 + [1] * 25:                 # avanzar, retroceder, avanzar de nuevo
        _, _, _, _, info = env.step(a)
        maxx = max(maxx, info["camera_x"])
    expected = (maxx - x_start) / 10
    assert abs(info["ep_r_progress"] - expected) < 1e-6, (info["ep_r_progress"], expected)
    print(f"ok  retroceder no castiga | progreso={info['ep_r_progress']:.1f} = (max_x-inicio)/10")


def test_stall():
    env = stack(MockSMW(hit=False, msg=False), stall_steps=50, max_steps=3000)
    t, term, trunc, info = run(env, lambda t: 0)             # sin acción
    assert trunc and not term and info["end_reason"] == "stall"
    assert 49 <= t <= 52, t
    print(f"ok  estancamiento a los {t+1} pasos (límite 50)")


def test_timeout():
    env = stack(MockSMW(hit=False, msg=False), stall_steps=10_000, max_steps=30)
    t, term, trunc, info = run(env, lambda t: 1)
    assert trunc and info["end_reason"] == "timeout" and t + 1 == 30
    print("ok  tope de pasos")


def test_camera_warp_not_rewarded():
    env = stack(MockSMW(hit=False, msg=False, warp_at=40), stall_steps=10_000, max_steps=100)
    env.reset()
    for _ in range(30):                                       # 120 frames: cruza el salto de t=40
        _, _, _, _, info = env.step(1)
    assert info["ep_r_progress"] < 30, f"el salto de cámara no debe premiarse ({info['ep_r_progress']})"
    print(f"ok  salto de cámara (+300 px) sin premio | progreso={info['ep_r_progress']:.1f}")


def test_gray_resize():
    env = GrayResize(MockSMW())
    obs, _ = env.reset()
    assert obs.shape == (84, 84, 1) and obs.dtype == np.uint8
    print("ok  observación 84x84x1")


def test_rescue_detected_by_health():
    infos = trace(stack(MockSMW(rescue_t=140), **BIG), 60)
    assert infos[-1]["ep_rescues"] == 1 and not infos[-1]["baby_lost"]
    assert sum(i["rescued"] for i in infos) == 1, "rescued debe ser True en un solo paso"
    first_lost = next(k for k, i in enumerate(infos) if i["baby_lost"])
    rescued_at = next(k for k, i in enumerate(infos) if i["rescued"])
    assert rescued_at > first_lost and infos[0]["baby_detector"] == "health"
    print(f"ok  rescate detectado por health: perdido en paso {first_lost}, recuperado en {rescued_at}")


def test_gate_defers_progress_then_credits():
    gate = trace(stack(MockSMW(rescue_t=140), rescue_mode="gate", **BIG), 60)
    none = trace(stack(MockSMW(rescue_t=140), rescue_mode="none", **BIG), 60)
    k = next(i for i, inf in enumerate(gate) if inf["baby_lost"]) + 5          # 5 pasos después del golpe
    assert gate[k]["ep_r_progress"] < none[k]["ep_r_progress"], "el progreso debe diferirse mientras está perdido"
    assert abs(gate[-1]["ep_r_progress"] - none[-1]["ep_r_progress"]) < 1e-6, "al rescatar se acredita lo diferido"
    print(f"ok  gate: progreso diferido ({gate[k]['ep_r_progress']:.1f} vs {none[k]['ep_r_progress']:.1f}) "
          f"y acreditado al rescatar ({gate[-1]['ep_r_progress']:.1f})")


def test_gate_forfeits_progress_if_dies():
    gate = trace(stack(MockSMW(), rescue_mode="gate", **BIG), 200)               # sin rescate: muere
    none = trace(stack(MockSMW(), rescue_mode="none", **BIG), 200)
    assert gate[-1]["end_reason"] == "death" and none[-1]["end_reason"] == "death"
    hit_k = next(i for i, inf in enumerate(gate) if inf["baby_lost"])
    assert gate[-1]["ep_r_progress"] <= gate[hit_k - 1]["ep_r_progress"] + 1e-6
    assert gate[-1]["ep_r_progress"] < none[-1]["ep_r_progress"]
    print(f"ok  gate: sin rescate se pierde el progreso posterior al golpe "
          f"({gate[-1]['ep_r_progress']:.1f} vs {none[-1]['ep_r_progress']:.1f} sin gate)")


def test_rescue_bonus_cannot_be_farmed():
    infos = trace(stack(MockSMW(rescue_t=140), rescue_mode="bonus", **BIG), 60)
    assert infos[-1]["ep_hits"] == 1 and infos[-1]["ep_rescues"] == 1
    assert abs(infos[-1]["ep_r_damage"]) < 1e-6, "golpe + rescate debe quedar en 0 neto"
    try:
        MultiRewardShaping(MockSMW(), hit_penalty=5.0, rescue_bonus=6.0)
    except AssertionError:
        pass
    else:
        raise AssertionError("rescue_bonus mayor que hit_penalty debe rechazarse")
    print("ok  golpe (-5) + rescate (+5) = 0 neto; un bonus mayor que la penalización se rechaza")


def test_rescue_mode_none_unchanged():
    a = trace(stack(MockSMW(rescue_t=140), rescue_mode="none", **BIG), 60)
    assert abs(a[-1]["ep_r_damage"] - (-5.0)) < 1e-6, "en modo none el rescate no suma nada"
    print("ok  modo none: el rescate no cambia la recompensa")


def test_timeout_releases_gate():
    env = stack(MockSMW(slow_countdown=True), rescue_mode="gate", rescue_kwargs=dict(max_lost_steps=20), **BIG)
    infos = trace(env, 60)
    assert infos[-1]["rescue_timeouts"] == 1 and infos[-1]["ep_rescues"] == 0 and not infos[-1]["baby_lost"]
    assert abs(infos[-1]["ep_r_damage"] - (-5.0)) < 1e-6, "un timeout no da bonus"
    none = trace(stack(MockSMW(slow_countdown=True), rescue_mode="none", **BIG), 60)
    assert abs(infos[-1]["ep_r_progress"] - none[-1]["ep_r_progress"]) < 1e-6, "tras el timeout se acredita el progreso"
    print("ok  seguro anti-fallo: tras 20 pasos perdido se libera el gate, sin bonus y acreditando el progreso")


def test_sram_detector():
    infos = trace(stack(MockSMW(rescue_t=140, sram=True), rescue_mode="gate", **BIG), 60)
    assert infos[0]["baby_detector"] == "sram"
    assert infos[-1]["ep_rescues"] == 1 and sum(i["rescued"] for i in infos) == 1
    assert infos[-1]["ep_lost_events"] == 1, "el estado inicial (Baby aún no montado) no debe contarse como pérdida"
    assert any(i["baby_lost"] for i in infos) and not infos[-1]["baby_lost"]
    print("ok  detector por RAM del cartucho (baby_state)")


def test_sram_counter_increase_without_rescue():
    base = MockSMW(rescue_t=140, sram=True, slow_countdown=True)
    env = stack(base, rescue_mode="gate", **BIG)
    env.reset()
    for _ in range(40):
        *_, before = env.step(1)
        if before["baby_lost"]:
            break
    assert before["baby_lost"]
    base.health += 10
    *_, after = env.step(1)
    assert after["health"] > before["health"] and after["baby_state"] == 0
    assert after["baby_lost"] and not after["rescued"]
    assert after["ep_rescues"] == 0 and after["ep_lost_events"] == 1
    assert after["ep_r_damage"] == before["ep_r_damage"]
    assert after["ep_r_progress"] == before["ep_r_progress"]
    print("ok  SRAM: subir el contador sin recuperar a Baby Mario no premia ni libera progreso")


def test_loss_without_recoil_blocks_progress_and_penalizes():
    infos = trace(stack(MockSMW(hit_recoil=False), rescue_mode="gate", **BIG), 200)
    first = next(k for k, info in enumerate(infos) if info["baby_lost_event"])
    assert all(info["recoil"] == 0 for info in infos)
    assert sum(info["baby_lost_event"] for info in infos) == 1
    assert infos[-1]["ep_lost_events"] == infos[-1]["ep_hits"] == 1
    assert infos[-1]["ep_r_damage"] == -25
    assert np.isclose(infos[-1]["ep_r_progress"], infos[first - 1]["ep_r_progress"])
    print("ok  pérdida sin recoil: un evento, penalización y progreso diferido")


def test_rescue_without_recoil_and_reset():
    env = stack(MockSMW(hit_recoil=False, rescue_t=140), rescue_mode="gate", **BIG)
    infos = trace(env, 60)
    assert infos[-1]["ep_lost_events"] == infos[-1]["ep_rescues"] == 1
    assert sum(info["rescued"] for info in infos) == 1
    assert infos[-1]["ep_r_damage"] == 0 and not infos[-1]["baby_lost"]
    _, info = env.reset()
    assert info["ep_lost_events"] == info["ep_rescues"] == 0
    assert not info["baby_lost"] and not info["baby_lost_event"]
    print("ok  rescate sin recoil y reinicio de contadores")


def test_increasing_health_does_not_create_loss():
    base = MockSMW(hit=False, msg=False)
    env = stack(base, rescue_mode="gate", **BIG)
    env.reset()
    for health in (109, 110, 115, 115):
        base.health = health
        *_, info = env.step(0)
        assert not info["baby_lost"] and info["ep_lost_events"] == 0
    print("ok  subir o mantener health no inventa pérdidas")


def test_zero_health_does_not_create_loss():
    base = MockSMW(hit=False, msg=False)
    env = stack(base, rescue_mode="gate", **BIG)
    env.reset()
    base.health = 0
    _, _, terminated, _, info = env.step(0)
    assert terminated and info["death"]
    assert info["ep_lost_events"] == info["ep_hits"] == 0
    assert info["ep_r_damage"] == -20
    print("ok  muerte con health cero no inventa una pérdida adicional")


def test_countdown_timeout_does_not_duplicate_loss():
    env = stack(MockSMW(hit_recoil=False, slow_countdown=True), rescue_mode="gate",
                rescue_kwargs=dict(max_lost_steps=20), **BIG)
    infos = trace(env, 60)
    assert infos[-1]["rescue_timeouts"] == 1
    assert infos[-1]["ep_lost_events"] == 1 and infos[-1]["ep_rescues"] == 0
    assert not infos[-1]["baby_lost"]
    print("ok  tras el seguro anti-fallo no se cuenta otra vez la misma pérdida")


def test_countdown_detection_rearms_after_timeout_recovery():
    for recovery in ((106, 106), (109,)):
        base = MockSMW(hit=False, msg=False)
        env = stack(base, rescue_mode="gate", rescue_kwargs=dict(max_lost_steps=2, stable_steps=2), **BIG)
        env.reset()
        for health in (108, 107, 106) + recovery:
            base.health = health
            *_, info = env.step(0)
        assert info["ep_lost_events"] == 1 and info["rescue_timeouts"] == 1
        assert info["ep_rescues"] == 0 and not info["baby_lost"]
        base.health = recovery[-1] - 1
        *_, info = env.step(0)
        assert info["baby_lost_event"] and info["ep_lost_events"] == 2
    print("ok  tras recuperarse del timeout se detecta una nueva pérdida")


def test_pause_after_loss_without_recoil_is_not_rescue():
    base = MockSMW(hit=False, msg=False)
    env = stack(base, rescue_mode="gate", rescue_kwargs=dict(stable_steps=2), **BIG)
    env.reset()
    for health in (108, 108, 108, 108, 107):
        base.health = health
        *_, info = env.step(1)
        assert info["baby_lost"] and info["ep_rescues"] == 0
        assert info["ep_lost_events"] == 1 and info["ep_r_progress"] == 0
    base.health = 109
    *_, info = env.step(1)
    assert info["rescued"] and info["ep_rescues"] == 1
    print("ok  pausa del contador tras una planta no se confunde con un rescate")


if __name__ == "__main__":
    test_action_set()
    test_message_box_closed()
    test_death_and_reward()
    test_progress_only_new_maxima()
    test_stall()
    test_timeout()
    test_camera_warp_not_rewarded()
    test_gray_resize()
    test_rescue_detected_by_health()
    test_gate_defers_progress_then_credits()
    test_gate_forfeits_progress_if_dies()
    test_rescue_bonus_cannot_be_farmed()
    test_rescue_mode_none_unchanged()
    test_timeout_releases_gate()
    test_sram_detector()
    test_sram_counter_increase_without_rescue()
    test_loss_without_recoil_blocks_progress_and_penalizes()
    test_rescue_without_recoil_and_reset()
    test_increasing_health_does_not_create_loss()
    test_zero_health_does_not_create_loss()
    test_countdown_timeout_does_not_duplicate_loss()
    test_countdown_detection_rearms_after_timeout_recovery()
    test_pause_after_loss_without_recoil_is_not_rescue()
    print("\nTodas las pruebas pasaron.")
