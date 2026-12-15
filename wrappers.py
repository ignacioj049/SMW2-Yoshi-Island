"""Wrappers del entorno SuperMarioWorld2-Snes-v0.

Orden de aplicación (ver make_env.py):
  SkipMessageBox -> DiscreteActions -> FrameSkip -> RandomNoopStart
  -> EpisodeRules -> MultiRewardShaping -> GrayResize
"""
import cv2
import gymnasium as gym
import numpy as np

DEATH_MODES = {0x11, 0x12}   # 0x12 verificado (muerte por cuenta regresiva); 0x11 SIN VERIFICAR
CLEAR_MODES = {0x10}         # cinemática de victoria: SIN VERIFICAR (nunca la hemos visto)

# 3 acciones hacia la derecha, 3 hacia la izquierda, 3 neutras (sin sesgo)
ACTION_SET = [
    [],                  # 0 sin acción
    ["RIGHT"],           # 1
    ["LEFT"],            # 2
    ["RIGHT", "B"],      # 3 salto a la derecha
    ["LEFT", "B"],       # 4 salto a la izquierda
    ["RIGHT", "Y"],      # 5 lengua a la derecha
    ["LEFT", "Y"],       # 6 lengua a la izquierda
    ["B"],               # 7 salto en el sitio
    ["Y"],               # 8 lengua en el sitio
]


class SkipMessageBox(gym.Wrapper):
    """Cierra los cuadros de mensaje pulsando A (opera sobre los 12 botones originales)."""

    def __init__(self, env, max_skip_steps=600):
        super().__init__(env)
        self.max_skip_steps = max_skip_steps
        n = env.action_space.n
        buttons = env.unwrapped.buttons
        self._noop = np.zeros(n, dtype=np.int8)
        self._press_a = self._noop.copy()
        self._press_a[buttons.index("A")] = 1

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        skipped = 0
        while (info.get("message_box", 0) != 0
               and not (terminated or truncated)
               and skipped < self.max_skip_steps):
            a = self._press_a if (skipped % 10) < 3 else self._noop   # 3 pulsado, 7 suelto
            obs, r, terminated, truncated, info = self.env.step(a)
            reward += r
            skipped += 1
        if skipped >= self.max_skip_steps:
            truncated = True                                          # seguro anti-bucle
        info["skipped"] = skipped
        return obs, reward, terminated, truncated, info


class DiscreteActions(gym.ActionWrapper):
    """Discrete(9) -> arreglo de 12 botones."""

    def __init__(self, env, combos=None):
        super().__init__(env)
        combos = ACTION_SET if combos is None else combos
        buttons = env.unwrapped.buttons
        self._actions = []
        for combo in combos:
            a = np.zeros(len(buttons), dtype=np.int8)
            for b in combo:
                a[buttons.index(b)] = 1
            self._actions.append(a)
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def action(self, act):
        return self._actions[int(act)]


class FrameSkip(gym.Wrapper):
    """Repite cada acción `skip` frames y suma la recompensa."""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total = 0.0
        for _ in range(self.skip):
            obs, r, terminated, truncated, info = self.env.step(action)
            total += r
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


class RandomNoopStart(gym.Wrapper):
    """Al resetear, ejecuta entre 1 y max_noops pasos sin acción (rompe el determinismo)."""

    def __init__(self, env, max_noops=15, seed=None):
        super().__init__(env)
        self.max_noops = max_noops
        self.rng = np.random.default_rng(seed)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(int(self.rng.integers(1, self.max_noops + 1))):
            obs, r, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class EpisodeRules(gym.Wrapper):
    """Termina al morir/ganar; trunca por estancamiento o por tiempo.

    Estas reglas deben ser IDÉNTICAS para todos los algoritmos.
    Saltos de cámara (al cruzar a otra sala, camera_x pasa p. ej. de 1280 a 0): se reubica la referencia de
    progreso para no contar un falso estancamiento y se cuentan en info["ep_warps"]. max_x es el mayor
    camera_x visto en el episodio (no se reinicia con el salto).
    """

    def __init__(self, env, max_steps=2000, stall_steps=400, stall_px=2, max_dx=64):
        super().__init__(env)
        self.max_steps = max_steps
        self.stall_steps = stall_steps
        self.stall_px = stall_px
        self.max_dx = max_dx

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._t = 0
        x0 = info.get("camera_x", 0)
        self._best_x = self._prev_x = self._max_seen = x0
        self._last_progress_t = 0
        self._warps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        mode = info.get("game_mode")
        death = (mode in DEATH_MODES) or (info.get("health", 1) == 0)
        clear = mode in CLEAR_MODES
        info["death"], info["level_clear"] = death, clear

        x = info.get("camera_x", 0)
        if abs(x - self._prev_x) > self.max_dx:      # salto de cámara: otra sala, tubería, etc.
            self._warps += 1
            self._best_x = x
            self._last_progress_t = self._t
        elif x >= self._best_x + self.stall_px:
            self._best_x = x
            self._last_progress_t = self._t
        self._prev_x = x
        self._max_seen = max(self._max_seen, x)
        info["max_x"] = self._max_seen
        info["ep_warps"] = self._warps

        reason = None
        if death:
            terminated, reason = True, "death"
        elif clear:
            terminated, reason = True, "clear"
        elif self._t - self._last_progress_t >= self.stall_steps:
            truncated, reason = True, "stall"
        elif self._t >= self.max_steps:
            truncated, reason = True, "timeout"
        elif truncated:
            reason = "other"
        info["end_reason"] = reason
        return obs, reward, terminated, truncated, info


# Estado de Baby Mario en la RAM del cartucho ($7001B2), SOLO si la variable está disponible:
BABY_LOST_STATES = {0x0000, 0x4000}   # 0x0000 flotando y llorando; 0x4000 capturado. (0x8000 = sobre Yoshi)


class BabyMarioRescue(gym.Wrapper):
    """Detecta cuándo Yoshi pierde a Baby Mario y cuándo lo recupera.

    Escribe en info: baby_lost (bool), baby_lost_event (True solo en el paso en que se pierde a Baby Mario, por
    golpe, por una planta que traga a Yoshi, etc.), rescued (True solo en el paso del rescate),
    ep_rescues, ep_lost_events, ep_lost_steps, rescue_timeouts y baby_detector.

    Detector 1 (preferido): si info trae "baby_state" ($7001B2, RAM del cartucho).
        Solo existe si stable-retro expone esa memoria (se comprueba con probe_sram.py).
    Detector 2 (por defecto, solo RAM normal):
        - pierde a Baby Mario cuando aparece `recoil` o empieza a bajar el contador positivo;
        - lo recupera cuando `health` (contador de estrellas x10) SUBE; tras un golpe,
          también admite un contador quieto durante `stable_steps` pasos seguidos.
        Validación parcial con el emulador real: usar play_human.py para otros casos.
        Puede fallar, por ejemplo, si Yoshi recoge una estrella mientras Baby está perdido.
    Seguro anti-fallo: si pasan `max_lost_steps` pasos "perdido", se libera el estado
    (rescue_timeouts += 1, sin bonus) para que una mala detección no bloquee el progreso.
    """

    def __init__(self, env, stable_steps=12, max_lost_steps=300):
        super().__init__(env)
        self.stable_steps = stable_steps
        self.max_lost_steps = max_lost_steps

    def _reset_state(self):
        self._lost = False
        self._lost_steps = 0
        self._stable = 0
        self._seen_riding = False     # (detector por RAM del cartucho) ya se vio a Baby Mario sobre Yoshi
        self._prev_health = None
        self._prev_recoil = 0
        self._ignore_countdown = False
        self._rescue_on_stable = False
        self._ep = dict(rescues=0, lost_events=0, lost_steps=0, timeouts=0)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_state()
        self._prev_health = info.get("health")
        self._prev_recoil = info.get("recoil", 0)
        info = dict(info)
        info.update(baby_lost=False, baby_lost_event=False, rescued=False, ep_rescues=0, ep_lost_events=0,
                    ep_lost_steps=0, rescue_timeouts=0)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        health = info.get("health", 0)
        hit = info.get("recoil", 0) > 0 and self._prev_recoil == 0
        rescued = timeout = lost_event = False
        detector = "health"

        if "baby_state" in info:                                   # detector 1: RAM del cartucho
            detector = "sram"
            if info["baby_state"] == 0x8000:
                self._seen_riding = True
            # Solo cuenta como perdido si antes se vio sobre Yoshi: evita falsos positivos al iniciar el nivel
            lost_now = self._seen_riding and info["baby_state"] in BABY_LOST_STATES
            if lost_now and not self._lost:
                self._lost, self._lost_steps, lost_event = True, 0, True
                self._ep["lost_events"] += 1
            elif self._lost and not lost_now:
                self._lost, rescued = False, True
        else:                                                      # detector 2: RAM normal
            decreasing = self._prev_health is not None and 0 < health < self._prev_health
            if self._ignore_countdown:
                self._stable = self._stable + 1 if health == self._prev_health else 0
                if ((self._prev_health is not None and health > self._prev_health)
                        or self._stable >= self.stable_steps):
                    self._ignore_countdown = False
            if not self._lost:
                if hit or (decreasing and not self._ignore_countdown):
                    self._ignore_countdown = False
                    self._rescue_on_stable = hit
                    self._lost, self._lost_steps, self._stable, lost_event = True, 0, 0, True
                    self._ep["lost_events"] += 1
            else:
                if self._prev_health is not None and health > self._prev_health:
                    rescued = True
                elif self._prev_health is not None and health == self._prev_health:
                    self._stable += 1
                    rescued = self._rescue_on_stable and self._stable >= self.stable_steps
                else:
                    self._stable = 0
                if rescued:
                    self._lost = False

        if self._lost:
            self._lost_steps += 1
            self._ep["lost_steps"] += 1
            if self._lost_steps >= self.max_lost_steps:            # seguro anti-fallo
                self._lost, timeout = False, True
                self._ignore_countdown, self._stable = True, 0
                self._ep["timeouts"] += 1
        if rescued:
            self._ep["rescues"] += 1

        self._prev_health, self._prev_recoil = health, info.get("recoil", 0)
        info["baby_lost"] = self._lost
        info["baby_lost_event"] = lost_event
        info["rescued"] = rescued
        info["baby_detector"] = detector
        info.update(ep_rescues=self._ep["rescues"], ep_lost_events=self._ep["lost_events"],
                    ep_lost_steps=self._ep["lost_steps"], rescue_timeouts=self._ep["timeouts"])
        return obs, reward, terminated, truncated, info



class MultiRewardShaping(gym.Wrapper):
    """Recompensa = w_progress*progreso + w_items*ítems + w_damage*daño.

    - Progreso: solo premia NUEVOS MÁXIMOS de camera_x (retroceder no castiga).
    - Ítems: monedas, monedas rojas y flores (red_coins y flowers SIN VERIFICAR).
    - Daño: penalización por golpe (pérdida de Baby Mario; con recoil de respaldo) y por muerte.
    Los tres componentes se acumulan por separado en info (ep_r_*).

    rescue_mode (requiere BabyMarioRescue antes en la cadena):
      "none"  : sin cambios (la recompensa no sabe de Baby Mario).
      "bonus" : al recuperar a Baby Mario se suma rescue_bonus al componente de riesgo.
      "gate"  : como "bonus" y además el PROGRESO queda diferido mientras Baby Mario está
                perdido: se acredita al recuperarlo y se pierde si Yoshi muere antes.
                Así ignorar a Baby Mario siempre sale peor que ir a buscarlo.
    rescue_bonus <= hit_penalty a propósito: golpe + rescue no puede dar ganancia neta
    (si no, el agente aprendería a hacerse golpear para cobrar el rescate).
    Nota: ningún diseño de recompensa OBLIGA a un agente de RL; solo hace que no volver
    sea estrictamente peor.
    """

    def __init__(self, env, w_progress=1.0, w_items=1.0, w_damage=1.0,
                 progress_scale=10.0, coin=1.0, red_coin=2.0, flower=3.0,
                 hit_penalty=5.0, death_penalty=20.0, clear_bonus=50.0, max_dx=64,
                 rescue_mode="none", rescue_bonus=5.0):
        super().__init__(env)
        assert rescue_mode in ("none", "bonus", "gate"), rescue_mode
        assert rescue_bonus <= hit_penalty, "rescue_bonus > hit_penalty permite farmear golpes"
        self.rescue_mode, self.rescue_bonus = rescue_mode, rescue_bonus
        self.w = (w_progress, w_items, w_damage)
        self.progress_scale = progress_scale
        self.values = (coin, red_coin, flower)
        self.hit_penalty, self.death_penalty = hit_penalty, death_penalty
        self.clear_bonus, self.max_dx = clear_bonus, max_dx

    @staticmethod
    def _snap(info):
        return dict(x=info.get("camera_x", 0), coins=info.get("coins", 0),
                    red=info.get("red_coins", 0), flowers=info.get("flowers", 0),
                    recoil=info.get("recoil", 0))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev = self._snap(info)
        self._best = self._prev["x"]
        self._ep = dict(progress=0.0, items=0.0, damage=0.0, hits=0)
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)  # se ignora la recompensa por defecto
        cur, prev = self._snap(info), self._prev

        x = cur["x"]
        deferred = self.rescue_mode == "gate" and info.get("baby_lost", False)
        if abs(x - prev["x"]) > self.max_dx:      # salto de cámara (tubería/puerta): reubica sin premiar
            self._best = x
            gain = 0
        elif deferred:
            gain = 0                              # progreso diferido: _best no avanza hasta el rescate
        else:
            gain = max(x - self._best, 0)         # solo premia nuevos máximos
            self._best = max(self._best, x)
        r_prog = gain / self.progress_scale
        if info.get("level_clear"):
            r_prog += self.clear_bonus

        c, rc, f = self.values
        r_items = (max(cur["coins"] - prev["coins"], 0) * c
                   + max(cur["red"] - prev["red"], 0) * rc
                   + max(cur["flowers"] - prev["flowers"], 0) * f)

        # "Golpe" = pérdida de Baby Mario (BabyMarioRescue.baby_lost_event). Incluye lo que no activa `recoil`, p. ej. una
        # planta piraña que traga a Yoshi. Si no hay BabyMarioRescue antes en la cadena, se usa el recoil como antes.
        # Un golpe con Baby Mario ya perdido no vuelve a penalizar (no hay nada más que perder).
        if "baby_lost_event" in info:
            hit = bool(info["baby_lost_event"])
        else:
            hit = cur["recoil"] > 0 and prev["recoil"] == 0
        r_dmg = -self.hit_penalty if hit else 0.0
        if info.get("death"):
            r_dmg -= self.death_penalty
        if self.rescue_mode != "none" and info.get("rescued", False):
            r_dmg += self.rescue_bonus

        reward = self.w[0] * r_prog + self.w[1] * r_items + self.w[2] * r_dmg
        self._prev = cur
        self._ep["progress"] += r_prog
        self._ep["items"] += r_items
        self._ep["damage"] += r_dmg
        self._ep["hits"] += int(hit)
        info.update(ep_r_progress=self._ep["progress"], ep_r_items=self._ep["items"],
                    ep_r_damage=self._ep["damage"], ep_hits=self._ep["hits"])
        return obs, reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """RGB -> escala de grises 84x84 (SB3 apila los frames después con VecFrameStack)."""

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size, 1), np.uint8)

    def observation(self, obs):
        g = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return g[:, :, None]


# ---------------------------------------------------------------------------------------------
# Macro-acciones (OPCIONALES: se activan con MARIO_MACROS=1, ver make_env.py).
# Una decisión del agente ejecuta varios pasos seguidos: DERECHA+SALTO durante MACRO_HOLD pasos y luego
# solo DERECHA durante MACRO_GAP pasos (un "salto sostenido" con aleteo y suelta). En probe_hold.py el ciclo
# H=4, L=2 cruzó los tres muros del nivel 1-1 en el 100% de los episodios; mantener el salto sin soltar
# (H=1, L=0) o soltar demasiado tiempo (L=12) no lo logra. El conjunto sigue siendo simétrico (izquierda también).
# ---------------------------------------------------------------------------------------------
MACRO_HOLD, MACRO_GAP = 4, 2
MACROS = [
    [ACTION_SET.index(["RIGHT", "B"])] * MACRO_HOLD + [ACTION_SET.index(["RIGHT"])] * MACRO_GAP,
    [ACTION_SET.index(["LEFT", "B"])] * MACRO_HOLD + [ACTION_SET.index(["LEFT"])] * MACRO_GAP,
]
# Nombres para mostrar (watch_model.py): las 9 acciones base y luego las macro-acciones
ACTION_NAMES = ACTION_SET + [["MACRO", "salto sostenido derecha"], ["MACRO", "salto sostenido izquierda"]]


class MacroActions(gym.Wrapper):
    """Discrete(9) -> Discrete(9 + len(macros)). Las acciones 0..8 pasan igual; las demás ejecutan una secuencia.

    Se coloca DESPUÉS de MultiRewardShaping: la recompensa de la macro es la suma de la de sus pasos y se corta
    si el episodio termina o se trunca a la mitad. Las reglas (stall, max_steps) siguen contando pasos del entorno,
    no decisiones del agente. El `info` devuelto es el del último paso (los contadores ep_* son acumulados).
    """

    def __init__(self, env, macros=None, n_base=None):
        super().__init__(env)
        self.macros = MACROS if macros is None else macros
        self.n_base = len(ACTION_SET) if n_base is None else n_base
        self.action_space = gym.spaces.Discrete(self.n_base + len(self.macros))

    def step(self, action):
        action = int(action)
        if action < self.n_base:
            return self.env.step(action)
        total = 0.0
        for a in self.macros[action - self.n_base]:
            obs, reward, terminated, truncated, info = self.env.step(a)
            total += reward
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info
