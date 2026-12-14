import gzip
import os

import stable_retro as retro
from stable_baselines3.common.monitor import Monitor

from wrappers import (SkipMessageBox, DiscreteActions, FrameSkip, RandomNoopStart,
                      EpisodeRules, BabyMarioRescue, MultiRewardShaping, MacroActions, GrayResize)

GAME = "SuperMarioWorld2-Snes-v0"

# Sube este número cuando cambie CUALQUIER regla del entorno o de la recompensa:
# los resultados de versiones distintas no se pueden comparar entre sí.
# 1.2: el episodio empieza en el nivel 1-1 (states/Level1-1.state) y no en el estado "Start" de la integración.
# 1.3: "golpe" = pérdida de Baby Mario (cuenta también cuando una planta traga a Yoshi, que no activa recoil), detector de
#      Baby Mario por RAM del cartucho (sram) si está en la integración, y saltos de cámara en EpisodeRules (ep_warps).
# 1.3-macros: además, 2 macro-acciones (salto sostenido a la derecha y a la izquierda): Discrete(11) en vez de Discrete(9).
# Macro-acciones OPCIONALES: MARIO_MACROS=1 python train_v2.py ...   (DEBEN SER IGUALES en entrenamiento y evaluación;
# un modelo de 9 acciones no carga en un entorno de 11 y viceversa, así que un desajuste da error).
USE_MACROS = os.environ.get("MARIO_MACROS", "0") == "1"
ENV_VERSION = "1.3" + ("-macros" if USE_MACROS else "")

# Qué hace la recompensa cuando Yoshi pierde a Baby Mario (ver wrappers.MultiRewardShaping):
#   "none" = no lo considera | "bonus" = premia recuperarlo | "gate" = además difiere el progreso
# DEBE SER EL MISMO en entrenamiento y evaluación. Se puede cambiar con MARIO_RESCUE=bonus python train.py ...
RESCUE_MODE = os.environ.get("MARIO_RESCUE", "gate")

# Punto de partida de cada episodio: un archivo de estado creado con make_state.py (nivel 1-1).
#   - Por defecto: states/Level1-1.state junto a este archivo. Si no existe, se usa el estado "Start" de la integración.
#   - MARIO_STATE=ruta/otro.state  usa ese archivo (si no existe, da error).
#   - MARIO_STATE=none             fuerza el estado "Start" de la integración.
# DEBE SER EL MISMO en entrenamiento y evaluación (se imprime al empezar train_v2.py).
DEFAULT_STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "states", "Level1-1.state")
START_STATE = os.environ.get("MARIO_STATE", DEFAULT_STATE)
_STATE_IS_EXPLICIT = "MARIO_STATE" in os.environ

# Pesos de partida (ARBITRARIOS): hay que ajustarlos con experimentos
PROFILES = {
    "speed":    dict(w_progress=1.0, w_items=0.1, w_damage=0.5),
    "balanced": dict(w_progress=1.0, w_items=1.0, w_damage=1.0),
    "cautious": dict(w_progress=0.5, w_items=1.0, w_damage=3.0),
}

INFO_KEYS = ("ep_r_progress", "ep_r_items", "ep_r_damage", "ep_hits",
             "max_x", "death", "level_clear", "ep_rescues", "ep_lost_events", "ep_warps")


def _state_path():
    """Ruta del archivo de estado a usar, o None para el estado por defecto de la integración."""
    if not START_STATE or START_STATE.lower() == "none":
        return None
    if os.path.exists(START_STATE):
        return START_STATE
    if _STATE_IS_EXPLICIT:
        raise FileNotFoundError(f"MARIO_STATE={START_STATE} no existe (créalo con: python make_state.py --power_on)")
    return None


def start_state_in_use():
    """Texto para los logs: el archivo de estado en uso o 'Start (integración)' si no hay ninguno."""
    return _state_path() or "Start (integración)"


def baby_detector_in_use():
    """"sram" si la integración tiene la variable baby_state (RAM del cartucho); "health" si no.

    Los resultados de corridas con detectores distintos no son idénticos: queda registrado en los logs.
    """
    try:
        import json

        import setup_integration as si
        paths = si.find_data_files()
        return "sram" if paths and "baby_state" in json.loads(paths[0].read_text())["info"] else "health"
    except Exception:                               # noqa: BLE001
        return "desconocido"


def make_env(profile="balanced", seed=None, preprocess=True, frame_skip=4,
             max_steps=2000, stall_steps=400, monitor_file=None, rescue_mode=None):
    """Stable-Retro permite un solo emulador por proceso."""
    env = retro.make(GAME, render_mode="rgb_array")
    path = _state_path()
    if path:                                     # sustituye el estado inicial: reset() vuelve siempre a este punto
        with gzip.open(path, "rb") as fh:
            env.unwrapped.initial_state = fh.read()
    env = SkipMessageBox(env)                    # opera sobre los 12 botones
    env = DiscreteActions(env)                   # a partir de aquí: Discrete(9)
    env = FrameSkip(env, frame_skip)
    env = RandomNoopStart(env, seed=seed)
    env = EpisodeRules(env, max_steps=max_steps, stall_steps=stall_steps)
    # Umbrales definidos en frames (48 y 1200 = 12 y 300 pasos con frame_skip=4, el valor del agente):
    # así no cambian con el agente, pero sí se ajustan al jugar a mano con --frame_skip 1.
    env = BabyMarioRescue(env, stable_steps=max(1, 48 // frame_skip),
                          max_lost_steps=max(1, 1200 // frame_skip))   # detecta pérdida y rescate de Baby Mario
    env = MultiRewardShaping(env, rescue_mode=rescue_mode or RESCUE_MODE, **PROFILES[profile])
    if USE_MACROS:
        env = MacroActions(env)                  # Discrete(11); la recompensa de una macro es la suma de sus pasos
    if preprocess:
        env = GrayResize(env)
    return Monitor(env, filename=monitor_file, info_keywords=INFO_KEYS)
