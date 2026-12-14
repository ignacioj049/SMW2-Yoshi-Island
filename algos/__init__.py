"""Interfaz común para los algoritmos: los de librería (SB3) y los propios (*-own).

    from algos import load_agent
    agent = load_agent("ppo-own", "models/ppo-own_balanced_s0_100000", env=venv)
    action = agent.act(obs, deterministic=False)      # obs de un VecEnv; devuelve un arreglo de acciones

Todos los scripts de evaluación y análisis (evaluate, watch_model, record_clips, action_stats, rescue_stats) usan
SOLO esto, así que un algoritmo nuevo funciona con ellos sin tocarlos.
Nombres: ppo, dqn, qrdqn (SB3)  |  ppo-own, dqn-own, qrdqn-own (propios)  |  random-own (plantilla de referencia).
Modelos: SB3 guarda <ruta>.zip; los propios guardan <ruta>.pt.
"""
import importlib

SB3_ALGOS = ("ppo", "dqn", "qrdqn")
_OWN = {
    "ppo-own": "algos.ppo_own:PPOAgent",
    "dqn-own": "algos.dqn_own:DQNAgent",
    "qrdqn-own": "algos.qrdqn_own:QRDQNAgent",
    "random-own": "algos.random_own:RandomAgent",
}
_REGISTERED = {}
ALGOS = SB3_ALGOS + tuple(_OWN)


def register(name, cls):
    """Registra una clase Agent con un nombre nuevo (útil en pruebas o para variantes)."""
    _REGISTERED[name] = cls


def own_algos():
    """Nombres de algoritmos propios disponibles (los *-own)."""
    return tuple(_OWN) + tuple(n for n in _REGISTERED if n not in _OWN)


def get_agent_class(algo):
    if algo in _REGISTERED:
        return _REGISTERED[algo]
    if algo in _OWN:
        module, cls = _OWN[algo].split(":")
        return getattr(importlib.import_module(module), cls)
    raise ValueError(f"Algoritmo desconocido: {algo}. Opciones: {ALGOS}")


def build_agent(algo, venv, seed=0, device="cpu", **hp):
    """Crea un agente propio nuevo (para entrenar) a partir del entorno vectorizado."""
    if algo not in own_algos():
        raise ValueError(f"build_agent es solo para algoritmos propios: {own_algos()}")
    return get_agent_class(algo).from_env(venv, seed=seed, device=device, **hp)


def load_agent(algo, path, env=None, device="cpu"):
    """Carga un modelo ya entrenado. `path` puede venir con o sin extensión (.zip / .pt)."""
    if algo in SB3_ALGOS:
        from algos.sb3_agents import SB3Agent
        return SB3Agent.load(algo, path, env=env, device=device)
    cls = get_agent_class(algo)
    if not path.endswith(".pt"):
        path += ".pt"
    return cls.load(path, device=device)
