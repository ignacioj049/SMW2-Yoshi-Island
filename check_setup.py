"""Revisa que tu instalación está lista para trabajar.   Uso:  python check_setup.py

Comprueba, en orden: Python y librerías, juego en Stable-Retro, ROM importada y con el hash correcto,
variables de RAM agregadas y una prueba corta con el emulador (≈20 s). Cada revisión es independiente:
si una falla, sigue con las demás y al final resume qué corregir.
"""
import hashlib
import importlib
import sys

GAME = "SuperMarioWorld2-Snes-v0"
LIBS = ["stable_retro", "gymnasium", "stable_baselines3", "sb3_contrib", "torch", "cv2",
        "numpy", "pandas", "matplotlib", "tensorboard"]
results = []


def check(name, fix=""):
    def deco(fn):
        try:
            msg = fn()
            print(f"[ OK ] {name}" + (f": {msg}" if msg else ""))
            results.append((name, True, ""))
        except Exception as e:                       # noqa: BLE001 - queremos seguir con las demás
            print(f"[FALLA] {name}: {type(e).__name__}: {str(e)[:200]}")
            if fix:
                print(f"        -> {fix}")
            results.append((name, False, fix))
        return fn
    return deco


@check("Python 3.10 a 3.12", "usa un entorno virtual con Python 3.10-3.12 (python3 -m venv venv)")
def _python():
    v = sys.version_info
    assert (3, 10) <= (v.major, v.minor) <= (3, 12), f"tienes {v.major}.{v.minor}"
    return f"{v.major}.{v.minor}.{v.micro}"


@check("Entorno virtual activo", "source ~/venv/bin/activate (el prompt debe empezar con (venv))")
def _venv():
    assert sys.prefix != sys.base_prefix, "no estás dentro de un entorno virtual"
    return sys.prefix


@check("Librerías instaladas", "pip install -r requirements.txt")
def _libs():
    missing = []
    for lib in LIBS:
        try:
            importlib.import_module(lib)
        except Exception:                            # noqa: BLE001
            missing.append(lib)
    assert not missing, "faltan: " + ", ".join(missing)
    return f"{len(LIBS)} librerías"


@check("Juego disponible en Stable-Retro", "pip install stable-retro")
def _game():
    import stable_retro as retro
    assert GAME in retro.data.list_games(), f"{GAME} no aparece en la lista de juegos"


@check("ROM importada y con el hash correcto", "python -m retro.import roms/   (ROM USA V1.0, sin header)")
def _rom():
    import stable_retro as retro
    rom_path = retro.data.get_romfile_path(GAME)     # FileNotFoundError si no está importada
    expected = {ln.strip().lower() for ln in open(retro.data.get_file_path(GAME, "rom.sha")) if ln.strip()}
    got = hashlib.sha1(open(rom_path, "rb").read()).hexdigest()
    assert got in expected, f"hash {got} no coincide con el esperado {sorted(expected)}"
    return got


@check("Variables de RAM agregadas (13)", "python setup_integration.py")
def _vars():
    import json

    import setup_integration as si
    paths = si.find_data_files()
    assert paths, "no encontré la integración SuperMarioWorld2"
    have = set(json.loads(paths[0].read_text())["info"])
    need = {"health", "coins", "lives"} | set(si.WRAM_VARS)
    assert need <= have, "faltan: " + ", ".join(sorted(need - have))
    extra = sorted(set(si.SRAM_VARS) & have)
    return f"{len(need)} variables" + (f" (+ SRAM experimental: {extra})" if extra else "")


@check("Prueba con el emulador (≈20 s)", "revisa los pasos anteriores; si todos están bien, pega este error al equipo")
def _smoke():
    import numpy as np

    from make_env import ENV_VERSION, RESCUE_MODE, make_env
    env = make_env("balanced", seed=0, preprocess=False)
    obs, info = env.reset()
    assert obs.shape == (224, 256, 3), obs.shape
    xs, skipped, last = [], 0, {}
    for _ in range(120):
        _, _, term, trunc, last = env.step(1)        # 1 = DERECHA
        xs.append(last["camera_x"])
        skipped += last["skipped"]
        if term or trunc:
            break
    env.close()
    assert max(xs) - xs[0] > 50, f"camera_x no avanza ({xs[0]} -> {max(xs)})"
    assert last["baby_detector"] in ("health", "sram")
    return (f"entorno v{ENV_VERSION}, camera_x {xs[0]} -> {max(xs)}, rescate={RESCUE_MODE}, "
            f"detector de Baby Mario={last['baby_detector']}, pasos de mensaje cerrados={skipped}")


bad = [r for r in results if not r[1]]
print("\n" + ("Todo listo." if not bad else f"{len(bad)} revisión(es) con falla: arregla en orden de arriba hacia abajo."))
sys.exit(1 if bad else 0)
