"""¿Puede Stable-Retro leer la RAM del cartucho (donde el juego guarda el estado de Baby Mario)?

    python probe_sram.py          # prueba y, si NO es confiable, deja la integración como estaba
    python probe_sram.py --keep   # no quita las variables aunque la prueba falle

Cómo funciona: agrega variables SRAM (setup_integration.SRAM_VARS) y corre el juego unos pasos.
Si una dirección no está accesible, Stable-Retro NO da error: la variable simplemente no aparece
en `info`. Para saber si lo que se lee es confiable, se comparan dos espejos en SRAM contra
variables WRAM ya verificadas (camera_x y jump_state).
"""
import argparse

import numpy as np

import setup_integration as si

GAME = "SuperMarioWorld2-Snes-v0"
SRAM_KEYS = tuple(si.SRAM_VARS)


def evaluate_infos(infos):
    """Función pura: decide el veredicto a partir de la lista de `info` de cada paso."""
    infos = [i for i in infos if i]
    if not infos:
        return "SIN_DATOS", {}
    present = [k for k in SRAM_KEYS if all(k in i for i in infos)]
    if not present:
        return "NO_ACCESIBLE", {"presentes": []}
    detail = {"presentes": present}
    if "sram_cam_x" in present and "sram_jump" in present:
        cam = np.mean([i["sram_cam_x"] == i["camera_x"] for i in infos])
        jump = np.mean([i["sram_jump"] == i["jump_state"] for i in infos])
        moved = len({i["camera_x"] for i in infos}) > 5 and len({i["jump_state"] for i in infos}) > 1
        detail.update(coincide_camara=float(cam), coincide_salto=float(jump), hubo_movimiento=bool(moved))
        if cam >= 0.99 and jump >= 0.99 and moved:
            return "ACCESIBLE_Y_CONSISTENTE", detail
        return "ACCESIBLE_PERO_INCONSISTENTE", detail
    return "ACCESIBLE_SIN_CONTROL", detail


def run_probe(n_frames=300):
    import stable_retro as retro
    env = retro.make(GAME, render_mode="rgb_array")
    names = env.unwrapped.buttons
    env.reset()
    infos = []
    for t in range(n_frames):
        a = np.zeros(12, dtype=np.int8)
        a[names.index("RIGHT")] = 1
        if (t % 40) < 15:
            a[names.index("B")] = 1                      # saltar de vez en cuando
        _, _, term, trunc, info = env.step(a)
        infos.append(dict(info))
        if term or trunc:
            break
    env.close()
    return infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    si.add_vars(si.SRAM_VARS)
    verdict = "SIN_DATOS"
    try:
        infos = run_probe()
        verdict, detail = evaluate_infos(infos)
        print("Veredicto:", verdict)
        print("Detalle:", detail)
        good = [i for i in infos if i]
        if verdict.startswith("ACCESIBLE") and good:
            first = good[0]
            print("\nPrimeros valores leídos:", {k: first.get(k) for k in SRAM_KEYS})
            print("baby_state inicial (esperado 32768 = 0x8000, sobre Yoshi):", first.get("baby_state"))
            if "yoshi_x" in first:
                rel = [i["yoshi_x"] - i["camera_x"] for i in good]
                print(f"yoshi_x - camera_x: mín {min(rel)}, máx {max(rel)} (debería ser la posición en pantalla, ~0-256)")
    finally:
        if verdict != "ACCESIBLE_Y_CONSISTENTE" and not args.keep:
            si.remove_vars(si.SRAM_VARS)
            print("\nVariables SRAM quitadas: la integración quedó como estaba (el detector usará `health`).")

    if verdict == "ACCESIBLE_Y_CONSISTENTE":
        print("\nLa RAM del cartucho se puede leer. Variables SRAM dejadas en la integración.")
        print("Siguiente paso OBLIGATORIO: python play_human.py y comprobar baby_state al perder y rescatar a Baby Mario.")
        print("Si no se comporta como se espera: python setup_integration.py --remove-sram")
    elif verdict == "NO_ACCESIBLE":
        print("Esperable: la integración solo expone la RAM del sistema. Se usa el detector por `health` (play_human.py lo verifica).")


if __name__ == "__main__":
    main()
