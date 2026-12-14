"""Crea el punto de partida del nivel 1-1 (Make Eggs, Throw Eggs) como archivo de estado.

Juegas con el teclado (la ventana debe estar seleccionada), llegas hasta empezar el nivel 1-1 y
pulsas F5 en el primer instante en que controlas a Yoshi. make_env.py usará ese archivo solo.

  python make_state.py --power_on     # recomendado: desde el encendido de la consola (logo, título, archivo, mapa)
  python make_state.py                # desde el estado "Start" de la integración

Controles (mismos botones del SNES):
    flechas = cruz        Z = B (salto)       X = Y (lengua)      A = A (huevo)
    S = X                 Q = L               W = R
    Enter = START         Backspace = SELECT
    Tab (mantener) = avance rápido x4 (para cinemáticas)
    F5 = guardar el estado    F9 = volver al estado guardado    R = reiniciar    ESC = salir

Guarda states/Level1-1.state (gzip) junto a make_env.py. Requiere:  pip install pygame
"""
import argparse
import gzip
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")      # WSL no tiene tarjeta de sonido: evita avisos de ALSA

import numpy as np  # noqa: E402

GAME = "SuperMarioWorld2-Snes-v0"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "states", "Level1-1.state")

# nombre de la tecla de pygame -> botón del SNES (los nombres de botón son los de env.unwrapped.buttons)
KEYMAP = {
    "K_UP": "UP", "K_DOWN": "DOWN", "K_LEFT": "LEFT", "K_RIGHT": "RIGHT",
    "K_z": "B", "K_x": "Y", "K_a": "A", "K_s": "X", "K_q": "L", "K_w": "R",
    "K_RETURN": "START", "K_BACKSPACE": "SELECT",
}
IN_GAME_MODE = 0x0F                                     # modo de juego normal (Yoshi con control)


def save_state(env, path):
    data = env.unwrapped.em.get_state()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with gzip.open(path, "wb") as fh:
        fh.write(data)
    return data


def restore_state(env, data):
    env.unwrapped.em.set_state(data)
    env.unwrapped.data.reset()
    env.unwrapped.data.update_ram()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power_on", action="store_true", help="empezar desde el encendido de la consola")
    ap.add_argument("--out", default=DEFAULT_OUT, help="archivo de salida (por defecto states/Level1-1.state)")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--max_frames", type=int, default=0, help="solo para pruebas: salir tras N fotogramas")
    args = ap.parse_args(argv)

    import pygame
    import stable_retro as retro

    # Actions.ALL: pasan los 12 botones, incluidos START y SELECT, necesarios para los menús
    env = retro.make(GAME, state=retro.State.NONE if args.power_on else retro.State.DEFAULT,
                     use_restricted_actions=retro.Actions.ALL, render_mode="rgb_array")
    buttons = list(env.unwrapped.buttons)
    pygame.init()
    w, h = 256 * args.scale, 224 * args.scale
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("Crear estado del nivel 1-1 (F5 guarda, F9 vuelve, ESC sale)")
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()

    def hud(lines):
        for k, text in enumerate(lines):
            for dx, dy, color in ((1, 1, (0, 0, 0)), (0, 0, (255, 255, 255))):
                screen.blit(font.render(text, True, color), (8 + dx, 6 + 22 * k + dy))

    _, info = env.reset()
    saved, note, note_until, frames, running = None, "", 0, 0, True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F5:
                saved = save_state(env, args.out)
                mode = info.get("game_mode")
                note, note_until = f"GUARDADO en {args.out}", frames + 150
                print(f"Guardado: {args.out} | game_mode={mode} camera_x={info.get('camera_x')} "
                      f"camera_y={info.get('camera_y')} lives={info.get('lives')} health={info.get('health')}")
                if mode != IN_GAME_MODE:
                    print(f"  AVISO: game_mode no es 0x{IN_GAME_MODE:02X} (juego normal). Lo ideal es guardar cuando "
                          "ya controlas a Yoshi al comienzo del nivel; puedes volver a guardar con F5 (reemplaza).")
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F9:
                if saved is None and os.path.exists(args.out):
                    with gzip.open(args.out, "rb") as fh:
                        saved = fh.read()
                if saved is not None:
                    restore_state(env, saved)
                    note, note_until = "Estado restaurado", frames + 90
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                _, info = env.reset()

        keys = pygame.key.get_pressed()
        action = np.zeros(len(buttons), dtype=np.int8)
        for key_name, button in KEYMAP.items():
            if keys[getattr(pygame, key_name)] and button in buttons:
                action[buttons.index(button)] = 1
        obs = None
        for _ in range(4 if keys[pygame.K_TAB] else 1):
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                _, info = env.reset()

        mode = info.get("game_mode")
        mode_txt = f"0x{mode:02X}" if isinstance(mode, (int, np.integer)) else "?"
        screen.blit(pygame.transform.scale(pygame.surfarray.make_surface(obs.swapaxes(0, 1)), (w, h)), (0, 0))
        lines = [f"game_mode: {mode_txt}   camera_x: {info.get('camera_x')}   camera_y: {info.get('camera_y')}   "
                 f"vidas: {info.get('lives')}   health: {info.get('health')}",
                 "F5 guardar | F9 volver | R reiniciar | Tab avance rápido | ESC salir"]
        if frames < note_until:
            lines.append(note)
        hud(lines)
        pygame.display.flip()
        clock.tick(args.fps)
        frames += 1
        if args.max_frames and frames >= args.max_frames:
            running = False

    pygame.quit()
    env.close()
    if saved is None:
        print("No se guardó ningún estado (no pulsaste F5).")


if __name__ == "__main__":
    main()
