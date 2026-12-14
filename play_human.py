"""Juega tú en el mismo entorno que el agente (mismas 9 acciones) y verifica variables de RAM.

Controles (la ventana debe estar seleccionada; se mueve SOLO mientras mantienes la tecla):
    ← / →        caminar izquierda / derecha
    Z o ESPACIO  salto (botón B)         X  lengua (botón Y)
    R            reiniciar el episodio   ESC  salir
Si pulsas salto y lengua a la vez, cuenta el salto. Es el mismo conjunto de acciones del agente:
lo que puedas hacer tú, puede hacerlo el agente.

Imprime cada vez que cambian: coins, red_coins, flowers, deaths_level, game_mode, lives y el estado
de Baby Mario (baby_lost, ep_rescues, ep_lost_events y baby_state). Sirve para VERIFICAR variables:
recoge una moneda roja y una flor, termina el nivel, deja que te golpeen y recupera a Baby Mario.

Por defecto corre a 60 fotogramas por segundo, sin repetir acciones (--frame_skip 1), que es lo más
cómodo para una persona; el agente usa --frame_skip 4. Requiere:  pip install pygame
"""
import argparse
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")      # WSL no tiene tarjeta de sonido: evita avisos de ALSA

# (dirección, modificador) -> índice en wrappers.ACTION_SET
TABLE = {
    ("none", None): 0, ("right", None): 1, ("left", None): 2,
    ("right", "B"): 3, ("left", "B"): 4,
    ("right", "Y"): 5, ("left", "Y"): 6,
    ("none", "B"): 7, ("none", "Y"): 8,
}
WATCH = ("coins", "red_coins", "flowers", "deaths_level", "game_mode", "lives",
         "baby_lost", "ep_rescues", "ep_lost_events", "baby_state")


def keys_to_action(left, right, jump, tongue):
    """Convierte las teclas mantenidas en una de las 9 acciones discretas del agente."""
    direction = "right" if right and not left else "left" if left and not right else "none"
    modifier = "B" if jump else "Y" if tongue else None
    return TABLE[(direction, modifier)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=int, default=60, help="fotogramas por segundo de la ventana")
    ap.add_argument("--frame_skip", type=int, default=1, help="1 = natural para humanos; el agente usa 4")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--max_frames", type=int, default=0, help="solo para pruebas: salir tras N fotogramas")
    args = ap.parse_args(argv)

    import pygame

    from make_env import make_env

    env = make_env("balanced", seed=0, preprocess=False, frame_skip=args.frame_skip,
                   stall_steps=10**9, max_steps=10**9)
    pygame.init()
    w, h = 256 * args.scale, 224 * args.scale
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("Yoshi's Island: juega tú (ESC sale, R reinicia)")
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()

    def hud(lines):
        for k, text in enumerate(lines):
            for dx, dy, color in ((1, 1, (0, 0, 0)), (0, 0, (255, 255, 255))):
                screen.blit(font.render(text, True, color), (8 + dx, 6 + 20 * k + dy))

    env.reset()
    prev, prev_health, t, frames = {}, None, 0, 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                env.reset()
                prev, prev_health, t = {}, None, 0
        keys = pygame.key.get_pressed()
        action = keys_to_action(keys[pygame.K_LEFT], keys[pygame.K_RIGHT],
                                keys[pygame.K_z] or keys[pygame.K_SPACE], keys[pygame.K_x])
        obs, _, term, trunc, info = env.step(action)
        t += 1

        for k in WATCH:                                   # imprime cualquier cambio
            if k in info and k in prev and info[k] != prev[k]:
                print(f"[paso {t}] {k}: {prev[k]} -> {info[k]} (camera_x={info['camera_x']}, health={info['health']})")
        prev = {k: info[k] for k in WATCH if k in info}
        if prev_health is not None and info["health"] > prev_health and info["ep_hits"] > 0:
            print(f"[paso {t}] health SUBE: {prev_health} -> {info['health']} (camera_x={info['camera_x']})")
        prev_health = info["health"]

        frame = pygame.surfarray.make_surface(obs.swapaxes(0, 1))          # (H, W, C) -> superficie
        screen.blit(pygame.transform.scale(frame, (w, h)), (0, 0))
        hud([f"camera_x: {info['camera_x']}   health: {info['health']}   golpes: {info['ep_hits']}",
             f"Baby Mario: {'PERDIDO' if info['baby_lost'] else 'ok'}   rescates: {info['ep_rescues']}"])
        pygame.display.flip()
        clock.tick(args.fps)

        if term or trunc:
            print(f"Fin: {info['end_reason']} | max_x={info['max_x']} | golpes={info['ep_hits']} "
                  f"| rescates={info['ep_rescues']} | modo={info['game_mode']}")
            env.reset()
            prev, prev_health, t = {}, None, 0
        frames += 1
        if args.max_frames and frames >= args.max_frames:
            running = False

    pygame.quit()
    env.close()


if __name__ == "__main__":
    main()
