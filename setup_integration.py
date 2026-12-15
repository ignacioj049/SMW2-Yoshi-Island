"""Agrega variables de RAM a la integración SuperMarioWorld2-Snes de Stable-Retro.

    python setup_integration.py                # variables de la RAM normal (WRAM): las que usa el proyecto
    python setup_integration.py --sram         # además prueba variables de la RAM del cartucho (experimental)
    python setup_integration.py --remove-sram  # quita las variables de la RAM del cartucho

Las direcciones salen de la wiki yoshisisland-disassembly (USA V1.0):
    WRAM:  dirección = 8257536 (0x7E0000) + desplazamiento   (mapa WRAM)
    SRAM:  dirección = 7340032 (0x700000) + desplazamiento   (mapa SRAM, RAM del cartucho)
Es idempotente y guarda un respaldo data.json.bak. Modifica archivos DENTRO del entorno virtual:
si lo reinstalas, hay que volver a correr este script.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

WRAM_BASE = 0x7E0000
SRAM_BASE = 0x700000

WRAM_VARS = {
    "health":       {"address": 8258486, "type": "<u2"},
    "camera_x":     {"address": 8257593, "type": "<u2"},   # $7E0039  verificada
    "camera_y":     {"address": 8257595, "type": "<u2"},   # $7E003B  sin verificar su significado
    "game_mode":    {"address": 8257816, "type": "<u2"},   # $7E0118  verificado: 15 en juego, 18 al morir
    "recoil":       {"address": 8260812, "type": "<u2"},   # $7E0CCC  consistente con golpe
    "deaths_level": {"address": 8258429, "type": "<u2"},   # $7E037D  SIN VERIFICAR
    "red_coins":    {"address": 8258484, "type": "<u2"},   # $7E03B4  SIN VERIFICAR
    "flowers":      {"address": 8258488, "type": "<u2"},   # $7E03B8  SIN VERIFICAR
    "message_box":  {"address": 8260879, "type": "|u1"},   # $7E0D0F  verificada (9 = abierto)
    "jump_state":   {"address": 8257643, "type": "<u2"},   # $7E006B  correlaciona con botón B
    "tongue_x":     {"address": 8260736, "type": "<i2"},   # $7E0C80  correlaciona con botón Y
}

# RAM del cartucho (Super FX). Stable-Retro podría NO exponerla: si no la expone, estas
# variables simplemente no aparecen en `info` (no da error). probe_sram.py lo comprueba.
SRAM_VARS = {
    "baby_state":   {"address": 7340466, "type": "<u2"},   # $7001B2  0=flotando 0x4000=capturado 0x8000=sobre Yoshi
    "baby_on_back": {"address": 7347784, "type": "<u2"},   # $701E48  0=sobre Yoshi, 0xFFFF=no
    "yoshi_x":      {"address": 7340172, "type": "<u2"},   # $70008C  posición X absoluta de Yoshi
    "yoshi_y":      {"address": 7340176, "type": "<u2"},   # $700090  posición Y absoluta de Yoshi
    "invincible":   {"address": 7340502, "type": "<u2"},   # $7001D6  temporizador de invencibilidad tras un golpe
    # Control de acceso: espejos en SRAM de variables WRAM que ya tenemos verificadas
    "sram_cam_x":   {"address": 7340180, "type": "<u2"},   # $700094  espejo de camera_x ($7E0039)
    "sram_jump":    {"address": 7340224, "type": "<u2"},   # $7000C0  espejo de jump_state ($7E006B)
}


def find_data_files(root=None):
    """Devuelve los data.json de la integración SuperMarioWorld2 dentro del paquete stable_retro."""
    if root is None:
        import stable_retro
        root = Path(stable_retro.__file__).parent
    return [p for p in Path(root).rglob("data.json") if "SuperMarioWorld2" in str(p)]


def add_vars(variables, root=None):
    paths = find_data_files(root)
    if not paths:
        raise SystemExit("No encontré la integración SuperMarioWorld2. ¿Importaste la ROM?")
    for path in paths:
        bak = path.with_suffix(".json.bak")
        if not bak.exists():
            shutil.copy(path, bak)
        data = json.loads(path.read_text())
        data["info"].update(variables)
        path.write_text(json.dumps(data, indent=2))
    return paths


def remove_vars(names, root=None):
    paths = find_data_files(root)
    for path in paths:
        data = json.loads(path.read_text())
        for n in names:
            data["info"].pop(n, None)
        path.write_text(json.dumps(data, indent=2))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sram", action="store_true", help="agrega también variables de la RAM del cartucho")
    ap.add_argument("--remove-sram", action="store_true", help="quita las variables de la RAM del cartucho")
    args = ap.parse_args(argv)

    if args.remove_sram:
        paths = remove_vars(SRAM_VARS)
        print("Variables SRAM eliminadas de:", *paths, sep="\n  ")
        return
    paths = add_vars(WRAM_VARS)
    if args.sram:
        add_vars(SRAM_VARS)
    for path in paths:
        print("Actualizado:", path)
        print("Variables:", sorted(json.loads(path.read_text())["info"]))


if __name__ == "__main__":
    main()
