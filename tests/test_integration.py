"""Pruebas de setup_integration.py y de la lógica de probe_sram.py (sin ROM ni emulador).

    python tests/test_integration.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import probe_sram as probe  # noqa: E402
import setup_integration as si  # noqa: E402


def test_setup_integration_on_fake_tree():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "data" / "stable" / "SuperMarioWorld2-Snes-v0"
        d.mkdir(parents=True)
        orig = {"info": {"health": {"address": 8258486, "type": "|i1"},
                         "coins": {"address": 8258427, "type": "|u1"},
                         "lives": {"address": 8258425, "type": "|u1"}}}
        (d / "data.json").write_text(json.dumps(orig))
        other = Path(tmp) / "data" / "stable" / "OtroJuego"
        other.mkdir()
        (other / "data.json").write_text("{}")

        assert len(si.find_data_files(tmp)) == 1
        si.add_vars(si.WRAM_VARS, tmp)
        si.add_vars(si.WRAM_VARS, tmp)                                    # idempotente
        info = json.loads((d / "data.json").read_text())["info"]
        names = set(info)
        assert names == {"health", "coins", "lives"} | set(si.WRAM_VARS) and len(names) == 13
        assert info["health"] == {"address": orig["info"]["health"]["address"], "type": "<u2"}
        assert info["coins"] == orig["info"]["coins"]
        assert info["lives"] == orig["info"]["lives"]
        assert json.loads((d / "data.json.bak").read_text()) == orig
        si.add_vars(si.SRAM_VARS, tmp)
        assert set(si.SRAM_VARS) <= set(json.loads((d / "data.json").read_text())["info"])
        si.remove_vars(si.SRAM_VARS, tmp)
        assert set(json.loads((d / "data.json").read_text())["info"]) == names
        assert (other / "data.json").read_text() == "{}"
    print("ok  setup_integration: 13 variables, idempotente, respaldo, agrega/quita SRAM, no toca otros juegos")


def test_addresses_match_wiki_offsets():
    sram = {"baby_state": 0x1B2, "baby_on_back": 0x1E48, "yoshi_x": 0x8C, "yoshi_y": 0x90,
            "invincible": 0x1D6, "sram_cam_x": 0x94, "sram_jump": 0xC0}
    wram = {"health": 0x3B6, "camera_x": 0x39, "camera_y": 0x3B, "game_mode": 0x118, "recoil": 0xCCC, "deaths_level": 0x37D,
            "red_coins": 0x3B4, "flowers": 0x3B8, "message_box": 0xD0F, "jump_state": 0x6B, "tongue_x": 0xC80}
    for k, off in sram.items():
        assert si.SRAM_VARS[k]["address"] == si.SRAM_BASE + off, k
    for k, off in wram.items():
        assert si.WRAM_VARS[k]["address"] == si.WRAM_BASE + off, k
    print(f"ok  las {len(sram) + len(wram)} direcciones coinciden con base + desplazamiento de la wiki")


def test_probe_verdicts():
    def fake(n=60, sram=True, mirror_ok=True, move=True):
        out = []
        for t in range(n):
            i = {"camera_x": 7 + (t * 4 if move else 0), "jump_state": (6 + t % 3) if move else 0}
            if sram:
                i.update({k: 0 for k in probe.SRAM_KEYS})
                i["sram_cam_x"] = i["camera_x"] if mirror_ok else 0
                i["sram_jump"] = i["jump_state"] if mirror_ok else 99
            out.append(i)
        return out

    assert probe.evaluate_infos(fake(sram=False))[0] == "NO_ACCESIBLE"
    assert probe.evaluate_infos(fake())[0] == "ACCESIBLE_Y_CONSISTENTE"
    assert probe.evaluate_infos(fake(mirror_ok=False))[0] == "ACCESIBLE_PERO_INCONSISTENTE"
    assert probe.evaluate_infos(fake(move=False))[0] == "ACCESIBLE_PERO_INCONSISTENTE"
    assert probe.evaluate_infos([{}, {}])[0] == "SIN_DATOS"
    print("ok  probe_sram: veredictos NO_ACCESIBLE / CONSISTENTE / INCONSISTENTE / sin datos")


if __name__ == "__main__":
    test_setup_integration_on_fake_tree()
    test_addresses_match_wiki_offsets()
    test_probe_verdicts()
    print("\nTodas las pruebas pasaron.")
