# RL en Super Mario World 2: Yoshi's Island

Comparación de PPO, DQN y QR-DQN sobre Stable-Retro, con una recompensa en tres componentes (progreso, ítems y riesgo).
Etapa 1 (hecha): versiones de librería (Stable-Baselines3 / sb3-contrib). Etapa 2 (en curso): cada integrante implementa un
algoritmo desde cero en `algos/` y se compara contra la versión de librería.

---

## 1. Puesta en marcha (una sola vez por persona)

**Requisitos:** Ubuntu 22.04+ o WSL2 con Ubuntu, Python 3.10–3.12, Git, y tu propia copia de la ROM.

```bash
# 1. Paquetes del sistema (si ya los tienes, no pasa nada)
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip build-essential

# 2. Clonar el repositorio
git clone https://github.com/TU_USUARIO/mario-yoshi-rl.git
cd mario-yoshi-rl

# 3. Entorno virtual (SIEMPRE trabaja con él activado: el prompt debe mostrar "(venv)")
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # torch pesa cientos de MB: puede tardar varios minutos

# 4. ROM (no está en el repo; cada quien usa la suya)
#    Super Mario World 2 - Yoshi's Island, USA V1.0, SHA1 c807f2856f44fb84326fac5b462340dcdd0471f8
mkdir -p roms && cp /ruta/a/tu/rom.sfc roms/
python -m retro.import roms/             # debe decir que importó 1 juego

# 5. Variables de RAM en la integración de Stable-Retro
python setup_integration.py              # modifica archivos DENTRO del venv: repetir si recreas el venv

# 6. Estado inicial del nivel 1-1
#    Pide states/Level1-1.state al equipo (Drive) y cópialo a states/.
#    Sin ese archivo el entorno usa OTRO punto de partida sin avisar y tus resultados NO serán comparables.
#    (Solo si nadie lo tiene: python make_state.py --power_on, y sigue las instrucciones de la ventana.)

# 7. Comprobar que todo quedó bien
python check_setup.py                    # librerías, ROM, variables y una prueba con el emulador
python tests/test_algos_common.py        # no necesita ROM; debe terminar con "11 pruebas pasaron"
python tests/test_dqn_own.py             # DQN propio: objetivos, actualizaciones, guardado y CartPole (sin ROM)
python tests/test_wrappers.py            # emulador simulado, no necesita ROM
```

Cada vez que abras una terminal nueva: `cd mario-yoshi-rl && source venv/bin/activate`.
Comprueba que usas el Python correcto con `which python` (debe apuntar a `.../mario-yoshi-rl/venv/bin/python`).

### Problemas frecuentes
| Síntoma | Causa y solución |
|---|---|
| `venv/bin/activate: No such file or directory` | El venv no existe en esa carpeta: haz el paso 3 (¿falta `python3-venv`?). |
| `ModuleNotFoundError: No module named 'torch'` (o `gymnasium`, `stable_baselines3`...) | No activaste el venv o no instalaste los requisitos: `source venv/bin/activate && pip install -r requirements.txt`. |
| `No encontré la integración SuperMarioWorld2` | Falta importar la ROM (paso 4) o el SHA1 no coincide. |
| El entrenamiento corre pero los resultados no coinciden con los del equipo | Revisa que el log diga el mismo `Entorno v...` y `Inicio de cada episodio: .../Level1-1.state`, y que las variables `MARIO_*` sean las mismas (sección 5). |
| `play_human.py`, `make_state.py` o `watch_model.py` no abren ventana | Necesitan pantalla: en Windows 11 usa WSL2 con WSLg actualizado (`wsl --update`). Para entrenar no hace falta ventana. |
| Se acaba la RAM con DQN / QR-DQN | El replay ocupa ~56 MB por cada 1000 transiciones (30000 -> ~1,7 GB). Baja `--buffer`. |
| Falla la instalación de `stable-retro` | Instala `build-essential cmake` y reintenta; si persiste, avisa al equipo con el error completo. |

---

## 2. Flujo de trabajo

Con el venv activado y desde la raíz del repositorio:

```bash
# Referencia: agente aleatorio con las mismas reglas
python baseline_random.py --episodes 50                           # -> results/baseline_random.csv

# Entrenar con librería (SB3). Usa train_v2.py; train.py es la versión 1 y se conserva por reproducibilidad
python train_v2.py --algo ppo   --steps 300000 --seed 0 --n_envs 8
python train_v2.py --algo dqn   --steps 300000 --seed 0
python train_v2.py --algo qrdqn --steps 300000 --seed 0           # -> models/*.zip, models/ckpt/, runs/

# Entrenar un algoritmo PROPIO (algos/) -> models/*.pt
python train_own.py --algo dqn-own --steps 300000 --seed 0
python train_own.py --algo dqn-own --env CartPole-v1 --steps 50000   # validar ANTES de pasar a Mario

# Evaluar (todos los algoritmos, semillas 0-2) y resumir
bash eval_all.sh 300000                                           # librería
ALGOS="ppo-own dqn-own qrdqn-own" bash eval_all.sh 300000         # propios
python summarize_eval.py                                          # tabla comparada con el azar -> results/summary.csv
python plot_curves.py --algos ppo ppo-own                         # curvas librería vs. propio -> results/curves.png
tensorboard --logdir runs                                         # http://localhost:6006
```
Una evaluación suelta: `python evaluate.py --algo ppo --seed 0 --steps 300000 --episodes 20`.
`--algo` acepta: `ppo dqn qrdqn` (modelos `.zip`) y `ppo-own dqn-own qrdqn-own` (modelos `.pt`).

### Ver y entender al agente
```bash
python watch_model.py --algo ppo --model models/ppo_balanced_s0_300000 [--video videos/ppo.mp4]
python record_clips.py --algo ppo --model models/... --prefix ppo_rescate --min_rescues 1 --want 2
python action_stats.py --algo dqn --model models/... --episodes 20     # qué acciones usa y qué hace antes de morir
python rescue_stats.py --algo ppo --model models/... --episodes 20     # ¿vuelve por Baby Mario?
python tb_scalars.py ppo_balanced_s0                                   # métricas de TensorBoard en consola
python probe_hold.py                                                   # ¿los "muros" se pasan con salto sostenido?
python play_human.py                                                   # jugar a mano y verificar variables de RAM
```
No lances `watch_model.py` mientras haya un entrenamiento activo en la misma terminal.

---

## 3. Implementar un algoritmo propio

Cada persona toma UN algoritmo (PPO, DQN o QR-DQN) en su rama:

```bash
git checkout main && git pull
git checkout -b feat/ppo-propio          # o feat/dqn-propio, feat/qrdqn-propio
# editar algos/ppo_own.py (o dqn_own.py / qrdqn_own.py): el docstring trae la especificación y los TODO
python tests/test_algos_common.py        # las piezas compartidas deben seguir pasando
python train_own.py --algo ppo-own --env CartPole-v1 --steps 50000
```
Reglas completas en **`algos/README.md`**. Lo esencial: usar `make_env()` sin tocarlo, los hiperparámetros de
`algos/common.py::HYPERPARAMS`, y en DQN / QR-DQN el objetivo de bootstrap con `terminated` (nunca con el truncamiento).

---

## 4. Archivos
| Archivo | Para qué sirve |
|---|---|
| `setup_integration.py` | Agrega 10 variables de RAM a la integración de Stable-Retro (`--sram`: prueba la RAM del cartucho) |
| `check_setup.py` | Revisa la instalación (librerías, ROM, variables, prueba con el emulador) |
| `probe_sram.py` | Comprueba si Stable-Retro puede leer la RAM del cartucho |
| `wrappers.py` | Acciones discretas, cierre de mensajes, reglas de episodio, rescate de Baby Mario, recompensa, preprocesado |
| `make_env.py` | Arma el entorno completo, define perfiles de recompensa y `ENV_VERSION` |
| `make_state.py` | Crea `states/Level1-1.state` (punto de partida) jugando a mano |
| `baseline_random.py` | Agente aleatorio con las mismas reglas |
| `train.py` / `train_v2.py` | Entrena PPO / DQN / QR-DQN de librería (v2: truncamientos bien tratados, PPO multi-entorno) |
| `train_own.py` | Entrena un algoritmo propio; mismos nombres de salida y etiquetas de TensorBoard que `train_v2.py` |
| `evaluate.py` / `eval_all.sh` | Evaluación comparable de un modelo / de todos los modelos |
| `summarize_eval.py` | Resume los CSV de evaluación (media entre semillas) y compara con el azar |
| `plot_curves.py` | Curvas de aprendizaje desde TensorBoard (media ± desviación entre semillas) |
| `plot_results.py` / `run_experiments.sh` | Gráficos y lanzador de corridas en paralelo (versión inicial, sin probar) |
| `tb_scalars.py` | Imprime métricas de TensorBoard en consola (p. ej. colapso de entropía) |
| `watch_model.py` / `record_clips.py` | Ver un agente / grabar solo los episodios que cumplen una condición |
| `play_human.py` | Jugar a mano y verificar variables de RAM |
| `action_stats.py` / `rescue_stats.py` | Qué acciones usa el agente / qué hace cuando pierde a Baby Mario |
| `probe_hold.py` | Políticas con guion para ver si los "muros" se pasan con salto sostenido |
| `algos/` | Interfaz común (`load_agent`), utilidades compartidas, buffers/GAE, DQN propio y esqueletos PPO/QR-DQN |
| `states/` | Estado inicial del nivel 1-1 |
| `tests/` | Pruebas de lógica (sin ROM) |
| `docs/GITHUB.md` | Cómo trabajar en equipo con Git |
| `docs/ENTORNO.md` | Guía del entorno y diseño del rescate de Baby Mario |

---

## 5. Decisiones que deben ser iguales para todos (y declararse en el informe)
- **Versión del entorno:** `ENV_VERSION` en `make_env.py`. Resultados de versiones distintas no se pueden comparar.
- **Reglas de episodio:** termina al morir; se trunca tras 400 pasos sin progreso o 2000 pasos.
- **Recompensa y perfil** (`make_env.py`); los pesos actuales son arbitrarios.
- **Variables de entorno** (iguales al entrenar y al evaluar; si no coinciden, el modelo no carga o se evalúa distinto):
  `MARIO_RESCUE` (none | bonus | gate, por defecto gate), `MARIO_MACROS` (1 = 11 acciones en vez de 9), `MARIO_STATE` (ruta del estado inicial o `none`).
- **Evaluación:** política estocástica (por defecto; DQN / QR-DQN con epsilon 0.05) o `--deterministic`; mismas semillas de evaluación.
- **Presupuesto de pasos y número de semillas.**

## 6. Trabajo en equipo
Guía completa en `docs/GITHUB.md`. Resumen:
- Nadie trabaja directo en `main`: una rama por tarea y Pull Request revisado por otra persona.
- Cambios en `wrappers.py`, `make_env.py`, recompensa o reglas de episodio: revisión de todos y subir `ENV_VERSION`.
- Se suben los CSV pequeños de `results/`. NO se suben ROMs, `models/`, `runs/` ni videos: se comparten por Drive.
- Dejen impresos en el informe la versión del entorno, el detector de Baby Mario y el estado inicial (los scripts de entrenamiento los muestran al empezar).

## 7. Estado de verificación (con el emulador real)
| Elemento | Estado |
|---|---|
| `camera_x`, `message_box`, `recoil`, `game_mode` (15 y 18), `health` | Verificados jugando |
| `jump_state` (botón B), `tongue_x` (botón Y) | Correlacionados con los botones |
| `red_coins`, `flowers`, `deaths_level`, `camera_y` | **Sin verificar** (usar `play_human.py`) |
| Victoria del nivel (`game_mode` 0x10) y muerte normal (0x11) | **Sin verificar** |
| Rescate de Baby Mario (detector por `health` y por RAM del cartucho) | **Sin verificar** con el emulador real; lógica probada con emulador simulado |
| PPO y DQN: entrenamiento corto de 20.000 pasos | Funcionaron |
| QR-DQN (5.000 pasos) y `evaluate.py` (PPO, 2 episodios) | Funcionaron |
| Interfaz `algos/` (`train_own.py`, `load_agent`, scripts de evaluación) | Probada con CartPole, entorno falso y DQN propio en el emulador real |
| DQN propio | 6 pruebas específicas, CartPole de 50.000 pasos y prueba real de 5.000 pasos + 3 episodios. Ver `docs/DQN.md`; todavía no completa el nivel |
| `plot_results.py` y `run_experiments.sh` con datos reales | **Sin probar** |
