# Guía del entorno (para todo el grupo)

Entorno: `SuperMarioWorld2-Snes-v0` (Stable-Retro) + wrappers propios. Versión actual: **v1.5** (`ENV_VERSION` en `make_env.py`).
Los resultados de versiones distintas del entorno **no se pueden comparar entre sí**.
La v1.4 detecta pérdidas sin `recoil` al bajar el contador positivo y evita interpretar las pausas de una planta como rescates. Los modelos entrenados con v1.3 conservan esa configuración histórica.
La v1.5 corrige la lectura del contador de estrellas (`health`: `<u2`). Ejecutar `python setup_integration.py` para actualizarla. No cambia recompensas ni hiperparámetros.
Para evitar rescates falsos al recoger estrellas, usar `sram`: ejecutar `python setup_integration.py --sram` y comprobar `ACCESIBLE_Y_CONSISTENTE` con `python probe_sram.py`. Todos deben usar el mismo detector para comparar resultados.

## 1. Cómo se arma (orden de wrappers, `make_env.py`)

| Orden | Wrapper | Qué hace |
|---|---|---|
| 1 | `SkipMessageBox` | Cierra solo los cuadros de mensaje del tutorial (pulsa A) |
| 2 | `DiscreteActions` | 12 botones → 9 acciones simétricas |
| 3 | `FrameSkip` | Repite cada acción 4 frames |
| 4 | `RandomNoopStart` | Inicio con 1 a 15 pasos sin acción (el emulador es determinista) |
| 5 | `EpisodeRules` | Muerte = fin; se corta tras 400 pasos sin progreso o 2000 pasos |
| 6 | `BabyMarioRescue` | Detecta cuándo Yoshi pierde y recupera a Baby Mario |
| 7 | `MultiRewardShaping` | Recompensa = progreso + ítems + riesgo (cada componente se registra por separado) |
| 8 | `GrayResize` | Grises 84×84 (SB3 apila 4 cuadros con `VecFrameStack`) |

## 2. Uso en un script propio

```python
from make_env import make_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

env = VecFrameStack(DummyVecEnv([lambda: make_env("balanced", seed=0)]), 4)   # solo UN emulador por proceso
```
No cambies las reglas del entorno en tu propio script: para eso usa `make_env.py` y avisa al grupo.
Para entrenar y evaluar usa `train.py` / `evaluate.py`, que ya aplican el protocolo común.

## 3. Baby Mario: ¿"debe volver sí o sí"?

Ningún diseño de recompensa **obliga** a un agente de RL a hacer algo; lo que se puede lograr es que ignorar a Baby Mario
sea **siempre peor** que ir a buscarlo. `make_env.RESCUE_MODE` elige cómo (por defecto `"gate"`; se cambia con
`MARIO_RESCUE=bonus python train.py ...`):

| Modo | Qué hace |
|---|---|
| `none` | La recompensa no sabe de Baby Mario (comportamiento de v1.0) |
| `bonus` | Recuperar a Baby Mario suma +5 al componente de riesgo (igual a la penalización por golpe) |
| `gate` | Además, el **progreso queda diferido** mientras Baby Mario está perdido: se acredita al recuperarlo y se **pierde** si Yoshi muere antes |

Decisiones y por qué:
- El bonus es **igual** a la penalización por golpe (5): golpe + rescate = 0 neto. Si fuera mayor, el agente aprendería a hacerse golpear para cobrar el rescate (hay una prueba que lo verifica).
- En `gate` hay un **seguro anti-fallo**: si pasan 300 pasos "perdido", se libera el estado (sin bonus) para que una mala detección no bloquee todo el progreso.
- **Debe ser el mismo modo en entrenamiento y evaluación**, y para todos los algoritmos.

Cómo se detecta (`info["baby_detector"]` dice cuál se está usando):
- **`health` (por defecto, RAM normal):** registra la pérdida al aparecer `recoil` o bajar el contador positivo. El rescate se reconoce al subir `health`; para pérdidas detectadas por golpe también admite un contador quieto 12 pasos. Una pausa tras una pérdida sin `recoil` no genera un rescate.
  Validación parcial: golpes y pérdidas por plantas reproducidos en 20 episodios del emulador. Puede fallar, por ejemplo, si Yoshi recoge una estrella estando Baby perdido.
- **`sram` (experimental):** el juego guarda el estado de Baby Mario en la RAM del cartucho (`$7001B2`: 0 = flotando, `0x4000` = capturado, `0x8000` = sobre Yoshi).
  La prueba local pasó sin rescates falsos al aumentar el contador. Comprobar cada instalación con `python probe_sram.py`; sin SRAM, `health` conserva su limitación con estrellas.

Qué NO resuelve: un agente que explora al azar rara vez encuentra a Baby Mario, así que el rescate puede costar mucho aprenderlo.
Si hiciera falta una señal más densa (distancia a Baby Mario), requeriría la posición de su sprite en la RAM del cartucho.

## 4. Variables disponibles en `info` (por paso)

`camera_x`, `camera_y`, `health`, `coins`, `lives`, `game_mode`, `recoil`, `red_coins`, `flowers`, `deaths_level`, `message_box`, `jump_state`, `tongue_x`,
y las que agregan los wrappers: `max_x`, `death`, `level_clear`, `end_reason`, `baby_lost`, `rescued`, `baby_detector`,
`ep_r_progress`, `ep_r_items`, `ep_r_damage`, `ep_hits`, `ep_rescues`, `ep_lost_events`, `ep_lost_steps`, `rescue_timeouts`.

## 5. Estado de verificación (con el emulador real)

| Elemento | Estado |
|---|---|
| `camera_x`, `message_box`, `recoil`, `game_mode` (15 y 18), `health` | Verificados jugando |
| `jump_state` (B), `tongue_x` (Y) | Correlacionados con los botones |
| `red_coins`, `flowers`, `deaths_level`, `camera_y` | **Sin verificar** |
| `game_mode` 0x10 (victoria) y 0x11 (muerte normal) | **Sin verificar** |
| Detector de rescate (`health`) y RAM del cartucho | **Sin verificar** |
| PPO, DQN, QR-DQN: entrenan y evalúan de punta a punta (pruebas cortas) | OK |
| Lógica de wrappers, recompensa y rescate | Probada con un emulador **simulado** (`tests/`), no con el real |

## 6. Hiperparámetros actuales (sin ajustar; cambiarlos obliga a repetir todo)

| Algoritmo | Valores (ver `train.py`) |
|---|---|
| PPO | `n_steps=512`, `batch_size=64`, `n_epochs=4`, lr por defecto de SB3 (3e-4) |
| DQN | `buffer=30000`, `learning_starts=2000`, `train_freq=4`, `target_update=1000`, `exploration_fraction=0.3`, lr por defecto de SB3 |
| QR-DQN | igual que DQN; **su lr por defecto en las pruebas fue 5e-5 y el de DQN 1e-4**: decidir un valor común antes del experimento principal |

## 7. Entrega de la parte de Ignacio (Entorno + PPO) y qué sigue

Checklist (marcar en GitHub):
- [ ] `python check_setup.py` sin fallas
- [ ] `python tests/test_wrappers.py`, `tests/test_make_env.py`, `tests/test_integration.py` pasan
- [ ] `python probe_sram.py` → anotar el veredicto en el issue correspondiente
- [ ] `python play_human.py`: perder y recuperar a Baby Mario → ¿aparece `baby_lost` y luego `ep_rescues: 0 -> 1`? Anotar los pasos y `health` en cada evento
- [ ] Si el detector falla: ajustar `stable_steps` / `max_lost_steps` en `BabyMarioRescue` o usar `MARIO_RESCUE=bonus`; subir `ENV_VERSION` si se cambia algo
- [ ] Baseline aleatorio de 50 episodios con el entorno final (`python baseline_random.py --episodes 50`)
- [ ] PPO: corrida de prueba de 20.000 pasos con el entorno v1.1 y revisar TensorBoard
- [ ] Etiquetar la versión: `git tag env-v1.1`

Para el resto del grupo (según la planificación):
- **Jocabed (DQN + análisis):** `python train.py --algo dqn ...`, `evaluate.py`, `plot_results.py`.
- **Juan (Recompensas + QR-DQN):** pesos de los perfiles en `make_env.PROFILES`; verificar `red_coins`, `flowers`, victoria con `play_human.py`; `python train.py --algo qrdqn ...`.
