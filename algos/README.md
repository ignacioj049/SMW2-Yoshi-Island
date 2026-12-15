# algos/ — implementaciones propias (desde cero)

Cada integrante implementa UN algoritmo (PPO, DQN o QR-DQN) en su archivo y rama. Todo lo demás (entorno, evaluación, análisis,
gráficas) ya funciona con ellos sin cambios, porque usan la interfaz común de `algos/__init__.py`.

## Qué cuenta como "propio"
**Se permite:** `torch` (tensores, autograd, `nn`, optimizadores), `numpy`, `gymnasium`, `stable-retro` y la infraestructura de entornos
de SB3 (`DummyVecEnv`, `SubprocVecEnv`, `VecFrameStack`, `Monitor`).
**Se escribe a mano:** la pérdida, las actualizaciones, el cálculo de ventajas (GAE), el epsilon-greedy, la red objetivo y la lógica de entrenamiento.
(`buffers.py` y `common.py` ya traen buffers, GAE, redes y logger: son piezas compartidas, escritas aparte y con pruebas.)
**No se usa:** `stable_baselines3.PPO/DQN`, `sb3_contrib.QRDQN`, sus políticas ni sus buffers.
Declaren esto en el informe.

## Archivos
| Archivo | Contenido |
|---|---|
| `__init__.py` | `load_agent`, `build_agent`, `ALGOS`: lo único que usan los scripts de evaluación |
| `base.py` | Clase `Agent`: `learn`, `act`, `get_state`/`set_state`, `save`/`load`, `set_eval_epsilon` |
| `common.py` | Hiperparámetros de referencia, NatureCNN/MLP, `TBLogger`, `EpisodeTracker`, helpers de truncamiento, `make_vec_env` |
| `buffers.py` | `ReplayBuffer` (DQN/QR-DQN) y `RolloutBuffer` con GAE (PPO) |
| `random_own.py` | Agente aleatorio: PLANTILLA que muestra el patrón de `learn()` |
| `dqn_own.py` | DQN implementado: epsilon-greedy, replay, Huber, red objetivo y checkpoints; ver `docs/DQN.md` |
| `qrdqn_own.py` | QR-DQN propio con 200 cuantiles por acción y pérdida cuantil-Huber. |
| `ppo_own.py` | Esqueleto con la especificación y los TODO de PPO |
| `sb3_agents.py` | Adaptador para que los modelos de SB3 tengan la misma interfaz |

## Entrenar QR-DQN propio

Desde la raíz del repositorio, con el entorno virtual activo, las pruebas y CartPole solo necesitan
`torch`, `numpy`, `gymnasium`, `stable-baselines3` y `tensorboard`.

```bash
python tests/test_qrdqn_own.py
python train_own.py --algo qrdqn-own --env CartPole-v1 --steps 50000 --seed 0
```

Con las dependencias de `requirements.txt`, la ROM importada y la integración configurada según el
[README del proyecto](../README.md), comprueba el entorno y entrena en el nivel 1-1.

```bash
python check_setup.py
python train_own.py --algo qrdqn-own --steps 300000 --profile balanced --seed 0
python evaluate.py --algo qrdqn-own --steps 300000 --profile balanced --seed 0 --episodes 20
```

Con las opciones predeterminadas, el modelo queda en `models/qrdqn-own_balanced_s0_300000.pt`.
Puedes seguir el entrenamiento desde otra terminal con `tensorboard --logdir runs`.

## Cómo trabajar
1. `git checkout main && git pull && git checkout -b feat/ppo-propio` (o dqn / qrdqn).
2. Rellena tu `algos/<algoritmo>_own.py` siguiendo la especificación de su docstring y copiando el patrón de `random_own.py`.
3. **Valida en CartPole antes de Mario:**
   `python train_own.py --algo dqn-own --env CartPole-v1 --steps 50000` y compara con SB3 en el mismo entorno.
   Mario es lento y ruidoso: ahí no sabrás si un mal resultado es un bug o el entorno.
4. Escribe pruebas en `tests/` de lo delicado (GAE ya está probado; para QR-DQN la pérdida cuantil-Huber contra un caso a mano; para DQN el objetivo con `terminated`).
5. Entrena en Mario: `python train_own.py --algo dqn-own --steps 300000 --seed 0`.
6. Evalúa con las mismas herramientas: `ALGOS="dqn-own" bash eval_all.sh 300000`, luego `python summarize_eval.py`
   y `python plot_curves.py --algos dqn dqn-own`.
7. Pull Request; otra persona lo revisa.

## Reglas para que la comparación sea justa
- Usar `make_env()` SIN modificarlo y los hiperparámetros de `algos/common.py::HYPERPARAMS` (iguales a `train_v2.py` + defaults de SB3).
  Si cambias alguno, anótalo en el informe: si no, no se puede atribuir la diferencia a la implementación.
- **Truncamiento vs. muerte:** el objetivo de bootstrap usa SOLO `terminated` (`common.terminated_flags`) y la observación terminal real
  (`common.real_next_obs`). Confundirlos es el error que `train_v2.py` ya corrigió respecto a `train.py`.
- Mismas semillas (`common.set_seeds`) y mismas etiquetas de TensorBoard (usar `EpisodeTracker`).
- Los modelos se guardan como `.pt` con `agent.save(...)`; `train_own.py` ya lo hace con los nombres que esperan `eval_all.sh` y `summarize_eval.py`.
- Congelen `ENV_VERSION` mientras dure esta etapa: el rescate de Baby Mario y los pesos de recompensa aún están sin verificar.
