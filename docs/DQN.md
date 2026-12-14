# DQN propio

`algos/dqn_own.py` implementa DQN con PyTorch, sin usar el algoritmo, las políticas
ni los buffers de SB3. Usa el encoder y el replay compartidos del proyecto y los
valores de `algos/common.py::HYPERPARAMS["dqn"]`.

La red predice un valor por acción. El entrenamiento usa epsilon-greedy, pérdida
Huber, Adam, recorte del gradiente y una copia dura de la red objetivo cada 1000
pasos. El bootstrap utiliza la observación terminal real y solo se anula ante
`terminated`; los límites de tiempo permiten bootstrap.

## Validación sin ROM

```bash
python tests/test_dqn_own.py
python tests/test_algos_common.py
python train_own.py --algo dqn-own --env CartPole-v1 --steps 50000 --seed 0
```

Para repetir la comparación completa de CartPole con SB3, incluyendo los
20 episodios de evaluación y el CSV:

```bash
python validate_dqn_cartpole.py
```

Las pruebas de DQN cubren objetivos calculados a mano, observaciones terminales
frente al reset automático, Huber, calentamiento, frecuencia de actualizaciones,
copia de la red objetivo, epsilon de evaluación, entrada de imágenes,
checkpoints y métricas de TensorBoard. Incluyen entrenamiento corto en CartPole.

### Resultado de la validación del 14 de diciembre de 2026

50.000 pasos, semilla de entrenamiento 0, CPU, hiperparámetros de referencia
sin cambios. Evaluación determinista de 20 episodios con semillas 10000–10019:

| Implementación | Recompensa media | Desviación estándar | Mínimo | Máximo |
|---|---:|---:|---:|---:|
| DQN propio | 360,50 | 111,46 | 115 | 500 |
| DQN de SB3 | 94,15 | 17,45 | 66 | 140 |

Datos en `results/dqn_cartpole_validation.csv`. Para SB3 se utilizó `MlpPolicy`
con todos los valores de `HYPERPARAMS["dqn"]`, incluido `adam_eps`. Ambas redes
tienen dos capas ocultas de 64 unidades con ReLU. Versiones: Python 3.12.10,
PyTorch 2.15.0, Stable-Baselines3 2.9.2, Gymnasium 1.4.0 y NumPy 2.5.5.

Es una comprobación funcional con una sola semilla de entrenamiento; no permite
concluir que una implementación sea mejor. Falta repetir con varias semillas.
Pasaron las seis pruebas de DQN, las once compartidas y
las suites existentes de wrappers, creación del entorno e integración simulada.

### Prueba funcional en Yoshi's Island

Se ejecutó Stable-Retro 1.0.1 en Ubuntu/WSL con la ROM USA cuyo SHA1 es
`c807f2856f44fb84326fac5b462340dcdd0471f8`, el estado `Level1-1.state`, entorno
v1.3, perfil balanced, rescate gate, detector health y 9 acciones.
Se utilizó una integración local con las variables WRAM de `setup_integration.py`
y los tipos originales de health/coins/lives, conservando la instalación previa.

La prueba inicial ejecutó 120 pasos y registró avance de camera_x de 0 a 583.
Después se entrenó DQN durante 5.000 pasos con los hiperparámetros de referencia:
750 actualizaciones, modelo guardado y pesos finitos. La carga del modelo y la
evaluación estocástica con epsilon 0.05 también funcionaron:

| Episodio | Pasos | max_x | Recompensa | Fin |
|---|---:|---:|---:|---|
| 0 | 157 | 670 | 22,00 | Muerte |
| 1 | 154 | 606 | 22,10 | Muerte |
| 2 | 943 | 1535 | 109,20 | Muerte |

CSV: `results/eval_dqn-own_balanced_s0_5000_smoke.csv`. Modelo local:
`models/dqn-own_balanced_s0_5000.pt`; logs: `runs/dqn-own_balanced_s0_1/`.
Es una prueba funcional corta: no se completó el nivel y no sustituye los
experimentos de 300.000 pasos con varias semillas.

## Entrenamiento en Mario

Tras preparar Stable-Retro y la ROM siguiendo el README:

```bash
python train_own.py --algo dqn-own --steps 300000 --seed 0
python evaluate.py --algo dqn-own --steps 300000 --seed 0 --episodes 20
python plot_curves.py --algos dqn dqn-own
```

Se conservan el entorno, las recompensas y los hiperparámetros compartidos.
`--buffer` permite reducir el consumo de memoria, pero hay que declarar ese
cambio al comparar experimentos.

## Modelos guardados

Los `.pt` guardan ambas redes, el optimizador, el generador de exploración,
epsilon y los contadores. Se cargan mediante `load_agent("dqn-own", ruta)`.
`act(..., deterministic=True)` siempre elige argmax; en evaluación estocástica
se usa el epsilon fijado con `set_eval_epsilon`.

El replay y el estado del entorno no se guardan. Una nueva llamada a `learn`
añade pasos al contador, reinicia el entorno y el replay, y repite el
calentamiento. No reproduce una continuación exacta del entrenamiento anterior.
