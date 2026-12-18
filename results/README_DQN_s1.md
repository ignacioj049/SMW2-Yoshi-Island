# Resultados DQN semilla 1

DQN propio y Stable-Baselines3: 300.000 pasos en CPU y 20 episodios de evaluación por modelo.

Condiciones comunes: entorno v1.5, perfil balanced, detector SRAM, rescate gate, estado Level1-1.state y 9 acciones sin macros. Evaluación estocástica con epsilon 0,05 y semilla base 1000. Hiperparámetros de referencia DQN de algos/common.py.

Librería utilizada: Stable-Baselines3 2.9.2.

| Resultado | Propio | Librería |
|---|---:|---:|
| Recompensa promedio | 101,51 | 76,09 |
| Nivel completado | 0/20 | 0/20 |
| Muerte | 17/20 | 18/20 |
| Estancamiento | 3/20 | 2/20 |
| Pérdidas de Baby Mario | 22 | 19 |
| Recuperaciones de Baby Mario | 5 | 1 |

El propio obtuvo mayor recompensa promedio, pero ninguno completó el nivel. Las pérdidas y recuperaciones son eventos acumulados en los 20 episodios. Esta comparación corresponde a una sola semilla; no permite concluir cuál implementación es mejor en general.

Los CSV son copias de las evaluaciones originales. Modelos, registros de entrenamiento y videos se conservan aparte.
