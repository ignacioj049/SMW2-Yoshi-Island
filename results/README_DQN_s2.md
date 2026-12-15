# Resultados DQN semilla 2

DQN propio y Stable-Baselines3: 300.000 pasos en CPU y 20 episodios de evaluación por modelo.

Condiciones comunes: entorno v1.5, perfil balanced, detector SRAM, rescate gate, estado Level1-1.state y 9 acciones sin macros. Evaluación estocástica con epsilon 0,05 y semilla base 1000. Hiperparámetros de referencia DQN de algos/common.py.

Librería utilizada: Stable-Baselines3 2.9.2.

| Resultado | Propio | Librería |
|---|---:|---:|
| Recompensa promedio | 66,85 | 50,04 |
| Nivel completado | 0/20 | 0/20 |
| Muerte | 16/20 | 20/20 |
| Estancamiento | 4/20 | 0/20 |
| Pérdidas de Baby Mario | 26 | 28 |
| Recuperaciones de Baby Mario | 9 | 8 |

El propio obtuvo mayor recompensa promedio, pero ninguno completó el nivel. Las pérdidas y recuperaciones son eventos acumulados en los 20 episodios. Esta comparación corresponde a una sola semilla; no permite concluir cuál implementación es mejor en general.

Los CSV son copias de las evaluaciones originales. Modelos, registros de entrenamiento y videos se conservan aparte.
