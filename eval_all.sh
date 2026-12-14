#!/usr/bin/env bash
# Evalúa PPO, DQN y QR-DQN (semillas 0, 1, 2) con evaluate.py y deja un CSV por modelo en results/.
#   bash eval_all.sh                              # solo los modelos de 100000 pasos (9 evaluaciones)
#   bash eval_all.sh 25000 50000 75000 100000     # varios checkpoints (36 evaluaciones, tarda horas)
# Variables opcionales:
#   PROFILE=balanced-macro   nombre de la variante en los archivos (corridas con MARIO_MACROS=1 -> balanced-macro)
#   ALGOS="dqn"  SEEDS="0"   subconjunto de algoritmos / semillas       EPISODES=20   episodios por modelo
#   ALGOS="ppo-own dqn-own qrdqn-own"   evalúa los algoritmos propios (modelos .pt de train_own.py)
# Ejemplo para un piloto con macro-acciones:
#   MARIO_MACROS=1 PROFILE=balanced-macro ALGOS=dqn SEEDS=0 bash eval_all.sh 50000
# Busca cada modelo (.zip de SB3 o .pt de los propios) en: models/<nombre>_<N>, models/ckpt/<nombre>_<N>_steps, models/<nombre>_<N>_steps
STEPS="${*:-100000}"
EPISODES="${EPISODES:-20}"
PROFILE="${PROFILE:-balanced}"
ALGOS="${ALGOS:-ppo dqn qrdqn}"
SEEDS="${SEEDS:-0 1 2}"
mkdir -p results
for algo in $ALGOS; do
  for s in $SEEDS; do
    for n in $STEPS; do
      name="${algo}_${PROFILE}_s${s}"
      model=""
      for cand in "models/${name}_${n}" "models/ckpt/${name}_${n}_steps" "models/${name}_${n}_steps"; do
        if [ -f "${cand}.zip" ] || [ -f "${cand}.pt" ]; then model="$cand"; break; fi
      done
      if [ -z "$model" ]; then echo ">> NO ENCONTRADO: ${name} ${n}"; continue; fi
      echo ">> ${algo} s${s} ${n}  ($model)"
      python evaluate.py --algo "$algo" --seed "$s" --model "$model" --episodes "$EPISODES" \
        --out "results/eval_${algo}_${PROFILE}_s${s}_${n}.csv"
    done
  done
done
