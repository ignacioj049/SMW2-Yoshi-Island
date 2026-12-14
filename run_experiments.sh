#!/usr/bin/env bash
# Lanza entrenamiento + evaluación para todas las combinaciones, varias en paralelo.
#   STEPS=100000 PARALLEL=3 ALGOS="ppo dqn qrdqn" PROFILES="balanced" SEEDS="0 1 2" ./run_experiments.sh
# Cada combinación escribe su log en logs/. Memoria: cada proceso DQN/QR-DQN usa ~1 GB con buffer 30000.
set -uo pipefail
export STEPS=${STEPS:-100000}
export EVAL_EPISODES=${EVAL_EPISODES:-20}
PARALLEL=${PARALLEL:-3}
ALGOS=${ALGOS:-"ppo dqn qrdqn"}
PROFILES=${PROFILES:-"balanced"}
SEEDS=${SEEDS:-"0 1 2"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
mkdir -p logs results models

for algo in $ALGOS; do for prof in $PROFILES; do for seed in $SEEDS; do
  echo "$algo $prof $seed"
done; done; done | xargs -P "$PARALLEL" -L 1 bash -c '
  algo=$0; prof=$1; seed=$2
  log="logs/${algo}_${prof}_s${seed}.log"
  echo "[$(date +%T)] inicio  $algo $prof s$seed (log: $log)"
  if python train.py --algo "$algo" --profile "$prof" --seed "$seed" --steps "$STEPS" > "$log" 2>&1 \
     && python evaluate.py --algo "$algo" --profile "$prof" --seed "$seed" --steps "$STEPS" \
                           --episodes "$EVAL_EPISODES" >> "$log" 2>&1; then
    echo "[$(date +%T)] fin     $algo $prof s$seed"
  else
    echo "[$(date +%T)] FALLÓ   $algo $prof s$seed (revisa $log)"
  fi
'
echo "Terminado. Resultados en results/, curvas con: tensorboard --logdir runs"
