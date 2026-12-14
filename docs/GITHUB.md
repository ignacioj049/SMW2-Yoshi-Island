# Subir el proyecto a GitHub y trabajar en equipo

## 1. Preparar Git (una vez por persona)
    sudo apt install git gh          # Ubuntu / WSL2
    git config --global user.name "Tu Nombre"
    git config --global user.email "tu@correo.com"
    gh auth login                    # GitHub.com, HTTPS, "Login with a web browser"

## 2. Crear el repositorio (quien lo sube primero)
En github.com: **New repository**, nombre `mario-yoshi-rl`, **Private**, SIN README ni .gitignore (ya vienen en el proyecto).

## 3. Primer commit
    cd mario-yoshi-rl
    git init
    git add .
    git status        # REVISA: no deben aparecer roms/, venv/, models/, runs/, videos/ ni *.zip
    git commit -m "Versión inicial: entorno, wrappers, PPO/DQN/QR-DQN, evaluación"
    git branch -M main
    git remote add origin https://github.com/TU_USUARIO/mario-yoshi-rl.git
    git push -u origin main

## 4. Agregar compañeros
Settings -> Collaborators -> Add people. Cada uno:

    git clone https://github.com/TU_USUARIO/mario-yoshi-rl.git
    cd mario-yoshi-rl
    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    python -m retro.import roms/       # con su propia ROM
    python setup_integration.py
    # copiar states/Level1-1.state (si no viene en el repo)

## 5. Reglas del equipo
- `main` siempre funcional. Una rama por tarea: `git checkout -b feat/rescate-baby-mario`, y Pull Request revisado por otra persona.
- Antes de empezar: `git checkout main && git pull`.
- Cambios en `wrappers.py`, `make_env.py`, recompensa o reglas de episodio: revisión de todos y subir `ENV_VERSION`.
- Se suben los CSV pequeños de `results/`; NO modelos, logs ni videos (usar Drive).
- Usen Issues para las tareas ("ajustar rescate de Baby Mario", "PPO propio") y asígnenlas.

## 6. Implementaciones propias
Una rama por persona (`feat/ppo-propio`, `feat/dqn-propio`, `feat/qrdqn-propio`); cada una rellena su archivo en `algos/` (`ppo_own.py`, `dqn_own.py`, `qrdqn_own.py`).
Se usa `make_env()` sin modificarlo y la interfaz común (`algos/base.py`), así `eval_all.sh`, `summarize_eval.py` y `plot_curves.py` funcionan sin cambios. Las piezas compartidas (`algos/common.py`, `algos/buffers.py`, `algos/base.py`) las toca solo quien lo acuerde con el equipo, con revisión de todos. Ver `algos/README.md`.

## 7. Archivo de estado inicial
`states/Level1-1.state` define el punto de partida. Si falta, el entorno usa otro en silencio y los resultados no son comparables. Opciones: subirlo al repo (privado) o pasarlo por Drive. Verifiquen siempre la línea "Inicio de cada episodio" que imprime `train_v2.py`.
