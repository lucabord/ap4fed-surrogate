#!/bin/bash
# Script per lanciare N run di AP4Fed in sequenza e salvare i log automaticamente.
# Uso: ./run_experiments.sh [numero_run] [exp_start_id]
# Esempio: ./run_experiments.sh 5 2   → lancia EXP002..EXP006

set -e

N_RUNS=${1:-5}
START_ID=${2:-2}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Docker deve girare dalla cartella AP4Fed originale (ha data/ con FashionMNIST)
DOCKER_DIR="/Users/lucab/Desktop/THESIS/AP4Fed/AP4Fed/Docker"
PERF_DIR="$DOCKER_DIR/performance"
EXPERIMENTS_DIR="/Users/lucab/Desktop/THESIS/thesis-experiments/experiments"
DOCS_DIR="/Users/lucab/Desktop/THESIS/thesis-experiments/docs"
COMPOSE_FILE="$DOCKER_DIR/docker-compose.dynamic.voting-based.yml"
CONFIG_FILE="$DOCKER_DIR/configuration/config.json"
LOG_FILE="$SCRIPT_DIR/run_experiments.log"

# Legge la configurazione corrente dal config.json
ROUNDS=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['rounds'])")
CLIENTS=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['clients'])")
LLM=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['LLM'])")
STRATEGY=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['adaptation'])")
DATASET=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['client_details'][0]['dataset'])")
DISTR=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['client_details'][0]['data_distribution_type'])")

echo "======================================================" | tee -a "$LOG_FILE"
echo "AP4Fed Automated Experiment Runner" | tee -a "$LOG_FILE"
echo "Started: $(date)" | tee -a "$LOG_FILE"
echo "Config: $STRATEGY, $LLM, $DATASET $DISTR, $ROUNDS rounds, $CLIENTS clients" | tee -a "$LOG_FILE"
echo "Running $N_RUNS experiments (EXP$(printf '%03d' $START_ID) → EXP$(printf '%03d' $((START_ID + N_RUNS - 1))))" | tee -a "$LOG_FILE"
echo "======================================================" | tee -a "$LOG_FILE"

# Verifica che Ollama sia attivo
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "ERRORE: Ollama non è attivo. Avvia 'ollama serve' in un altro terminale." | tee -a "$LOG_FILE"
    exit 1
fi

# Verifica che Docker sia attivo
if ! docker info > /dev/null 2>&1; then
    echo "ERRORE: Docker non è attivo. Avvia Docker Desktop." | tee -a "$LOG_FILE"
    exit 1
fi

cd "$DOCKER_DIR"

for i in $(seq 0 $((N_RUNS - 1))); do
    EXP_ID=$((START_ID + i))
    EXP_NAME="EXP$(printf '%03d' $EXP_ID)_${STRATEGY}_${ROUNDS}rounds_${DATASET}_${DISTR}_$(date +%Y-%m-%d)"

    echo "" | tee -a "$LOG_FILE"
    echo "------------------------------------------------------" | tee -a "$LOG_FILE"
    echo "[$((i+1))/$N_RUNS] Avvio $EXP_NAME" | tee -a "$LOG_FILE"
    echo "Ora: $(date)" | tee -a "$LOG_FILE"
    echo "------------------------------------------------------" | tee -a "$LOG_FILE"

    # Pulizia performance precedenti
    rm -rf "$PERF_DIR"
    mkdir -p "$PERF_DIR"

    # Avvia l'esperimento (--build solo alla prima run, poi usa cache)
    if [ $i -eq 0 ]; then
        docker compose -f "$COMPOSE_FILE" up --build >> "$LOG_FILE" 2>&1
    else
        docker compose -f "$COMPOSE_FILE" up >> "$LOG_FILE" 2>&1
    fi

    DOCKER_EXIT=$?
    docker compose -f "$COMPOSE_FILE" down >> "$LOG_FILE" 2>&1

    echo "Docker terminato con codice $DOCKER_EXIT alle $(date)" | tee -a "$LOG_FILE"

    # Salva i risultati
    EXP_OUT_DIR="$EXPERIMENTS_DIR/$EXP_NAME"
    mkdir -p "$EXP_OUT_DIR/round_rationales"

    if [ -f "$PERF_DIR/FLwithAP_performance_metrics.csv" ]; then
        cp "$PERF_DIR/FLwithAP_performance_metrics.csv" "$EXP_OUT_DIR/"
        cp "$PERF_DIR/FLwithAP_adaptation_rationales.csv" "$EXP_OUT_DIR/" 2>/dev/null || true
        cp "$PERF_DIR/"*round*.csv "$EXP_OUT_DIR/round_rationales/" 2>/dev/null || true
        cp "$PERF_DIR/"*round*.txt "$EXP_OUT_DIR/round_rationales/" 2>/dev/null || true

        # Estrai Val F1 finale e agent time medio
        FINAL_F1=$(python3 -c "
import csv
rows = list(csv.DictReader(open('$EXP_OUT_DIR/FLwithAP_performance_metrics.csv')))
f1s = [r.get('Val F1','') for r in rows if r.get('Val F1','').strip()]
print(f1s[-1] if f1s else 'N/A')
" 2>/dev/null || echo "N/A")

        AVG_AGENT=$(python3 -c "
import csv
rows = list(csv.DictReader(open('$EXP_OUT_DIR/FLwithAP_performance_metrics.csv')))
times = [float(r.get('Agent Time (s)',0) or 0) for r in rows if r.get('Agent Time (s)','').strip()]
print(f'{sum(times)/len(times):.1f}' if times else 'N/A')
" 2>/dev/null || echo "N/A")

        echo "Risultati $EXP_NAME: Val F1=$FINAL_F1, Agent Time avg=${AVG_AGENT}s" | tee -a "$LOG_FILE"

        # Crea documento markdown dell'esperimento
        cat > "$DOCS_DIR/$EXP_NAME.md" << MDEOF
# $EXP_NAME

## Configurazione

| Parametro | Valore |
|---|---|
| Strategia agenti | $STRATEGY |
| LLM | $LLM |
| Dataset | $DATASET |
| Distribuzione | $DISTR |
| Round | $ROUNDS |
| Client | $CLIENTS |
| Data | $(date +%Y-%m-%d) |

## Risultati

- **Val F1 finale:** $FINAL_F1
- **Agent Time medio:** ${AVG_AGENT}s

## File dati

- \`experiments/$EXP_NAME/FLwithAP_performance_metrics.csv\`
- \`experiments/$EXP_NAME/FLwithAP_adaptation_rationales.csv\`
MDEOF

        # Commit su thesis-experiments
        cd "$EXPERIMENTS_DIR/.."
        git add "experiments/$EXP_NAME" "docs/$EXP_NAME.md" >> "$LOG_FILE" 2>&1
        git commit -m "$EXP_NAME: Val F1=$FINAL_F1, avg agent time ${AVG_AGENT}s" >> "$LOG_FILE" 2>&1
        cd "$DOCKER_DIR"

        echo "Salvato e committato: $EXP_NAME" | tee -a "$LOG_FILE"
    else
        echo "ATTENZIONE: nessun file di performance trovato per $EXP_NAME" | tee -a "$LOG_FILE"
    fi

    # Pausa tra run (30 secondi per far raffreddare il sistema)
    if [ $i -lt $((N_RUNS - 1)) ]; then
        echo "Pausa 30s prima della prossima run..." | tee -a "$LOG_FILE"
        sleep 30
    fi
done

echo "" | tee -a "$LOG_FILE"
echo "======================================================" | tee -a "$LOG_FILE"
echo "Tutte le run completate: $(date)" | tee -a "$LOG_FILE"
echo "======================================================" | tee -a "$LOG_FILE"

# Aggiorna README di thesis-experiments con il riepilogo
python3 -c "
import csv, os, glob

experiments_dir = '$EXPERIMENTS_DIR'
docs_dir = '$DOCS_DIR'

rows = []
for exp_dir in sorted(glob.glob(experiments_dir + '/EXP*')):
    name = os.path.basename(exp_dir)
    parts = name.split('_')
    exp_id = parts[0]
    metrics_file = os.path.join(exp_dir, 'FLwithAP_performance_metrics.csv')
    if not os.path.exists(metrics_file):
        continue
    data = list(csv.DictReader(open(metrics_file)))
    f1s = [r.get('Val F1','') for r in data if r.get('Val F1','').strip()]
    final_f1 = f1s[-1] if f1s else 'N/A'
    date = name.split('_')[-1] if name.split('_')[-1].count('-') == 2 else 'N/A'
    strategy = parts[1] if len(parts) > 1 else 'N/A'
    rounds = parts[2].replace('rounds','') if len(parts) > 2 else 'N/A'
    dataset = parts[3] if len(parts) > 3 else 'N/A'
    distr = parts[4] if len(parts) > 4 else 'N/A'
    rows.append(f'| {exp_id} | {strategy} | {rounds} | {dataset} | {distr} | {date} | {final_f1} | |')

readme = '''# Thesis Experiments

Log e documentazione di tutti gli esperimenti della tesi magistrale su modelli surrogati per agenti LLM in AP4Fed.

## Struttura

\`\`\`
experiments/    ← dati grezzi (CSV, log)
docs/           ← documentazione di ogni esperimento (Markdown)
\`\`\`

## Naming convention

\`EXP{NNN}_{strategia}_{rounds}rounds_{dataset}_{distribuzione}_{YYYY-MM-DD}\`

## Esperimenti

| ID | Strategia | Round | Dataset | Distr. | Data | Val F1 finale | Note |
|---|---|---|---|---|---|---|---|
''' + '\n'.join(rows) + '\n'

open('$EXPERIMENTS_DIR/../README.md', 'w').write(readme)
print('README aggiornato con', len(rows), 'esperimenti')
"

cd "$EXPERIMENTS_DIR/.."
git add README.md >> "$LOG_FILE" 2>&1
git commit -m "Update README: all experiments summary" >> "$LOG_FILE" 2>&1 || true
echo "README thesis-experiments aggiornato." | tee -a "$LOG_FILE"
