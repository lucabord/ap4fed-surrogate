# AP4Fed Surrogate

Fork sperimentale di AP4Fed per la tesi. Serve a eseguire campagne Federated
Learning in Docker e a registrare le chiamate agli agenti LLM che decidono gli
architectural pattern da attivare nei round successivi.

Il repository dei risultati e separato:

```text
~/TESI/
├── ap4fed-surrogate/     # codice
└── thesis-experiments/   # output degli esperimenti
```

## Cosa fa

Ogni run avvia:

- 1 server Flower
- 5 client
- 10 round FL
- agenti LLM remoti tramite Hugging Face router / Nscale

Le due modalita ufficiali sono:

| Modalita | Dataset | Modello | Distribuzione |
|---|---|---|---|
| `testo` | AGNEWS | MLP | 2 client IID + 3 client non-IID |
| `immagine` | FashionMNIST | CNN 16k | 2 client IID + 3 client non-IID |

La configurazione corrente di riferimento usa:

- `adaptation: voting`
- `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`
- `max_output_tokens: 4096`
- `timeout_seconds: 180`
- `max_retries: 0`

## File importanti

```text
Docker/
├── configuration/config.json          # config usata dalla run manuale
├── experiment_configs/testo.json      # template pipeline testo
├── experiment_configs/immagine.json   # template pipeline immagine
├── experiment_pipeline.py             # esegue, valida e archivia le campagne
├── hf_client.py                       # client LLM remoto
├── docker-compose.dynamic.voting-based.yml
├── docker-compose.dynamic.role-based.yml
└── docker-compose.dynamic.debate-based.yml
```

La pipeline copia temporaneamente uno dei file in `experiment_configs/` dentro
`Docker/configuration/config.json`, esegue Docker Compose, salva gli output in
`thesis-experiments` e poi ripristina la config precedente.

## Prerequisiti

```bash
python3 --version
docker info
docker compose version
git --version
```

Serve anche un token Hugging Face nella shell in cui lanci l'esperimento:

```bash
export HF_TOKEN="<token>"
```

Requisiti pratici consigliati per una campagna completa: almeno 8 vCPU, 16 GB
RAM e 25 GB liberi.

## Setup iniziale

```bash
mkdir -p ~/TESI
cd ~/TESI
git clone https://github.com/lucabord/ap4fed-surrogate.git
git clone https://github.com/lucabord/thesis-experiments.git
cd ~/TESI/ap4fed-surrogate
git switch final_configuration
git pull --ff-only
```

Prima di una campagna ufficiale, lavora da un branch dedicato e committa la
configurazione:

```bash
git switch -c experiment/EXP003_MIXED_V6
git status
git add Docker/experiment_configs Docker/configuration/config.json
git commit -m "EXP003_MIXED_V6: configure experiment"
```

Il manifest dovrebbe poi registrare `dirty: false`. Se e `true`, i risultati
sono ancora utilizzabili, ma la riproducibilita Git e meno forte.

## Configurare run, round e token

I parametri principali stanno nei JSON:

```bash
nano Docker/experiment_configs/testo.json
nano Docker/experiment_configs/immagine.json
```

Campi principali:

```json
{
  "rounds": 10,
  "clients": 5,
  "clients_per_round": 5,
  "adaptation": "voting",
  "llm_settings": {
    "max_output_tokens": 4096,
    "timeout_seconds": 180,
    "max_retries": 0
  }
}
```

Nota sui round: `rounds` e un campo di configurazione, non un flag della
pipeline. La pipeline ufficiale oggi accetta solo `rounds: 10`; se lo cambi,
`experiment_pipeline.py` rifiuta la config. Per run manuali puoi cambiare
`Docker/configuration/config.json` e usare anche `NUM_ROUNDS`, ma gli esperimenti
ufficiali devono restare a 10 round.

## Comandi VM per gli esperimenti

Preparazione comune:

```bash
cd ~/TESI/ap4fed-surrogate
git switch baselines_never_random_expdriven
git pull --ff-only origin baselines_never_random_expdriven
git status
```

Per gli esperimenti LLM serve esportare il token Hugging Face nella stessa shell
da cui si lancia la pipeline:

```bash
export HF_TOKEN="<token-hugging-face>"
echo "$HF_TOKEN"
```

`export HF_TOKEN=...` vale solo per l'utente/sessione corrente. Se un altro
utente entra nella VM, deve esportare di nuovo il token oppure passarlo
direttamente nel comando `sudo env HF_TOKEN="..."`. Quando usi
`sudo env HF_TOKEN="$HF_TOKEN"`, la variabile deve gia essere valorizzata nella
shell corrente.

### Baseline senza LLM

Queste baseline non usano Hugging Face e non richiedono `HF_TOKEN`:

- `never`: nessuna adattazione, `adaptation=None`
- `random`: adattazione casuale, `adaptation=Random`
- `expert_driven`: regole euristiche AP4Fed, `adaptation=Expert-Driven`

Dry run:

```bash
sudo env \
  python3 Docker/baseline_pipeline.py EXP_BASELINES \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --baselines never random expert_driven \
  --modalities testo immagine \
  --dry-run
```

Run completa:

```bash
sudo env \
  python3 Docker/baseline_pipeline.py EXP_BASELINES \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --baselines never random expert_driven \
  --modalities testo immagine
```

Resume:

```bash
sudo env \
  python3 Docker/baseline_pipeline.py EXP_BASELINES \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --baselines never random expert_driven \
  --modalities testo immagine \
  --resume
```

### LLM voting

```bash
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token-hugging-face>"

python3 - <<'PY'
import json
from pathlib import Path

for name in ["testo.json", "immagine.json"]:
    p = Path("Docker/experiment_configs") / name
    data = json.loads(p.read_text())
    data["adaptation"] = "voting"
    p.write_text(json.dumps(data, indent=2) + "\n")
PY

sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_LLM_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --modalities testo immagine
```

### LLM role

```bash
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token-hugging-face>"

python3 - <<'PY'
import json
from pathlib import Path

for name in ["testo.json", "immagine.json"]:
    p = Path("Docker/experiment_configs") / name
    data = json.loads(p.read_text())
    data["adaptation"] = "role"
    p.write_text(json.dumps(data, indent=2) + "\n")
PY

sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_LLM_ROLE \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --modalities testo immagine
```

### LLM debate

```bash
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token-hugging-face>"

python3 - <<'PY'
import json
from pathlib import Path

for name in ["testo.json", "immagine.json"]:
    p = Path("Docker/experiment_configs") / name
    data = json.loads(p.read_text())
    data["adaptation"] = "debate"
    p.write_text(json.dumps(data, indent=2) + "\n")
PY

sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_LLM_DEBATE \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --modalities testo immagine
```

### C1: cache nearest-neighbor adattiva

La policy `caching` costruisce una cache esclusivamente durante la run corrente.
Le prime 5 decisioni valide usano il coordinamento LLM configurato; in seguito
la policy riusa la decisione finale del vicino più prossimo quando la confidenza
supera la soglia. Le decisioni provenienti dalla cache non vengono mai reinserite.

#### Funzionamento implementato

Per ogni decisione successiva a un round FL viene costruito uno stato di 19
feature, composto da:

- 9 metriche del round corrente: F1, tempi medi/minimi/massimi di training e
  comunicazione, tempo FL senza overhead dell'agente e JSD media tra i client;
- 5 variazioni rispetto al round precedente per F1, training, comunicazione,
  tempo FL senza agente e JSD;
- 5 elementi di contesto: avanzamento della run, stato corrente di CS/MC/HDH e
  numero di client partecipanti.

`Agent Time (s)` viene sottratto da `Total Time of FL Round` prima di costruire
lo stato, così il costo della policy non influenza la ricerca del vicino. La JSD
è la media aritmetica dei valori finiti dei client, non l'ultimo valore presente.
Dal secondo round, se manca una metrica corrente o precedente, lo stato è
considerato invalido: viene eseguito il fallback LLM, ma la decisione non entra
nella cache e nessun valore mancante viene sostituito artificialmente con zero.

Durante il cold start la cache raccoglie soltanto le decisioni finali prodotte
dal fallback LLM. Raggiunte `caching_cold_start_rounds` entry valide, le feature
sono normalizzate con z-score usando media e deviazione standard della cache. La
distanza è euclidea pesata; i pesi adattivi derivano dalla variabilità relativa
delle feature e sono regolarizzati al 50% verso pesi uniformi. I pesi e le
statistiche di normalizzazione vengono ricalcolati soltanto dopo una nuova
decisione LLM valida.

La confidenza del vicino è `1 / (1 + distanza)`. Se raggiunge
`caching_confidence_threshold`, viene applicata una copia della decisione finale
memorizzata, senza reinserirla. In caso contrario viene richiamata l'implementazione
esistente di voting, role o debate. La cache non contiene voti individuali,
razionali o passaggi intermedi. Quando Client Selector è ON, anche
`selection_value` viene memorizzato e nuovamente validato prima dell'applicazione.

Configurazione principale:

```json
{
  "adaptation": "caching",
  "caching_fallback": "voting",
  "caching_cold_start_rounds": 5,
  "caching_confidence_threshold": 0.5,
  "LLM": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
}
```

`caching_fallback` accetta `voting`, `role` o `debate`. La topologia Compose è
quella voting-based; la strategia di fallback viene scelta internamente dalla
policy.

Dry run della campagna ufficiale (10 ripetizioni per modalità):

```bash
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token-hugging-face>"

sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_C1_CACHE_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --config-dir Docker/experiment_configs/caching \
  --runs 10 \
  --modalities testo immagine \
  --dry-run
```

Campagna completa:

```bash
sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_C1_CACHE_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --config-dir Docker/experiment_configs/caching \
  --runs 10 \
  --modalities testo immagine
```

Ripresa senza sovrascrivere run già complete e valide:

```bash
sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_C1_CACHE_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --config-dir Docker/experiment_configs/caching \
  --runs 10 \
  --modalities testo immagine \
  --resume
```

Ogni run caching archivia anche `FLwithAP_caching_decisions.csv`, con una riga
per ciascuna delle 9 decisioni adattive, le 19 feature di stato, sorgente della
decisione, diagnostica del vicino, dimensione della cache, pesi adattivi e tempi
separati di surrogate e fallback LLM. Il CSV contiene esclusivamente la decisione
finale applicata; le chiamate e i razionali dei singoli agenti restano in
`FLwithAP_agent_metrics.csv` e nei log esistenti.

La pipeline controlla inoltre che ci siano esattamente 9 decisioni adattive in
una run da 10 round, che la cache cresca soltanto dopo fallback LLM con stato
valido e che i cache hit non generino nuove chiamate agente. I riepiloghi includono
cache hit rate, conteggi dei diversi fallback, dimensione finale della cache,
confidenza/distanza media e tempi totali di surrogate, fallback e decisione.

Per riprendere una campagna LLM interrotta, rilancia lo stesso comando aggiungendo
`--resume`. Per controllare solo configurazioni e percorsi, aggiungi `--dry-run`.

## Dry run

Controlla configurazioni e percorsi senza avviare Docker:

```bash
cd ~/TESI/ap4fed-surrogate
python3 Docker/experiment_pipeline.py EXP003_MIXED_V6 \
  --results-repo ~/TESI/thesis-experiments \
  --dry-run
```

## Eseguire una campagna completa

`--runs` indica quante run indipendenti fare per ogni modalita.

```bash
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token>"
python3 Docker/experiment_pipeline.py EXP003_MIXED_V6 \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5
```
Con `--runs 5` vengono eseguite 10 run totali: 5 `testo` e 5 `immagine`.
Con il default `--runs 10` vengono eseguite 20 run totali.

Per eseguire una sola modalita:

```bash
python3 Docker/experiment_pipeline.py EXP003_TEXT_ONLY \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --modalities testo
```

Per saltare il build, solo se le immagini Docker corrette esistono gia:

```bash
python3 Docker/experiment_pipeline.py EXP003_MIXED_V6 \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --skip-build
```

## Usare screen

Consigliato su VM, per non perdere l'esperimento quando chiudi SSH:

```bash
screen -S exp003-mixed-v6
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token>"
python3 Docker/experiment_pipeline.py EXP003_MIXED_V6 \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5
```

Staccarsi dalla sessione:

```text
Ctrl-a d
```

Rientrare:

```bash
screen -r exp003-mixed-v6
```

Vedere le sessioni:

```bash
screen -ls
```

Chiudere una sessione:

```bash
screen -S exp003-mixed-v6 -X quit
```

## Riprendere un esperimento interrotto

Usa `--resume` solo se vuoi continuare lo stesso `EXPERIMENT_ID`:

```bash
python3 Docker/experiment_pipeline.py EXP003_MIXED_V6 \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5 \
  --resume
```

La pipeline conserva le run complete, rifiuta directory parziali e non
sovrascrive output esistenti.

## Output

La pipeline scrive qui:

```text
~/TESI/thesis-experiments/experiments/EXP003_MIXED_V6/
├── manifest.json
├── testo/
│   ├── run_01/
│   │   ├── config.json
│   │   ├── execution.log
│   │   ├── FLwithAP_performance_metrics.csv
│   │   ├── FLwithAP_agent_metrics.csv
│   │   └── FLwithAP_caching_decisions.csv  # solo policy caching
│   └── average/summary.json
└── immagine/
    ├── run_01/
    └── average/summary.json
```

`manifest.json` contiene ID, timestamp, commit, stato, modello LLM e numero di
run. `average/summary.json` contiene medie, deviazioni standard, costi stimati,
tentativi agentici falliti, troncamenti e metriche finali FL.

## Controlli finali

```bash
cd ~/TESI/thesis-experiments
jq . experiments/EXP003_MIXED_V6/manifest.json
jq . experiments/EXP003_MIXED_V6/testo/average/summary.json
jq . experiments/EXP003_MIXED_V6/immagine/average/summary.json
find experiments/EXP003_MIXED_V6 -type f -name 'FLwithAP_agent_metrics.csv' | wc -l
find experiments/EXP003_MIXED_V6 -type f -name 'FLwithAP_performance_metrics_round10.csv' | wc -l
```

Controlla che:

- `manifest.json` abbia `status: "success"`
- ci siano 5 run per `testo` e 5 run per `immagine`, oppure il numero scelto con `--runs`
- ogni run abbia `config.json`, `execution.log`, metriche FL e metriche agente
- i CSV FL arrivino al round 10
- i CSV riportino eventuali chiamate agente fallite come telemetria; la run resta
  valida se AP4Fed completa i 10 round
- non siano stati committati token o credenziali

## Commit risultati

Nel repository risultati:

```bash
cd ~/TESI/thesis-experiments
git status
git add experiments/EXP003_MIXED_V6 README.md
git commit -m "EXP003_MIXED_V6: add text and image results"
git push
```

Nel repository codice:

```bash
cd ~/TESI/ap4fed-surrogate
git status
git add README.md Docker/experiment_configs Docker/configuration/config.json
git commit -m "Document experiment workflow"
git push
```

## Run manuale con Docker Compose

La run manuale non crea una campagna completa e non archivia automaticamente in
`thesis-experiments`. Usala solo per debug.

```bash
cd ~/TESI/ap4fed-surrogate/Docker
export HF_TOKEN="<token>"
export NUM_ROUNDS=10
export AP4FED_EXPERIMENT_ID=manual_test
export AP4FED_RUN_ID=run_01
export AP4FED_GLOBAL_SEED=1
export AP4FED_MAX_OUTPUT_TOKENS=4096
docker compose -f docker-compose.dynamic.voting-based.yml up --build
docker compose -f docker-compose.dynamic.voting-based.yml down
```

Per role/debate cambia Compose:

```bash
docker compose -f docker-compose.dynamic.role-based.yml up --build
docker compose -f docker-compose.dynamic.debate-based.yml up --build
```

## Test

```bash
cd ~/TESI/ap4fed-surrogate
python3 -m pytest Docker/tests
python3 Docker/experiment_pipeline.py CHECK \
  --results-repo ~/TESI/thesis-experiments \
  --dry-run
```

## Problemi comuni

- `HF_TOKEN is required`: esporta il token nella stessa shell.
- `permission denied` su Docker: l'utente non ha accesso al daemon.
- `Refusing to overwrite existing experiment`: usa un nuovo ID o `--resume`.
- `Agent response was truncated`: il modello ha finito i token di output.
- `Agent response does not contain a valid decision JSON`: il modello ha risposto
  senza JSON decisionale valido; con `max_retries: 0` la policy AP4Fed gestisce il
  caso tramite fallback/default.
- spazio esaurito: controlla `df -h` e `docker system df`.

## Differenze da AP4Fed upstream

Vedi `CHANGELOG.md` per le modifiche rispetto al progetto originale.
