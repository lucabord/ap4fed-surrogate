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
- agenti LLM remoti tramite Hugging Face router / DeepInfra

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
├── experiment_configs/distillation/   # template D1 testo e immagine
├── experiment_pipeline.py             # esegue, valida e archivia le campagne
├── surrogate_distillation.py           # regressioni logistiche run-local
├── agent_policy_distillation.py        # teacher phase e handoff D1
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

## D1: progressive distillation

Per abilitare D1 usa `adaptation: distillation`. Nei round `1..K` la strategia
LLM configurata e sempre il teacher; dal round `K+1` i pattern che hanno
osservato sia ON sia OFF usano regressioni logistiche indipendenti. Se un
pattern non ha ancora una decisione operativa, una probabilita appresa cade
nell'intervallo di incertezza, oppure manca una feature di stato, l'intera
decisione torna all'LLM.

```json
{
  "adaptation": "distillation",
  "distillation_fallback": "debate",
  "distillation_teacher_rounds": 3,
  "distillation_uncertainty_low": 0.4,
  "distillation_uncertainty_high": 0.6,
  "distillation_regularization_c": 0.1,
  "distillation_min_votes_per_class": 2,
  "distillation_retrain_policy": "every_llm_label",
  "distillation_feature_mode": "paper_3"
}
```

`distillation_fallback` accetta `voting`, `role` o `debate`.

D e D+I apprendono sempre la decisione finale applicata come etichetta hard
per ciascun pattern. D usa peso unitario con `voting` e `role`; D+I usa invece
la quota di voti a favore della decisione vincente con `voting` e la confidenza
dichiarata dallo specialista con `role`.

Con fallback `debate`, **sia D sia D+I** pesano ogni esempio in base al turno
del consenso unanime: `peso = (T - t + 1) / T`, dove `T` e il massimo numero
di turni (`DEBATE_TURNS`, default 5) e `t` il turno del consenso. Con 5 turni,
i pesi sono rispettivamente `1.0`, `0.8`, `0.6`, `0.4`, `0.2`. Il peso vale
per tutti e tre i pattern. I round senza consenso unanime non aggiungono esempi
al training in nessuna delle due varianti. Un guardrail puo modificare la
decisione applicata, che resta il target autorevole.

D e D+I usano quindi la stessa regola di training con `debate`; il confronto
tra le due varianti isola la pesatura per confidenza solo con `voting` e `role`.
Questa regola si applica alle nuove esecuzioni; i CSV delle run gia concluse
conservano i pesi effettivamente usati e non vengono modificati.

La readiness D1 è per-pattern: dopo almeno `K` esempi, un pattern resta una
decisione fissa conservativa finché non sono disponibili almeno
`distillation_min_votes_per_class` voti per entrambe le classi. A quel punto usa
la Logistic Regression ed è registrato in `learned_patterns`. Il surrogate
viene attivato solo quando tutti i pattern hanno una decisione operativa e
almeno un pattern è realmente appreso dal modello logistico. Probabilita e
confidence restano vuote per i pattern fissi, poiche non sono output di un
classificatore.

Il fallback D1 può essere scelto anche da riga di comando, senza modificare i
JSON. L'opzione vale per entrambe le modalità richieste e seleziona il Compose
corrispondente:

```bash
python3 Docker/experiment_pipeline.py EXP_D1_DISTILLATION_DEBATE \
  --results-repo /path/to/ap4fed-results \
  --config-dir Docker/experiment_configs/distillation \
  --runs 10 \
  --modalities testo immagine \
  --distillation-fallback debate
```

Sono disponibili `voting`, `role` e `debate`. Se l'opzione è omessa, viene
usato il valore presente nei JSON, attualmente `debate` per mantenere lo stesso
teacher delle campagne cache C1.
`distillation_retrain_policy` accetta `every_llm_label` o `fallback_only`.
`distillation_feature_mode` usa di default le tre feature per pattern
`paper_3`; `interaction_6` aggiunge lo stato corrente dei tre pattern ed e
previsto come ablation. Il valore predefinito di `K` e 3; la campagna puo essere
ripetuta con `K=2` e `K=4` come sweep separato.

C1 caching riusa la decisione LLM del vicino di stato piu simile. D1 apprende
invece, durante la singola run, tre boundary ON/OFF regolarizzate. D1 non legge
label da run precedenti e aggiunge al training set solo target prodotti da un
fallback LLM con stato valido; una predizione surrogate non viene mai usata
come label.

Dry run D1:

```bash
export HF_TOKEN="<token-hugging-face>"
sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_D1_DISTILLATION_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --config-dir Docker/experiment_configs/distillation \
  --runs 10 \
  --modalities testo immagine \
  --dry-run
```

Campagna completa:

```bash
sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_D1_DISTILLATION_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --config-dir Docker/experiment_configs/distillation \
  --runs 10 \
  --modalities testo immagine
```

Ripresa della stessa campagna:

```bash
sudo env HF_TOKEN="$HF_TOKEN" \
  python3 Docker/experiment_pipeline.py EXP_D1_DISTILLATION_VOTING \
  --results-repo ~/TESI/thesis-experiments \
  --config-dir Docker/experiment_configs/distillation \
  --runs 10 \
  --modalities testo immagine \
  --resume
```

Ogni run D1 produce anche `FLwithAP_distillation_decisions.csv`, con sorgente
della decisione, motivazione del fallback, stato dei modelli, probabilita,
confidenze, feature selezionate, dimensione del training set e tempi separati.

### Sensitivity dell'intervallo di incertezza

La prima fase della sensitivity mantiene `teacher_rounds=3`, `C=0.1` e
`min_votes_per_class=2`. Il runner dedicato esegue in sequenza i tre
intervalli per ciascun fallback selezionato (`voting`, `debate`, `role` di
default):

- `EXP_D1_SENS_U10_K3`: `[0.45, 0.55]`;
- `EXP_D1_SENS_U20_K3`: `[0.40, 0.60]`;
- `EXP_D1_SENS_U30_K3`: `[0.35, 0.65]`.

Prima valida entrambe le configurazioni senza avviare Docker:

```bash
python3 Docker/run_distillation_interval_sensitivity.py --dry-run
```

Poi esegue le campagne complete, 10 run per testo e 10 per immagine per
ciascuna coppia intervallo/fallback. Con i default sono 9 campagne:

```bash
export HF_TOKEN="<token-hugging-face>"
python3 Docker/run_distillation_interval_sensitivity.py
```

I risultati vengono archiviati sotto
`thesis-experiments/experiments/EXP_DISTILLATION/<fallback>/`, ad esempio
`thesis-experiments/experiments/EXP_DISTILLATION/debate/EXP_D1_SENS_U20_K3_DEBATE`.

Per lanciare un solo fallback:

```bash
python3 Docker/run_distillation_interval_sensitivity.py --fallbacks role
```

Il repository dei risultati predefinito e il sibling `thesis-experiments`; si
puo cambiare con `--results-repo`. Se l'esecuzione si interrompe, lo stesso
comando con `--resume` conserva le run valide e continua da quelle mancanti:

```bash
python3 Docker/run_distillation_interval_sensitivity.py --resume
```

Il piano versionato e in
`Docker/experiment_configs/distillation_sensitivity/intervals.json`. Le config
complete vengono generate dai template D1 in una directory temporanea e ogni
run archivia comunque il proprio `config.json` effettivo.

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
│   │   └── FLwithAP_agent_metrics.csv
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
