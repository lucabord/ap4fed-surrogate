# AP4Fed Surrogate

Fork sperimentale di [AP4Fed](https://github.com/IvanComp/AP4Fed) per la tesi
magistrale sulla riduzione dell'overhead degli agenti LLM nel Federated
Learning. Il confronto con l'upstream è riferito al commit
`c79dda30595490adc120b9aed4ffa1cd802224d3`.

## Scopo

AP4Fed usa agenti LLM alla fine dei round FL per decidere quali architectural
pattern attivare nel round successivo. La tesi valuta se un meccanismo più
leggero riesce a produrre decisioni uguali o quasi uguali in meno tempo.

Le famiglie di surrogate previste sono:

- caching within-run, senza riuso di run precedenti;
- modelli white-box interpretabili;
- distillation online;
- configurazioni ibride con fallback all'LLM quando la confidenza è bassa.

La configurazione corrente è l'infrastruttura di replica della baseline
LLM/few-shot. Non contiene ancora un'implementazione C1 di caching.

## Protocollo sperimentale

Ogni esperimento ufficiale deve:

1. usare un branch dedicato creato da `final_configuration`;
2. essere eseguito su testo e immagini;
3. eseguire il numero richiesto di run indipendenti per modalità;
4. eseguire 10 round FL con 5 client in ogni run;
5. conservare configurazione, log e CSV di ogni run;
6. produrre un riepilogo delle run per modalità;
7. controllare entrambe le modalità prima dei commit;
8. committare il codice qui e i risultati in `thesis-experiments`.

Una campagna ufficiale a 10 run comprende quindi 20 run:

- `testo`: AG News, modello MLP;
- `immagine`: FashionMNIST, modello CNN 16k.

I run non devono condividere decisioni, cache o dati appresi da run precedenti.
Il seed cambia da 1 al valore passato con `--runs` ed è propagato a server e
client; testo e immagini con lo stesso numero di run usano lo stesso seed.

## Repository e file principali

La struttura locale prevista è:

```text
TESI/
├── ap4fed-surrogate/     # codice e branch degli esperimenti
├── thesis-experiments/   # risultati e documentazione
└── AP4Fed/AP4Fed/        # clone upstream di riferimento, non modificato
```

In questo repository:

```text
Docker/
├── configuration/config.json
├── experiment_configs/
│   ├── testo.json
│   └── immagine.json
├── experiment_pipeline.py
├── hf_client.py
├── docker-compose.dynamic.voting-based.yml
├── docker-compose.dynamic.role-based.yml
├── docker-compose.dynamic.debate-based.yml
└── tests/test_agent_metrics.py
CHANGELOG.md
README.md
```

- `configuration/config.json` è la configurazione consumata dalla run corrente.
- `experiment_configs/*.json` sono i due template della campagna.
- `experiment_pipeline.py` valida, esegue, archivia e riassume le run.
- `hf_client.py` sostituisce l'inferenza Ollama con il router Hugging Face.
- `CHANGELOG.md` descrive le differenze rispetto ad AP4Fed upstream.

La pipeline sostituisce temporaneamente `configuration/config.json` e lo
ripristina anche se l'esecuzione fallisce.

## Prerequisiti

- Linux o macOS;
- Git e Python 3.10 o successivo;
- Docker Engine/Desktop con `docker compose`;
- accesso in lettura/scrittura al daemon Docker;
- accesso Internet per immagini Docker, dataset e router Hugging Face;
- token Hugging Face valido esportato come `HF_TOKEN`.

L'inferenza LLM è remota e il training è forzato su CPU: non serve una GPU. La
configurazione avvia cinque client con limite massimo di 2 GB ciascuno, oltre al
server; una VM con soli 4 GB non è adatta. Per la campagna completa sono
consigliati almeno 8 vCPU, 16 GB RAM e 25 GB liberi.

Verifica iniziale:

```bash
python3 --version
docker info
docker compose version
git --version
```

La chiave non deve essere salvata nei file versionati:

```bash
export HF_TOKEN="<token-hugging-face>"
```

## Esecuzione sulla VM

Le istruzioni seguenti partono da una shell già aperta sulla VM. Hostname,
utente e modalità di accesso vengono forniti dall'amministratore della VM.

### 1. Preparare la VM

Se Docker non è presente o l'utente non può accedere al daemon, chiedere
all'amministratore di installare Docker e abilitare l'utente. Il controllo deve
terminare senza `permission denied`:

```bash
docker info
docker compose version
```

### 2. Clonare i repository

```bash
mkdir -p ~/TESI
cd ~/TESI
git clone https://github.com/lucabord/ap4fed-surrogate.git
git clone https://github.com/lucabord/thesis-experiments.git
```

Non serve clonare AP4Fed upstream per eseguire la pipeline; quel clone serve
solo al confronto del codice.

### 3. Creare il branch dell'esperimento

```bash
cd ~/TESI/ap4fed-surrogate
git switch final_configuration
git pull --ff-only origin final_configuration
git switch -c experiment/EXP002_C1_CACHE
```

Convenzione: `experiment/<experiment_id>`. L'ID deve essere stabile e non deve
essere riutilizzato per una campagna diversa.

Prima delle run, salvare sul branch il codice e le configurazioni specifiche:

```bash
git add Docker/experiment_configs Docker/<file-modificati>
git commit -m "EXP002_C1_CACHE: configure experiment"
```

### 4. Validare senza consumare risorse

Il dry run non avvia container e non richiede `HF_TOKEN`:

```bash
python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/TESI/thesis-experiments \
  --dry-run
```

Controlla 10 round, 5 client, modalità/dataset e presenza del Compose della
strategia. I valori `adaptation` supportati sono `voting`, `role` e `debate`.

### 5. Eseguire testo e immagini

Per mantenere il processo attivo dopo la disconnessione SSH è consigliato usare
`tmux` o il sistema di job della VM. Esempio con `tmux`:

```bash
tmux new -s exp002
cd ~/TESI/ap4fed-surrogate
export HF_TOKEN="<token-hugging-face>"
python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/TESI/thesis-experiments \
  --runs 5
```

Per staccarsi: `Ctrl-b`, poi `d`. Per rientrare: `tmux attach -t exp002`.

La prima run di ciascuna modalità esegue il build; le successive riusano le
immagini. `--runs` controlla quante ripetizioni indipendenti eseguire per
modalità. `--skip-build` va usato solo se le immagini corrette sono già presenti.

Per una campagna interrotta:

```bash
python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/TESI/thesis-experiments \
  --resume
```

`--resume` conserva una `run_XX` valida, rifiuta directory parziali e non
sovrascrive output esistenti.

## Output

```text
thesis-experiments/experiments/EXP002_C1_CACHE/
├── manifest.json
├── testo/
│   ├── run_01/
│   │   ├── config.json
│   │   ├── execution.log
│   │   ├── FLwithAP_performance_metrics.csv
│   │   ├── FLwithAP_agent_metrics.csv
│   │   └── altri output AP4Fed
│   ├── ...
│   ├── run_10/
│   └── average/summary.json
└── immagine/
    ├── run_01/ ... run_10/
    └── average/summary.json
```

`manifest.json` registra ID, modalità, numero di run, timestamp e stato della
pipeline. `summary.json` contiene oggi le medie della telemetria agente e il
dettaglio per run. Non contiene ancora l'aggregazione completa delle metriche
FL; questa limitazione deve essere risolta prima della campagna comparativa.

## Telemetria LLM

`FLwithAP_agent_metrics.csv` contiene una riga per tentativo API. Il limite di
output e configurabile per esperimento ed e impostato a 2048 token nei template.
Le tariffe input/output salvate in `llm_settings` producono un costo stimato e
devono essere aggiornate prima di avviare una nuova campagna.

| Campo | Significato |
|---|---|
| `Experiment ID`, `Run ID`, `FL Round` | provenienza della chiamata |
| `Call ID`, `Attempt ID` | decisione logica e singolo tentativo API |
| `Timestamp Start`, `Timestamp End` | intervallo UTC ISO 8601 |
| `Prompt Tokens` | token di input |
| `Completion Tokens` | token di output |
| `Total Tokens` | totale del provider |
| `Agent Latency (ms)` | latenza della chiamata registrata |
| `Agent Model` | modello HF |
| `Agent Success` | esito |
| `Agent Retry Count` | retry prima dell'esito finale |
| `Agent Role`, `Agent ID`, `Policy` | identità e strategia |
| `Rationale Length` | lunghezza della risposta |
| `Max Output Tokens`, `Finish Reason` | limite richiesto e motivo di terminazione |
| `Provider`, `Request ID` | backend e identificativo della richiesta |
| `Error Type`, `Error Message` | dettaglio di un tentativo fallito |

I tentativi falliti restano nel CSV. Un retry riuscito e accettato, ma una
decisione logica senza alcun tentativo riuscito invalida la run e impedisce al
manifest di assumere `status: "success"`.

## Controlli finali

```bash
cd ~/TESI/thesis-experiments
jq . experiments/EXP002_C1_CACHE/manifest.json
jq . experiments/EXP002_C1_CACHE/testo/average/summary.json
jq . experiments/EXP002_C1_CACHE/immagine/average/summary.json
find experiments/EXP002_C1_CACHE -maxdepth 2 -type d | sort
```

Verificare almeno:

- `manifest.json` ha `status: "success"`;
- esistono `run_01` ... `run_10` in entrambe le modalità;
- ogni run contiene configurazione, log, metriche FL e metriche agente;
- ogni CSV FL contiene i round 1 ... 10;
- timestamp e identità corrispondono alla run;
- `Prompt Tokens + Completion Tokens = Total Tokens` per ogni chiamata valida;
- ogni decisione logica ha almeno un tentativo riuscito;
- non sono presenti token, credenziali o output parziali.

Il `status: success` richiede anche 10 round FL completi, metriche finali valide
e nessuna decisione logica fallita dopo i retry.

## Commit dei risultati

Prima del commit controllare che `thesis-experiments` non contenga modifiche
non correlate:

```bash
cd ~/TESI/thesis-experiments
git status
git add experiments/EXP002_C1_CACHE docs/EXP002_C1_CACHE.md README.md
git commit -m "EXP002_C1_CACHE: add text and image results"
```

La pipeline supporta anche `--commit-results`, ma non crea branch, non esegue
push e non verifica che il repository dei risultati sia pulito. Il commit
manuale è quindi preferibile finché queste garanzie non vengono automatizzate.

## Esecuzione di una sola modalità

Utile per diagnosi, non sufficiente per completare un esperimento ufficiale:

```bash
python3 Docker/experiment_pipeline.py EXP002_TEXT_DIAGNOSTIC \
  --results-repo ~/TESI/thesis-experiments \
  --modalities testo
```

Usa `--runs N` anche per campagne diagnostiche più corte, ad esempio
`--runs 5`. Il vincolo dei 10 round FL resta nella configurazione della run.

## Esecuzione manuale con Compose

Esegue una sola configurazione e non archivia 10 run:

```bash
cd ~/TESI/ap4fed-surrogate/Docker
export HF_TOKEN="<token-hugging-face>"
export NUM_ROUNDS=10
export AP4FED_EXPERIMENT_ID=manual_test
export AP4FED_RUN_ID=run_01
export AP4FED_GLOBAL_SEED=1
docker compose -f docker-compose.dynamic.voting-based.yml up --build
docker compose -f docker-compose.dynamic.voting-based.yml down
```

Per la campagna ufficiale usare `experiment_pipeline.py`.

## Test

```bash
python3 -m pytest Docker/tests/test_agent_metrics.py
python3 Docker/experiment_pipeline.py CHECK \
  --results-repo ../thesis-experiments \
  --dry-run
```

## Problemi comuni

- `HF_TOKEN is required`: esportare il token nella stessa shell della pipeline.
- `permission denied` su Docker: far abilitare l'utente al daemon.
- `Refusing to overwrite existing experiment`: usare `--resume` solo se le run
  presenti sono complete, altrimenti conservare la directory e usare un nuovo ID.
- `HF API response missing content`: il provider ha restituito reasoning senza
  contenuto finale; la policy applica un fallback, ma la run va segnalata e
  valutata prima di essere usata nei confronti.
- spazio esaurito: controllare `df -h` e `docker system df`; non cancellare dati
  o immagini condivise senza avere verificato cosa è recuperabile.

## Differenze rispetto all'upstream

Consultare [CHANGELOG.md](CHANGELOG.md) per l'elenco completo e motivato delle
modifiche rispetto ad AP4Fed.
