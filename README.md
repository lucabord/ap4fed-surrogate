# AP4Fed Surrogate

Fork di [AP4Fed](https://github.com/IvanComp/AP4Fed) usato per la tesi magistrale sui modelli surrogati per agenti LLM in Federated Learning.

L'obiettivo è confrontare gli agenti LLM completi con meccanismi più leggeri
(distillation, modelli white-box e caching) verificando decision agreement,
qualità del modello e riduzione dell'overhead dell'agente.

## Protocollo sperimentale

Ogni esperimento deve rispettare queste regole:

1. parte da un branch Git dedicato creato da `final_configuration`;
2. viene eseguito sia su testo sia su immagini;
3. comprende 10 run indipendenti per modalità;
4. ogni run comprende 10 round FL con 5 client;
5. gli output di ogni run vengono conservati separatamente;
6. al termine viene prodotto un riepilogo medio delle 10 run;
7. codice e risultati vengono committati nei rispettivi repository;
8. il push non è automatico.

Una campagna completa esegue quindi **20 run totali**, in sequenza:

- 10 run `testo` con AG News e MLP;
- 10 run `immagine` con FashionMNIST e CNN 16k.

## Repository coinvolti

La struttura locale prevista è:

```text
TESI/
├── ap4fed-surrogate/     # codice e branch degli esperimenti
├── thesis-experiments/   # output e documentazione dei risultati
└── AP4Fed/               # repository ufficiale di riferimento
```

`AP4Fed` non viene modificato dalla pipeline.

## Struttura di questo repository

```text
Docker/
├── configuration/config.json       # configurazione usata dalla singola esecuzione
├── experiment_configs/
│   ├── testo.json                   # configurazione della modalità testo
│   └── immagine.json                # configurazione della modalità immagini
├── experiment_pipeline.py           # orchestrazione delle 20 run
├── performance/                     # output temporanei della run corrente
├── docker-compose.dynamic.voting-based.yml
├── docker-compose.dynamic.role-based.yml
└── docker-compose.dynamic.debate-based.yml
```

La pipeline sostituisce temporaneamente `Docker/configuration/config.json` con la
configurazione della modalità corrente e ripristina sempre il file originale al
termine, anche in caso di errore.

## Prerequisiti

- macOS o Linux;
- Git;
- Python 3;
- Docker Desktop o Docker Engine con il comando `docker compose`;
- una chiave Hugging Face esportata come `HF_TOKEN`;
- i repository `ap4fed-surrogate` e `thesis-experiments` clonati localmente.

Verificare Docker:

```bash
docker info
docker compose version
```

Esportare la chiave HF nella shell corrente senza inserirla nei file Git:

```bash
export HF_TOKEN="la-tua-chiave"
```

Il file `.env` è ignorato da Git, ma la pipeline legge `HF_TOKEN` dall'ambiente
del processo che la avvia.

## 1. Creare il branch dell'esperimento

Ogni esperimento deve avere un branch dedicato in `ap4fed-surrogate`.

```bash
cd ~/Desktop/TESI/ap4fed-surrogate
git switch final_configuration
git switch -c experiment/EXP002_C1_CACHE
```

Convenzione consigliata:

```text
experiment/<experiment_id>
```

L'`experiment_id` deve essere stabile, descrittivo e non deve essere riutilizzato
per campagne differenti. Esempi:

```text
EXP002_C1_CACHE
EXP003_W1_DECISION_TREE
EXP004_DISTILLATION_MLP
```

La creazione del branch è intenzionalmente manuale: la pipeline non crea branch
e non esegue push.

## 2. Configurare testo e immagini

Le configurazioni predefinite si trovano in:

```text
Docker/experiment_configs/testo.json
Docker/experiment_configs/immagine.json
```

Prima di ogni esperimento copiarle o modificarle sul branch dedicato, mantenendo:

```json
{
  "rounds": 10,
  "clients": 5,
  "clients_per_round": 5
}
```

Vincoli applicati dalla pipeline:

- `rounds` deve essere `10`;
- `clients` e `clients_per_round` devono essere `5`;
- per `testo` tutti i client devono usare il dataset `AGNEWS`;
- per `immagine` il dataset non deve essere `AGNEWS`;
- `adaptation` deve avere un file Compose corrispondente.

Valori supportati per `adaptation`:

| Valore | File Compose |
|---|---|
| `voting` | `docker-compose.dynamic.voting-based.yml` |
| `role` | `docker-compose.dynamic.role-based.yml` |
| `debate` | `docker-compose.dynamic.debate-based.yml` |

Per usare configurazioni conservate altrove, creare una directory contenente
esattamente `testo.json` e `immagine.json`, quindi passarla con `--config-dir`.

## 3. Validare senza eseguire le run

Il dry run controlla configurazioni, numero di round/client, modalità e file
Compose senza avviare container e senza richiedere `HF_TOKEN`:

```bash
cd ~/Desktop/TESI/ap4fed-surrogate

python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/Desktop/TESI/thesis-experiments \
  --dry-run
```

Output atteso:

```text
validated testo: .../Docker/experiment_configs/testo.json
validated immagine: .../Docker/experiment_configs/immagine.json
```

## 4. Committare il codice dell'esperimento

Prima di consumare risorse, salvare sul branch dedicato configurazione e codice:

```bash
git status
git add Docker/experiment_configs Docker/<file-modificati>
git commit -m "EXP002_C1_CACHE: configure experiment"
```

Il commit rende replicabile l'esperimento e separa il codice dai risultati. Il
push resta una scelta manuale.

## 5. Avviare la campagna completa

Da `ap4fed-surrogate`:

```bash
export HF_TOKEN="la-tua-chiave"

python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/Desktop/TESI/thesis-experiments
```

Senza `--modalities`, l'ordine è:

1. `testo/run_01` ... `testo/run_10`;
2. `immagine/run_01` ... `immagine/run_10`.

Le modalità non vengono eseguite in parallelo.

La prima run di ogni modalità usa `docker compose up --build`; le successive
riutilizzano le immagini Docker. Per evitare la build iniziale:

```bash
python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/Desktop/TESI/thesis-experiments \
  --skip-build
```

`--skip-build` va usato solamente se le immagini Docker corrette esistono già.

## Eseguire una sola modalità

Solo testo, sempre con 10 run:

```bash
python3 Docker/experiment_pipeline.py EXP002_C1_CACHE_TEXT_ONLY \
  --results-repo ~/Desktop/TESI/thesis-experiments \
  --modalities testo
```

Solo immagini, sempre con 10 run:

```bash
python3 Docker/experiment_pipeline.py EXP002_C1_CACHE_IMAGE_ONLY \
  --results-repo ~/Desktop/TESI/thesis-experiments \
  --modalities immagine
```

L'opzione `--runs` è presente nella CLI, ma il protocollo rifiuta valori diversi
da `10`.

## Dove vengono salvati i risultati

Durante una run, AP4Fed scrive in:

```text
ap4fed-surrogate/Docker/performance/
```

Prima della run successiva questa directory temporanea viene pulita, ma gli
output validi vengono prima copiati in `thesis-experiments`:

```text
thesis-experiments/
└── experiments/
    └── EXP002_C1_CACHE/
        ├── manifest.json
        ├── testo/
        │   ├── run_01/
        │   │   ├── config.json
        │   │   ├── execution.log
        │   │   ├── FLwithAP_performance_metrics.csv
        │   │   ├── FLwithAP_agent_metrics.csv
        │   │   └── altri output della run
        │   ├── run_02/
        │   ├── ...
        │   ├── run_10/
        │   └── average/
        │       └── summary.json
        └── immagine/
            ├── run_01/
            ├── ...
            ├── run_10/
            └── average/
                └── summary.json
```

`manifest.json` contiene:

- identificativo dell'esperimento;
- modalità richieste;
- numero di run;
- timestamp di inizio e fine;
- stato finale `success` o `failed`.

La pipeline non sovrascrive una directory `experiments/<experiment_id>` già
esistente. Questo protegge i risultati, ma significa che una campagna interrotta
può essere ripresa con `--resume`. La pipeline valida ogni `run_XX` già
presente, conserva le run complete e avvia quelle mancanti. Se una cartella di
run esiste ma è incompleta o corrotta, la ripresa si interrompe e indica la
cartella che l'utente deve ispezionare ed eliminare prima di riprovare.

Esempio:

```bash
python3 Docker/experiment_pipeline.py EXP001_C1_REPLICATE_SETUP_V3 \
  --results-repo ../thesis-experiments \
  --resume
```

`--resume` non sovrascrive mai una run esistente: la salta se è valida e si
ferma se è corrotta. Sono considerate complete solo le run che superano gli
stessi controlli strutturali usati al termine di una normale esecuzione.

## Metriche dell'agente

Ogni chiamata all'agente produce una riga in
`FLwithAP_agent_metrics.csv` con almeno questi campi:

| Campo CSV | Significato |
|---|---|
| `Experiment ID` | distingue campagne sperimentali differenti |
| `Run ID` | identifica `run_01` ... `run_10` |
| `FL Round` | round FL associato alla chiamata |
| `Timestamp Start` | inizio della chiamata in UTC ISO 8601 |
| `Timestamp End` | fine della chiamata in UTC ISO 8601 |
| `Prompt Tokens` | token inviati al modello |
| `Completion Tokens` | token generati dal modello |
| `Total Tokens` | totale dichiarato dal provider |
| `Agent Latency (ms)` | durata della chiamata in millisecondi |
| `Agent Model` | modello utilizzato |
| `Agent Success` | esito della chiamata |
| `Agent Retry Count` | numero di tentativi successivi al primo |
| `Agent Role` | ruolo dell'agente o coordinator |
| `Agent ID` | agente specifico, quando disponibile |
| `Policy` | strategia utilizzata |
| `Rationale Length` | lunghezza della risposta/rationale |

`experiment_id`, `run_id` e seed vengono propagati al container server tramite:

```text
AP4FED_EXPERIMENT_ID
AP4FED_RUN_ID
AP4FED_GLOBAL_SEED
```

## Validazione automatica

Una run viene considerata strutturalmente valida solamente se:

- esiste `FLwithAP_performance_metrics.csv`;
- esiste `FLwithAP_agent_metrics.csv`;
- il CSV dell'agente contiene tutti i campi obbligatori;
- il CSV contiene almeno una chiamata;
- `Experiment ID` e `Run ID` coincidono con la run corrente;

Se uno di questi controlli strutturali fallisce, la pipeline termina, scrive
`status: failed` nel manifest e non genera il commit automatico dei risultati.

Una chiamata con `Agent Success=false`, invece, non interrompe la campagna. Il
comportamento resta coerente con AP4Fed originale: la policy applica il proprio
fallback (per esempio `Majority kept` nella voting-based), la chiamata fallita
rimane visibile nel CSV e la pipeline procede con i round e le run successive.
Il riepilogo indica esplicitamente il numero di chiamate fallite e quante run
hanno avuto almeno un errore agente.

## Riepilogo medio

Al termine delle 10 run di ciascuna modalità viene creato:

```text
<modalità>/average/summary.json
```

Il riepilogo attuale contiene, per ogni run completata e come media sulle run:

- numero di chiamate agli agenti;
- numero di chiamate riuscite e fallite;
- indicazione se tutte le chiamate della run sono riuscite;
- prompt token;
- completion token;
- token totali;
- latenza agente totale per run;
- numero totale di retry per run.

Importante: `summary.json` riassume attualmente la **telemetria dell'agente**.
Non calcola ancora l'average completo di tutte le colonne delle metriche FL.

## Committare automaticamente i risultati

Prima di usare questa opzione, verificare che `thesis-experiments` non contenga
modifiche o file già staged non correlati:

```bash
cd ~/Desktop/TESI/thesis-experiments
git status
```

Avviare poi la campagna con:

```bash
cd ~/Desktop/TESI/ap4fed-surrogate

python3 Docker/experiment_pipeline.py EXP002_C1_CACHE \
  --results-repo ~/Desktop/TESI/thesis-experiments \
  --commit-results
```

Il commit viene creato soltanto dopo che tutte le modalità richieste e tutte le
relative run hanno superato la validazione. Messaggio generato:

```text
EXP002_C1_CACHE: add text and image results
```

La pipeline esegue `git add` solamente sulla cartella dell'esperimento, non
esegue `git push` e non modifica il repository AP4Fed ufficiale.

Se si usa `--modalities testo` o `--modalities immagine`, il commit riguarda
soltanto la modalità richiesta.

## Commit manuale dei risultati

Senza `--commit-results`, controllare e committare manualmente:

```bash
cd ~/Desktop/TESI/thesis-experiments
git status
git add experiments/EXP002_C1_CACHE
git commit -m "EXP002_C1_CACHE: add text and image results"
```

## Controlli finali consigliati

Codice dell'esperimento:

```bash
cd ~/Desktop/TESI/ap4fed-surrogate
git status
git log -1 --oneline
```

Risultati:

```bash
cd ~/Desktop/TESI/thesis-experiments
find experiments/EXP002_C1_CACHE -maxdepth 2 -type d | sort
git status
```

Controllare inoltre che:

- siano presenti 10 directory `run_*` sotto `testo`;
- siano presenti 10 directory `run_*` sotto `immagine`;
- entrambi i file `average/summary.json` dichiarino `successful_runs: 10`;
- `manifest.json` dichiari `status: success`;
- nessuna chiave o token sia stato incluso nei commit.

## Esecuzione diretta con Docker Compose

È possibile avviare manualmente una singola configurazione:

```bash
cd ~/Desktop/TESI/ap4fed-surrogate/Docker
export NUM_ROUNDS=10
export AP4FED_EXPERIMENT_ID=manual_test
export AP4FED_RUN_ID=run_01
export AP4FED_GLOBAL_SEED=1

docker compose -f docker-compose.dynamic.voting-based.yml up --build
docker compose -f docker-compose.dynamic.voting-based.yml down
```

Questa modalità esegue solamente `Docker/configuration/config.json`: non alterna
automaticamente testo e immagini, non crea 10 run e non copia i risultati in
`thesis-experiments`. Per la campagna ufficiale usare `experiment_pipeline.py`.

## Problemi comuni

### `HF_TOKEN is required`

La variabile non è presente nella shell:

```bash
export HF_TOKEN="la-tua-chiave"
```

### Docker non è raggiungibile

Avviare Docker Desktop e verificare:

```bash
docker info
```

### `Refusing to overwrite existing experiment`

Esiste già `thesis-experiments/experiments/<experiment_id>`. La pipeline non la
cancella. Ispezionarla e usare un nuovo ID, oppure rinominare/conservare
manualmente la campagna parziale prima di riprovare, oppure usare `--resume`
per conservare le run complete e continuare da quelle mancanti.

### Configurazione rifiutata

Controllare `rounds=10`, `clients=5`, `clients_per_round=5`, dataset e valore di
`adaptation`. Eseguire sempre prima `--dry-run`.

### Una chiamata agente fallisce

Consultare `execution.log` nella directory della run, il manifest e i log Docker.
La campagna viene fermata per evitare di committare risultati incompleti.

## Modifiche rispetto ad AP4Fed

Consultare [CHANGELOG.md](CHANGELOG.md) per le differenze rispetto al repository
ufficiale.
