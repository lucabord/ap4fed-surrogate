# Modifiche rispetto ad AP4Fed upstream

Questo documento descrive le differenze intenzionali tra `ap4fed-surrogate` e
[IvanComp/AP4Fed](https://github.com/IvanComp/AP4Fed), commit di riferimento:

```text
c79dda30595490adc120b9aed4ffa1cd802224d3
```

Il confronto riguarda principalmente `Docker/`. I blocchi aggiunti o modificati
nel fork sono marcati nel codice con commenti `THESIS CHANGE`; i file interamente
nuovi hanno una docstring `THESIS-ONLY FILE`. JSON non ammette commenti, quindi i
nuovi file di configurazione sono descritti qui.

## Revisione del 15 novembre 2026

D usa pesi teacher unitari anche con Debate; D+I conserva il peso del
turno del consenso. Il training esclude i round senza consenso in entrambe
le varianti. I risultati D Debate unitari sono disponibili nella storia
di thesis-experiments e sostituiscono la successiva campagna pesata.

## Riepilogo

Le modifiche servono a:

- eseguire l'inferenza LLM tramite Hugging Face invece di Ollama;
- registrare token input/output, timestamp, latenza, retry opzionali ed esito;
- orchestrare 10 run testo e 10 run immagini;
- conservare output separati e un riepilogo per modalità;
- rendere ripetibili le run attraverso un seed propagato ai container;
- evitare la corruzione della cache dataset condivisa tra cinque client;
- eseguire D1 progressive handoff con regressioni logistiche run-local;
- correggere alcuni problemi di integrazione necessari per la replica.

Queste modifiche includono ora D1 distillation. C1 caching resta separato dalla
policy D1; il relativo builder a 19 feature e condiviso per rendere confrontabili
i due surrogate.

## File completamente nuovi

### `Docker/experiment_pipeline.py`

Orchestratore della campagna sperimentale. Valida i template testo/immagine,
avvia Docker Compose, separa `run_01` ... `run_10`, supporta `--resume`, crea il
manifest e produce `average/summary.json`.

Il summary aggrega telemetria LLM e metriche FL con media, deviazione standard,
mediana, minimo e massimo. La validazione richiede 10 round completi; eventuali
chiamate agentiche fallite restano telemetria e seguono il fallback delle policy
AP4Fed invece di invalidare automaticamente la run.

### `Docker/hf_client.py`

Adapter per il router Hugging Face. Legge `HF_TOKEN` dall'ambiente, usa un limite
configurabile di 2048 output token e restituisce usage, timestamp, latenza,
provider, request ID e finish reason anche per le risposte non utilizzabili.

### `Docker/surrogate_distillation.py`

Dataset run-local e tre pipeline `StandardScaler` + `LogisticRegression`,
una per pattern, addestrate sulle decisioni finali hard applicate, senza
`class_weight=balanced`. D usa peso 1 con voting, role e debate. D+I usa
la quota di maggioranza con voting, la confidenza dello specialista con role
e `(T - t + 1) / T` con debate. In entrambe le varianti i round Debate senza
consenso sono esclusi dal training e le predizioni dello student non sono
aggiunte alla memoria come etichette teacher.

### `Docker/agent_policy_distillation.py`

Implementa teacher phase, handoff progressivo, fallback LLM, guardrail per
`selection_value`, logging e `FLwithAP_distillation_decisions.csv`.

### `Docker/surrogate_caching.py`

Contiene il builder condiviso del vettore di stato C1/D1 a 19 feature e
l'implementazione run-local nearest-neighbor usata dagli esperimenti C1.

### `Docker/experiment_configs/testo.json`

Template con 10 round, 5 client, AG News mixed IID/non-IID, MLP, voting e modello
`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`.

### `Docker/experiment_configs/immagine.json`

Template equivalente per FashionMNIST mixed IID/non-IID e CNN 16k.

### `Docker/experiment_configs/distillation/testo.json` e `immagine.json`

Template D1 con fallback debate, `K=3`, intervallo di incertezza `[0.4, 0.6]`,
regolarizzazione `C=0.1`, almeno due voti per classe e feature mode `paper_3`.
La distribuzione dei client, la persistenza dei dati, i delay e i pattern
iniziali coincidono con il setup delle campagne cache C1.

Il fallback D1 può essere scelto per campagna con
`--distillation-fallback voting|role|debate`; il runner usa il relativo file
Compose e salva la configurazione effettiva dentro ogni run.

La readiness D1 è stata resa per-pattern: un pattern resta `fixed` finché non
sono presenti almeno due voti validi per entrambe le classi; in seguito viene
addestrato con Logistic Regression. La telemetria distingue `fixed_patterns`,
`learned_patterns`, array dei voti e probabilità soft del teacher.

Una decisione `fixed` richiede ora almeno `K` etichette LLM valide concordi.
Probabilita e confidence dei pattern fissi restano vuote e `models_ready`
indica che esiste almeno un modello logistico utilizzabile.

Il runner scrive ora nel file runtime la configurazione D1 effettiva, inclusi
gli override CLI come `--distillation-fallback debate`, evitando divergenze tra
manifest, Compose selezionato e fallback realmente eseguito.

### `Docker/tests/test_agent_metrics.py`

Test di regressione per metadata HF, comportamento one-shot e telemetria.

### Test D1

`Docker/tests/test_surrogate_distillation.py` e
`Docker/tests/test_agent_policy_distillation.py` verificano readiness,
incertezza, fallback, assenza di self-training, guardrail CS e schema CSV.

### `README.md` e `CHANGELOG.md`

Documentazione del protocollo, esecuzione locale/VM, output, controlli e
differenze dall'upstream.

## File modificati

### Telemetria agente

- `Docker/adaptation_settings.py`: aggiunge il percorso configurabile
  `FLwithAP_agent_metrics.csv`.
- `Docker/agent_policies.py`: aggiunge buffer, schema CSV e flush della
  telemetria.
- `Docker/adaptation.py`: esegue il flush al termine di ogni decisione adattiva.
- `Docker/agent_prompting.py`: conserva il comportamento one-shot dell'upstream
  per default e inoltra i metadata al recorder condiviso.
- `Docker/agent_policy_single.py`: collega single-agent a recorder e round.
- `Docker/agent_policy_voting.py`: registra separatamente tre voter e
  coordinator.
- `Docker/agent_policy_role.py`: registra ruolo e ID degli specialisti.
- `Docker/agent_policy_debate.py`: registra agenti e turni di debate.

I campi includono Experiment ID, Run ID, FL Round, Call/Attempt ID, timestamp,
token, latenza, modello, successo, retry, ruolo, Agent ID, policy, finish reason,
provider, request ID ed eventuale errore.

### Backend LLM

- `Docker/ollama_client.py`: conserva la firma usata dall'upstream, ignora gli
  URL Ollama e delega a `hf_client.py`.
- `Docker/agent_prompting.py`: usa l'adapter compatibile e richiede metadata.
- i tre file Compose passano `HF_TOKEN` al server.

L'API di compatibilità minimizza le modifiche alle policy. Di conseguenza il
nome storico `_sa_call_ollama` resta nel codice anche quando la richiesta viene
inviata a Hugging Face.

### Docker Compose e riproducibilità

- `Docker/docker-compose.dynamic.voting-based.yml`
- `Docker/docker-compose.dynamic.role-based.yml`
- `Docker/docker-compose.dynamic.debate-based.yml`

I file ricevono dall'ambiente:

```text
HF_TOKEN
NUM_ROUNDS
AP4FED_EXPERIMENT_ID
AP4FED_RUN_ID
AP4FED_GLOBAL_SEED
```

`NUM_ROUNDS` sostituisce il valore fisso `2`. Dal 3 agosto 2026 il seed viene
passato anche a tutti i client, non soltanto al server; questa correzione è
necessaria perché data loading e training avvengono nei processi client.

Nel Compose voting il ritardo di avvio client passa da 5 a 15 secondi per
ridurre race condition durante il bootstrap.

### Dataset condivisi

`Docker/taskA.py` usa un file lock POSIX (`fcntl`) per serializzare download e
lettura iniziale dei dataset torchvision nel volume `./data`. Se rileva una
cache corrotta, pulisce le directory raw/processed interessate e riprova.

Effetto: i cinque client non estraggono contemporaneamente lo stesso archivio.
Conseguenza: il fork supporta macOS/Linux, non Windows nativo.

### Logging server

`Docker/server.py` estrae anche `aggregation_baseline` dalla tupla dei dati
client e la inoltra al logger del round. Senza questa voce il disallineamento
della tupla può associare colonne errate nel CSV.

### Aggregation manager

`Docker/aggregation_baselines.py` mantiene la logica upstream per FedAvg,
FedAvgM, FedProx, FedAdam, FedAdagrad, FedYogi e QFedAvg. La differenza corrente
rispetto al commit di riferimento è soltanto il newline finale, non una modifica
funzionale.

### Configurazione di default

`Docker/configuration/config.json` è personalizzato per il setup della tesi:

- Docker, 10 round;
- 5 client e 5 client per round;
- voting;
- modello HF DeepSeek-R1-Distill-Llama-8B;
- AG News/MLP nella configurazione attualmente lasciata nel file;
- Client Selector inizialmente attivo nel file operativo.

La pipeline non usa questo stato come template: copia temporaneamente
`experiment_configs/testo.json` o `immagine.json` e poi ripristina il file.

## Output nuovi

Ogni run può produrre:

- `config.json`;
- `execution.log`;
- `FLwithAP_performance_metrics.csv`;
- snapshot `FLwithAP_performance_metrics_roundN.csv`;
- `FLwithAP_adaptation_rationales.csv` e rationale per round;
- `FLwithAP_agent_metrics.csv`.

Ogni modalità produce inoltre `average/summary.json`; l'esperimento produce
`manifest.json`.

## Limitazioni note

- Nessuna strategia surrogate C1/W1/distillation è ancora presente nel branch
  `final_configuration`.
- La pipeline salva branch, commit e stato dirty, ma non crea automaticamente il
  branch dell'esperimento.
- `--commit-results` non crea un branch e non verifica preventivamente che
  `thesis-experiments` sia pulito.

Questi punti devono essere risolti o formalmente accettati nel protocollo prima
della campagna comparativa finale.
