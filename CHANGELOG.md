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

## Riepilogo

Le modifiche servono a:

- eseguire l'inferenza LLM tramite Hugging Face invece di Ollama;
- registrare token input/output, timestamp, latenza, retry ed esito;
- orchestrare 10 run testo e 10 run immagini;
- conservare output separati e un riepilogo per modalità;
- rendere ripetibili le run attraverso un seed propagato ai container;
- evitare la corruzione della cache dataset condivisa tra cinque client;
- correggere alcuni problemi di integrazione necessari per la replica.

Queste modifiche preparano l'infrastruttura sperimentale. Non implementano da
sole C1 caching, distillation o un surrogate white-box.

## File completamente nuovi

### `Docker/experiment_pipeline.py`

Orchestratore della campagna sperimentale. Valida i template testo/immagine,
avvia Docker Compose, separa `run_01` ... `run_10`, supporta `--resume`, crea il
manifest e produce `average/summary.json`.

Limitazione attuale: il summary aggrega la telemetria LLM, ma non tutte le
metriche FL. La validazione controlla la presenza dei CSV e l'identità della
run, ma non rende fallita la campagna quando una chiamata agente usa il fallback.

### `Docker/hf_client.py`

Adapter per il router Hugging Face. Legge `HF_TOKEN` dall'ambiente e, quando
richiesto, restituisce contenuto, token, timestamp UTC, latenza e modello.

### `Docker/experiment_configs/testo.json`

Template con 10 round, 5 client, AG News IID, MLP, voting e modello
`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`.

### `Docker/experiment_configs/immagine.json`

Template equivalente per FashionMNIST IID e CNN 16k.

### `Docker/tests/test_agent_metrics.py`

Test di regressione per metadata HF e retry/telemetria.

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
- `Docker/agent_prompting.py`: aggiunge retry con backoff e inoltra i metadata al
  recorder condiviso.
- `Docker/agent_policy_single.py`: collega single-agent a recorder e round.
- `Docker/agent_policy_voting.py`: registra separatamente tre voter e
  coordinator.
- `Docker/agent_policy_role.py`: registra ruolo e ID degli specialisti.
- `Docker/agent_policy_debate.py`: registra agenti e turni di debate.

I campi introdotti sono Experiment ID, Run ID, FL Round, timestamp start/end,
prompt/completion/total token, latenza, modello, successo, retry, ruolo, agent
ID, policy e lunghezza rationale.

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
- Il summary non calcola ancora medie e deviazioni standard di tutte le metriche
  FL.
- Le chiamate agente fallite sono annotate ma non invalidano automaticamente il
  manifest.
- Una risposta HF con reasoning ma senza `content` genera un fallback; i costi
  della chiamata fallita possono risultare sottostimati nella telemetria.
- La pipeline non impone il nome del branch e non salva automaticamente commit,
  branch o stato dirty nel manifest.
- `--commit-results` non crea un branch e non verifica preventivamente che
  `thesis-experiments` sia pulito.

Questi punti devono essere risolti o formalmente accettati nel protocollo prima
della campagna comparativa finale.
