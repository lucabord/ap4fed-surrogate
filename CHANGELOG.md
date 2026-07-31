# Changelog — Modifiche rispetto al codice originale AP4Fed

Repo originale: https://github.com/IvanComp/AP4Fed  
Commit di riferimento: main branch, luglio 2026

---

## 2026-07-31

### Allineamento minimo per replica HF
- **File:** `Docker/agent_prompting.py`
- **Modifica:** rimosso un residuo a livello modulo che chiamava `_sa_call_hf(model, prompt, ...)` durante l'import, causando `NameError` e fermando il server subito all'avvio.
- **Effetto:** `agent_prompting.py` ora importa correttamente e usa `hf_client.py` per le chiamate al router HF.

### Ripristino del comportamento ufficiale per l'aggregation manager
- **File:** `Docker/aggregation_baselines.py`
- **Modifica:** ripristinata la versione ufficiale del manager delle baselines di aggregazione, con supporto ai baseline Flower previsti dall'upstream.
- **Effetto:** il server torna ad usare la logica originale di AP4Fed per `FedAvg`, `FedAvgM`, `FedProx`, `FedAdam`, `FedAdagrad`, `FedYogi` e `QFedAvg`.

### Docker server image
- **File:** `Docker/Dockerfile.server`
- **Modifica:** rimosso il copy esplicito di `aggregation_baselines.py` perché il file è già disponibile tramite il mount del volume del repository.
- **Effetto:** il build del server resta coerente con la struttura del progetto e non introduce duplicazioni inutili.

### Integrazione HF nel compose voting-based
- **File:** `Docker/docker-compose.dynamic.voting-based.yml`
- **Modifica:** aggiunta la variabile `HF_TOKEN` all'ambiente del server e dei client; aumentato `sleep 5` a `sleep 15` per dare più tempo al server di avviarsi prima della connessione dei client.
- **Effetto:** i container possono chiamare HF e il bootstrap Docker è più robusto quando la build è veloce.

### Reroute LLM verso HF
- **File:** `Docker/ollama_client.py`, `Docker/agent_prompting.py`
- **Modifica:** la compatibilità con `ollama_client` è stata mantenuta solo come wrapper, ma le chiamate ora delegano a `hf_client.py`; in parallelo `agent_prompting.py` importa il wrapper corretto per evitare il `NameError` su `_sa_call_ollama`.
- **Effetto:** voting/role/debate/single non cercano più un servizio Ollama esterno e usano HF in modo coerente.

### Dataset condiviso nel volume Docker
- **File:** `Docker/taskA.py`
- **Modifica:** aggiunto un file lock per serializzare il download/estrazione dei dataset torchvision sul volume condiviso `./data`, con retry e pulizia se la cache risulta corrotta.
- **Effetto:** i 5 client non provano più a scaricare FashionMNIST/MNIST in parallelo sulla stessa cartella, riducendo gli errori `File not found or corrupted` e `invalid literal for int() with base 16: b''`.

### Note residue rispetto all'ufficiale
- **File:** `Docker/configuration/config.json`
- **Modifica mantenuta:** configurazione dell'esperimento ancora personalizzata per la replica surrogate (5 client, 10 round, `adaptation: "voting"`, `LLM` HF, `FashionMNIST`, `heterogeneous_data_handler` attivo).
- **Effetto:** questi valori non sono parte dell'upstream puro, ma servono alla tua esecuzione HF e al setup attuale del surrogate.

