# Changelog — Modifiche rispetto al codice originale AP4Fed

Repo originale: https://github.com/IvanComp/AP4Fed  
Commit di riferimento: main branch, luglio 2026

---

## 2026-07-25

### Fix: `Docker/server.py` — tuple unpack da 15 a 16 elementi
- **File:** `Docker/server.py`, funzione `weighted_average_global()`, riga ~760
- **Problema:** La funzione costruiva una tupla da 16 elementi (aggiungendo `aggregation_baseline`) ma l'unpack ne aspettava solo 15, causando `ValueError: too many values to unpack (expected 15)` al termine di ogni round.
- **Fix:** Aggiunto `aggregation_baseline` alla lista di variabili nell'unpack.

### Fix: `Docker/configuration/config.json` — client_details mancanti
- **File:** `Docker/configuration/config.json`
- **Problema:** Il file originale aveva solo 2 `client_details` (client_id 1 e 2) ma il `docker-compose.dynamic.voting-based.yml` definisce 5 container client. La funzione `build_client_partition_map` in `taskA.py` partiziona i dati solo tra i client presenti in `client_details`, lasciando i client 3, 4, 5 senza dati (`num_samples=0`).
- **Fix:** Aggiunti `client_details` per tutti e 5 i client (client_id 1-5).

### Change: `Docker/configuration/config.json` — parametri esperimento
- `rounds`: 2 → 10
- `clients`: 2 → 5
- `clients_per_round`: 2 → 5
- `adaptation`: `"None"` → `"voting"`
- `LLM`: `"llama3.2:3b"` → `"deepseek-r1:8b"`
- `dataset`: `"CIFAR-10"` → `"FashionMNIST"` (già presente nel file originale scaricato)

### Fix: `Docker/docker-compose.dynamic.voting-based.yml` — sleep troppo breve
- **File:** `Docker/docker-compose.dynamic.voting-based.yml`
- **Problema:** I client usavano `sleep 5` prima di connettersi al server. Con build Docker veloci (cache hit), tutti i container partono quasi simultaneamente e 5 secondi non bastano per il server ad essere pronto, causando `Connection refused` su tutti i client.
- **Fix:** `sleep 5` → `sleep 15` per tutti e 5 i client.

---

## Modifiche future pianificate

- Aggiungere modelli surrogati in `surrogate/` (distillazione, white-box, caching)
- Script di analisi dei log in `notebooks/`
