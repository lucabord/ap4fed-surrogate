# EXP001 — Voting-Based, 10 round, FashionMNIST IID — 2026-07-31

## Configurazione

| Parametro | Valore |
|---|---|
| Strategia agenti | Voting-Based |
| LLM | DeepSeek-r1:8b (via Ollama locale) |
| Dataset | FashionMNIST |
| Distribuzione dati | IID |
| Modello locale | CNN 16k |
| Numero client | 5 (3 high-spec cpu=5, 2 low-spec cpu=3) |
| Round | 10 |
| Epochs per round | 1 | 

## Risultati per round (valori estratti da `Docker/performance/FLwithAP_performance_metrics.csv`)

| Round | Val F1 | Agent Time (s) | Pattern attivi (CS, CC, MC, MCV, MTM, HDH) |
|---|---|---|---|
| 1 | 0.7468 | 21.29 | {OFF,OFF,OFF,OFF,OFF,OFF} |
| 2 | 0.8161 | 21.96 | {OFF,OFF,OFF,OFF,OFF,OFF} |
| 3 | 0.8359 | 20.15 | {OFF,OFF,OFF,OFF,OFF,OFF} |
| 4 | 0.8420 | 20.59 | {ON,OFF,OFF,OFF,OFF,OFF} |
| 5 | 0.8474 | 23.51 | {ON,OFF,OFF,OFF,OFF,OFF} |
| 6 | 0.8503 | 21.03 | {OFF,OFF,OFF,OFF,OFF,OFF} |
| 7 | 0.8562 | 18.43 | {OFF,OFF,OFF,OFF,OFF,OFF} |
| 8 | 0.8641 | 20.49 | {ON,OFF,OFF,OFF,OFF,OFF} |
| 9 | 0.8668 | 21.88 | {ON,OFF,OFF,OFF,OFF,OFF} |
| 10 | 0.8674 | 0.00 | {OFF,OFF,OFF,OFF,OFF,OFF} |

Legenda pattern: CS=Client Selector, CC=Client Cluster, MC=Message Compressor, MCV=Model Co-Versioning, MTM=Multi-Task Model Trainer, HDH=Heterogeneous Data Handler

## Statistiche aggregate

- Val F1 finale (round 10): **0.8674**
- Val F1 iniziale (round 1): **0.7468**
- Miglioramento: +0.1206 (+16.15%)
- Agent Time medio per round (client 5 proxy): **18.93s** (range 0.00–23.51s)
- Pattern più attivato: **Client Selector** (4/10 round)
- HDH non attivato in questa run

## Osservazioni

- Il Val F1 migliora costantemente fino a stabilizzarsi intorno a 0.86–0.87.
- Agent Time è relativamente basso (~20s) rispetto ad aspettative di reasoning LLM pesante; round 10 mostra `Agent Time=0.00s` (anomalia di logging).
- Client Selector è stato attivato nei round 4,5,8,9.
- Questi risultati sono basati sulle righe del client 5 nel CSV aggregato (`Docker/performance/FLwithAP_performance_metrics.csv`), che nel nostro setup contiene le metriche di validazione.

## File dati collegati

- `Docker/performance/FLwithAP_performance_metrics.csv`
- `Docker/performance/FLwithAP_performance_metrics_round{1..10}.csv`
- `Docker/performance/FLwithAP_adaptation_rationales.csv`

 
