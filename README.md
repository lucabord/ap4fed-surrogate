# AP4Fed Surrogate

Versione modificata di [AP4Fed](https://github.com/IvanComp/AP4Fed) per la tesi magistrale su modelli surrogati per agenti LLM in Federated Learning.

## Obiettivo

Sostituire le chiamate LLM (30-70s/round) con modelli surrogati leggeri (ms/round) che imitano le decisioni degli agenti, tramite tre tecniche:
1. **Distillation** — MLP/Random Forest addestrati sulle decisioni LLM
2. **White Box** — Decision Tree con regole interpretabili
3. **Caching** — nearest-neighbor sui round precedenti

## Struttura

```
Docker/         ← codice AP4Fed modificato (vedi CHANGELOG.md per le diff)
surrogate/      ← modelli surrogati (da aggiungere)
notebooks/      ← analisi e esperimenti
```

## Setup

Vedi `StepByStep/Guida_Setup_e_Replica.md` per la guida completa.

## Modifiche rispetto all'originale

Vedi `CHANGELOG.md`.

## Pipeline degli esperimenti

Ogni esperimento deve partire da un branch dedicato creato da `final_configuration`:

```bash
git switch final_configuration
git switch -c experiment/EXP002_nome-esperimento
```

Prima di consumare risorse, validare entrambe le configurazioni:

```bash
python3 Docker/experiment_pipeline.py EXP002_nome-esperimento \
  --results-repo /percorso/thesis-experiments --dry-run
```

La campagna completa esegue 10 run su testo e 10 su immagini, controlla tutti gli
output e crea `testo/run_01..10`, `immagine/run_01..10` e i rispettivi riepiloghi
`average/summary.json`:

```bash
HF_TOKEN=... python3 Docker/experiment_pipeline.py EXP002_nome-esperimento \
  --results-repo /percorso/thesis-experiments --commit-results
```

Il codice dell'esperimento va committato sul branch di `ap4fed-surrogate` prima
della campagna. I risultati vengono committati in `thesis-experiments` soltanto
se entrambe le modalità e tutte le 10 run superano la validazione.
