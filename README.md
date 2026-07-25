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
