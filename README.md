# AP4Fed Surrogate — non-agentic baselines

This branch runs the **Never, Random and Expert-Driven baselines**, without LLM calls. Never leaves adaptation off; Random chooses pattern states randomly; Expert-Driven uses the implemented metric-based rules. These runs provide quality and execution-time references for the agentic experiments.

This work started from [AP4Fed](https://github.com/IvanComp/AP4Fed). The agents control the Client Selector, Heterogeneous Data Handler and Message Compressor. This branch is one part of the FLASH thesis code; other implementations live in separate branches.

Recorded runs and the final analysis are in [thesis-experiments](https://github.com/lucabord/thesis-experiments). Open [FLASH_Analysis.ipynb](https://colab.research.google.com/github/lucabord/thesis-experiments/blob/main/FLASH_Analysis.ipynb) to inspect the results without running new experiments. The notebook needs no Docker or inference credentials.

## Run this branch

Install Git, Python 3 and Docker with the Compose plugin, then:

```bash
git clone --branch baselines_never_random_expdriven_diff_configuration https://github.com/lucabord/ap4fed-surrogate.git
cd ap4fed-surrogate
git clone https://github.com/lucabord/thesis-experiments.git ../thesis-experiments
```

Edit `Docker/experiment_configs/testo.json` and `immagine.json`. They select AG_NEWS/MLP and FashionMNIST/CNN 16k, with five clients and ten rounds. This branch keeps an alternative experimental configuration; compare its client settings before combining results with other baseline campaigns.

Validate a new experiment ID without starting containers:

```bash
python3 Docker/baseline_pipeline.py FLASH_NEW_BASELINES \
  --results-repo ../thesis-experiments \
  --config-dir Docker/experiment_configs \
  --runs 10 \
  --baselines never random expert_driven \
  --dry-run
```

Remove `--dry-run` to run the baselines. No Hugging Face token is needed. Ten runs for each of three policies and two tasks give 60 runs.

Use a new ID for a new campaign; add `--resume` to continue the same one. The runner saves a manifest, each run's configuration, logs and CSV metrics under the results repository's `experiments/` folder. Exact paths depend on the branch. Run campaigns one at a time because they share containers and runtime files.
