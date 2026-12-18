# AP4Fed Surrogate — inference telemetry setup

This is a historical DeepSeek branch for configuring remote inference and recording token usage, latency and failed calls. It provides the experiment runner and non-agentic baseline runner, but does not implement the later FLASH caching or distillation mechanisms.

This work started from [AP4Fed](https://github.com/IvanComp/AP4Fed). The agents control the Client Selector, Heterogeneous Data Handler and Message Compressor. This branch is one part of the FLASH thesis code; other implementations live in separate branches.

Recorded runs and the final analysis are in [thesis-experiments](https://github.com/lucabord/thesis-experiments). Open [FLASH_Analysis.ipynb](https://colab.research.google.com/github/lucabord/thesis-experiments/blob/main/FLASH_Analysis.ipynb) to inspect the results without running new experiments. The notebook needs no Docker or inference credentials.

## Run this branch

Install Git, Python 3 and Docker with the Compose plugin, then:

```bash
git clone --branch exp002-output-tokens-2048 https://github.com/lucabord/ap4fed-surrogate.git
cd ap4fed-surrogate
git clone https://github.com/lucabord/thesis-experiments.git ../thesis-experiments
```

Edit `Docker/experiment_configs/testo.json` and `immagine.json`. They select AG_NEWS/MLP and FashionMNIST/CNN 16k, with five clients and ten rounds. Set `llm_settings.max_output_tokens` to at most 4096 in both files: the older templates contain 20000, which this runner rejects.

Validate a new experiment ID without starting containers:

```bash
python3 Docker/experiment_pipeline.py FLASH_NEW_RUN \
  --results-repo ../thesis-experiments \
  --config-dir Docker/experiment_configs \
  --runs 10 \
  --dry-run
```

For a real campaign, export `HF_TOKEN="<your-hugging-face-token>"` and repeat the command without `--dry-run`. The token is needed for new remote inference calls, not for cloning these public repositories. Ten runs per task give 20 runs.

Use a new ID for a new campaign; add `--resume` to continue the same one. The runner saves a manifest, each run's configuration, logs and CSV metrics under the results repository's `experiments/` folder. Exact paths depend on the branch. Run campaigns one at a time because they share containers and runtime files.
