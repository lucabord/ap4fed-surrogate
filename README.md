# AP4Fed Surrogate — D+I

This branch implements **D+I distillation with DeepSeek-R1-Distill-Llama-8B**. Three logistic models learn the agents' decisions. Examples are weighted by vote share, specialist confidence or debate consensus turn. Compared with D, role-based teachers also receive an instruction to report confidence. The Gate calls the agents when the student is not ready or confident enough.

This work started from [AP4Fed](https://github.com/IvanComp/AP4Fed). The agents control the Client Selector, Heterogeneous Data Handler and Message Compressor. This branch is one part of the FLASH thesis code; other implementations live in separate branches.

Recorded runs and the final analysis are in [thesis-experiments](https://github.com/lucabord/thesis-experiments). Open [FLASH_Analysis.ipynb](https://colab.research.google.com/github/lucabord/thesis-experiments/blob/main/FLASH_Analysis.ipynb) to inspect the results without running new experiments. The notebook needs no Docker or inference credentials.

## Run this branch

Install Git, Python 3 and Docker with the Compose plugin, then:

```bash
git clone --branch distillation_online_progressive_handoff_with_PPLR_intuitions https://github.com/lucabord/ap4fed-surrogate.git
cd ap4fed-surrogate
git clone https://github.com/lucabord/thesis-experiments.git ../thesis-experiments
```

Edit `Docker/experiment_configs/distillation/testo.json` and `immagine.json`. They select AG_NEWS/MLP and FashionMNIST/CNN 16k, with five clients and ten rounds. The teacher strategy is set by `distillation_fallback`; warm-up, uncertainty band and regularisation are in the same JSON files. Training stays within each run; debate examples without unanimous consensus are excluded.

Validate a new experiment ID without starting containers:

```bash
python3 Docker/experiment_pipeline.py FLASH_NEW_RUN \
  --results-repo ../thesis-experiments \
  --config-dir Docker/experiment_configs/distillation \
  --runs 10 \
  --dry-run
```

For a real campaign, export `HF_TOKEN="<your-hugging-face-token>"` and repeat the command without `--dry-run`. The token is needed for new remote inference calls, not for cloning these public repositories. Ten runs per task give 20 runs.

Use a new ID for a new campaign; add `--resume` to continue the same one. The runner saves a manifest, each run's configuration, logs and CSV metrics under the results repository's `experiments/` folder. Exact paths depend on the branch. Run campaigns one at a time because they share containers and runtime files.
