# AP4Fed Surrogate — FLASH

This repository contains the code developed for the Bordin–Menegale master's thesis on reducing the cost of LLM agents in Federated Learning.

We started from [AP4Fed](https://github.com/IvanComp/AP4Fed), a platform for running Federated Learning experiments with architectural patterns. Its agent layer can decide which patterns to turn on or off after each round. Our extension, **FLASH**, serves some of those decisions locally, using cached decisions or small learned models. When the local mechanism is not ready or confident enough, the LLM agents decide instead.

The original platform and agent strategies come from AP4Fed. This work adds the handoff mechanisms, remote inference integration, experiment runners and measurements used in the thesis. [CHANGELOG.md](CHANGELOG.md) contains notes on changes to the original platform; each campaign branch keeps its own history.

## Code, data and analysis

| Repository | What it contains |
|---|---|
| **This repository** | Experiment code, Docker setup, mechanism implementations and configurations. |
| [thesis-experiments](https://github.com/lucabord/thesis-experiments) | Archived runs, effective configurations, logs and measurements. |
| [FLASH_Analysis.ipynb](https://github.com/lucabord/thesis-experiments/blob/main/FLASH_Analysis.ipynb) | Analysis of the recorded runs, including the thesis tables and figures. |

To inspect the thesis results, start with the notebook. Running the analysis does not require Docker, an LLM service or a Hugging Face token. The instructions below are for running **new experiments**.

## What FLASH does

The agents control three patterns: **Client Selector**, **Heterogeneous Data Handler** and **Message Compressor**. FLASH sits before the agents and tries to provide their next decision locally.

| Mechanism | How it provides a decision |
|---|---|
| **C1** | Reuses the decision of a nearby stored state, using 19 state features and adaptive distance weights. |
| **C2** | Retrieves decisions per pattern using 12 features based on the Expert-Driven rules, fixed feature weights and robust scaling. |
| **D** | Learns one logistic regression per pattern from the agents' decisions, with equal weights for usable examples. |
| **D+I** | Uses the same student models, weighting examples with signals from the agents: vote share, specialist confidence or debate consensus turn. |

Each run starts with an empty memory. A Gate checks whether the cached or learned proposal can be used; otherwise it defers to the agents. The student learns from agent decisions, not from its own predictions. D and D+I both exclude debate examples without unanimous consensus. With role-based coordination, D+I also changes the teacher prompt to request confidence.

The mechanisms support **voting**, **role-based** and **debate-based** coordination. The archive also includes Original runs without FLASH, and the Never, Random and Expert-Driven policies without LLMs.

## Choose the experiment branch

The implementations used for the campaigns are kept in separate branches. A clone starts on `main`; switch to the branch you need before running an experiment. Changing a JSON value alone does not turn one implementation into another.

| Campaign | DeepSeek branch | Qwen branch |
|---|---|---|
| Original LLM baselines | `baselines_final` | `baseline_final_qwen_32B` |
| C1 | `caching_online_nn_with_adw` | `caching_online_nn_with_adw_Qwen_3_32B` |
| C2 | `c2_knn_exp_driven_mad` | `c2_knn_exp_driven_mad_Qwen_3_32B` |
| D | `distillation_online_progressive_handoff_with_PPLR` | `distillation_online_progressive_handoff_with_PPLR_Qwen_3_32B` |
| D+I | `distillation_online_progressive_handoff_with_PPLR_intuitions` | `distillation_online_progressive_handoff_with_PPLR_intuitions_Qwen_3_32B` |

For an archived run, its `manifest.json` identifies the code commit and branch; its `config.json` gives the settings actually used. Use these records when reproducing a specific result, since branch tips and templates may change.

## Experimental setup

The thesis uses five clients, ten FL rounds and a mixture of two IID and three non-IID clients. There are nine adaptive decisions per run, because no next-round decision is needed after the last round.

| Runner modality | Dataset | Training model |
|---|---|---|
| `testo` | AG_NEWS | MLP |
| `immagine` | FashionMNIST | CNN 16k |

The LLMs are DeepSeek-R1-Distill-Llama-8B and Qwen3-32B. The fork calls remote inference through the Hugging Face router and records token usage, latency, failures and provider details alongside FL metrics.

## Run a new experiment

### 1. Prepare the machine

Install Git, Python 3 and Docker with the Compose plugin. The Dockerfiles install the training dependencies inside the containers, including Flower, PyTorch and scikit-learn. The host runner uses the Python standard library.

```bash
git --version
python3 --version
docker info
docker compose version
```

The five clients run together. Check the CPU and memory settings in the selected Compose file and make sure the machine has enough capacity. Dataset downloads and remote inference also need network access.

### 2. Clone both repositories and choose a branch

The following example uses **D+I with Qwen**:

```bash
mkdir -p ~/flash
cd ~/flash
git clone https://github.com/lucabord/ap4fed-surrogate.git
git clone https://github.com/lucabord/thesis-experiments.git
cd ap4fed-surrogate
git switch distillation_online_progressive_handoff_with_PPLR_intuitions_Qwen_3_32B
```

### 3. Check the configuration

For this example, edit `Docker/experiment_configs/distillation/testo.json` and `immagine.json`. They select `adaptation: distillation`, the LLM, warm-up, uncertainty band and client settings. `--distillation-fallback` selects `voting`, `role` or `debate`.

The D/D+I campaign settings use three initial teacher decisions, regularisation `C=0.1`, and at least two examples per class before fitting a pattern's logistic model. The uncertainty bands are `[0.45, 0.55]`, `[0.40, 0.60]` and `[0.35, 0.65]`.

Check the files on the branch you selected. The campaign validator requires ten rounds, five clients and at most 4,096 output tokens. Some older top-level templates still specify 20,000 tokens and must be adjusted before use. To repeat an archived experiment, copy its effective settings rather than assuming a template matches them.

### 4. Validate without starting Docker

Use a new experiment ID:

```bash
python3 Docker/experiment_pipeline.py FLASH_NEW_RUN \
  --results-repo ../thesis-experiments \
  --config-dir Docker/experiment_configs/distillation \
  --distillation-fallback voting \
  --runs 10 \
  --modalities testo immagine \
  --dry-run
```

This checks both configurations without running containers or calling an LLM. No inference token is needed for this step.

### 5. Start the campaign

Export a Hugging Face token with access to the configured inference provider. This credential is needed for remote inference, even though the GitHub repositories are public.

```bash
export HF_TOKEN="<your-hugging-face-token>"
python3 Docker/experiment_pipeline.py FLASH_NEW_RUN \
  --results-repo ../thesis-experiments \
  --config-dir Docker/experiment_configs/distillation \
  --distillation-fallback voting \
  --runs 10 \
  --modalities testo immagine
```

`--runs 10` means ten runs **per modality**, so this command starts twenty runs. The runner temporarily applies the selected configuration, starts Docker Compose, archives the measurements and restores the previous configuration. It does not push results to GitHub automatically.

Add `--resume` to the same command to continue an interrupted campaign. The runner checks completed runs and refuses to overwrite an existing campaign without this option. Use `--skip-build` only when the matching Docker images have already been built. Run campaigns one at a time: they share runtime configuration files and container names.

## Outputs

On the Qwen example branch, the campaign is saved under:

```text
thesis-experiments/experiments/Qwen_32B/FLASH_NEW_RUN/
├── manifest.json
├── testo/
│   ├── run_01/
│   │   ├── config.json
│   │   ├── execution.log
│   │   ├── FLwithAP_performance_metrics.csv
│   │   ├── FLwithAP_agent_metrics.csv
│   │   └── FLwithAP_distillation_decisions.csv
│   └── average/summary.json
└── immagine/
    ├── run_01/
    └── average/summary.json
```

Paths vary between campaign branches. The results repository groups the archived runs by LLM, mechanism and strategy.

The manifest stores the source commit, configuration and campaign status. Each run keeps its effective configuration and logs. FL CSVs contain round metrics; agent CSVs contain inference telemetry; caching/distillation CSVs contain local decisions, fallbacks and timing. Summaries aggregate the completed runs.

A successful campaign must complete all ten FL rounds. Failed agent calls are also recorded, so campaign success does not mean every remote call succeeded. Check the manifest, run logs and failure counters when inspecting a result.

## Other runners and useful files

- `Docker/baseline_pipeline.py`: Never, Random and Expert-Driven campaigns.
- `Docker/run_distillation_interval_sensitivity.py`: runs the three uncertainty bands across the selected strategies.
- `Docker/experiment_configs/distillation_sensitivity/intervals.json`: the uncertainty-band plan.
- `Docker/surrogate_caching.py`: state representation and cache implementation for the selected branch.
- `Docker/surrogate_distillation.py`: run-local student models.
- `Docker/agent_policy_distillation.py`: teacher calls, Gate decisions and logging.
- `Docker/hf_client.py`: remote inference adapter and telemetry.
- `Docker/docker-compose.dynamic.*.yml`: server/client services and resource settings.

For example, validate the sensitivity plan with a new group name:

```bash
python3 Docker/run_distillation_interval_sensitivity.py \
  --experiment-group FLASH_NEW_SENSITIVITY \
  --dry-run
```

Omit `--dry-run` to run it. By default, the plan covers three bands, three strategies and both modalities, with ten runs per modality. Add `--fallbacks role` to restrict the strategy. Use the same group name and `--resume` to continue a previous plan.

For unit tests, use a Python environment with pytest, NumPy, pandas and scikit-learn:

```bash
python3 -m pytest Docker/tests
```

For the archived experiment data and the final analysis, continue to [thesis-experiments](https://github.com/lucabord/thesis-experiments).
