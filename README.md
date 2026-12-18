# AP4Fed Surrogate — early Ollama setup

This is an early AP4Fed agent setup using **Ollama**, before the remote Hugging Face integration and FLASH handoff mechanisms. It contains voting, role-based and debate-based policies, but no campaign pipeline, C1/C2 cache or D/D+I student.

This work started from [AP4Fed](https://github.com/IvanComp/AP4Fed). The agents control the Client Selector, Heterogeneous Data Handler and Message Compressor. This branch is one part of the FLASH thesis code; other implementations live in separate branches.

Recorded runs and the final analysis are in [thesis-experiments](https://github.com/lucabord/thesis-experiments). Open [FLASH_Analysis.ipynb](https://colab.research.google.com/github/lucabord/thesis-experiments/blob/main/FLASH_Analysis.ipynb) to inspect the results without running new experiments. The notebook needs no Docker or inference credentials.

## Run this branch

Install Git, Python 3 and Docker with the Compose plugin, then:

```bash
git clone --branch mene https://github.com/lucabord/ap4fed-surrogate.git
cd ap4fed-surrogate
git clone https://github.com/lucabord/thesis-experiments.git ../thesis-experiments
```

Edit `Docker/configuration/config.json` for the dataset, clients, rounds and coordination strategy. Start an Ollama service reachable from the Docker server and load the model named in that configuration (`deepseek-r1:8b` in this snapshot). This branch does not use `HF_TOKEN`.

```bash
cd Docker
export NUM_ROUNDS=10
docker compose -f docker-compose.dynamic.voting-based.yml config
docker compose -f docker-compose.dynamic.voting-based.yml up --build
```

The first command checks the Compose configuration. Before starting, align the client and server round settings: this older Compose file contains fixed client round values. Choose the matching role/debate Compose file when changing strategy.

Metrics and logs are written through the `Docker/performance/` and `Docker/logs/` mounts. This branch does not archive a campaign automatically. For a thesis result, use its recorded code commit and effective configuration from the results repository.
