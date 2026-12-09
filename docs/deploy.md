# Running on the home server

Part 3 trains on a GPU and serves from a machine that stays up: my home
server (`gagau`, reached with `ssh home`), which already runs a shared
stack of Postgres, an S3-compatible object store (Garage) and MLflow. It
is private: reachable over my VPN (Tailscale) only, and sometimes switched
off for days. Nothing here is a public URL.

**Status: deployed on 2026-12-09.** The API runs on the server and serves
`b3-pulse-baseline@champion`; the lake is in Garage and both models are in
the shared MLflow. Still open: the lake has not yet been seen in a nightly
backup, and no reboot test has been done.

Local development is unchanged: `infra/docker-compose.yml` (MinIO), a
SQLite `mlflow.db`, and the commands in the README.

## Shape

```
Service name:   b3_pulse (accounts) / b3-pulse (compose project, bucket, ~/projects/b3-pulse)
Runs:           api (always on, CPU), train (jobs, GPU)
Port:           8100 on the Tailscale IP, container port 8000
Shared stack:   MLflow account (tracking and registry), Garage bucket (the lake)
State:          bronze / silver / features parquet -> Garage bucket b3-pulse   -> in the nightly backup
                runs, metrics, registered models   -> MLflow                    -> in the nightly backup
                warehouse.duckdb (views only)      -> /tmp in each container    -> not backed up, rebuilt on open
GPU:            jobs only. A full retrain (ingest, 8 fits, logging) takes about 40 s; memory not measured.
Schedule:       none yet. Planned: weekly retrain, Sundays 04:00 server time.
Writes on the server: clone, 2 accounts, image build, compose up
```

No Postgres database: nothing in the service writes relational state yet.
A prediction log (for a rolling-MAE drift panel) would be the reason to
add one.

## How the pieces talk

```
compose service `train` (run by hand, exits when done, has the GPU)
  b3-pulse                              yfinance -> bronze -> silver -> features   (Garage)
  python -m b3_pulse.smoke              one LSTM step on the GPU, a read of the feature store,
                                        a run and an artifact through MLflow and back
  python -m b3_pulse.models.baseline.train
                                        train, log, register, point `champion` at it   (MLflow)
  python -m b3_pulse.retrain --require-gpu   (the default command)
                                        refresh the lake, train the LSTM on the GPU, log the run,
                                        register a version of b3-pulse-lstm, and move its
                                        `champion` alias only if the new version earns it

compose service `api` (always on, no GPU)
  background thread: every 5 minutes, ask MLflow which version `champion`
  points at; load it if it is not the one in memory
  /health says which version is being served, or why none is
```

Three rules hold this together. Each is in the code named after it.

- **Serving contract** (`src/b3_pulse/models/registry.py`). A registered
  model is an MLflow pyfunc that takes the last `lookback` rows of
  features and returns the next day's close in BRL, and says so in its
  metadata. The API reads `lookback`, `feature_columns` and `ticker` from
  the model, so swapping the baseline for the LSTM needs no API change.
- **Promotion** (same file). A new LSTM version becomes `champion` only
  if its test MAE beats persistence (tomorrow = today) and beats the
  current champion scored on the same days. The reason is written on the
  model version as the tag `promotion`, promoted or not. The baseline's
  own training still points its alias at whatever it just trained.
- **The API follows the alias** (`src/b3_pulse/api/model_store.py`). It is
  never restarted to pick up a model. It starts without MLflow, keeps
  serving the model it has if MLflow goes away, and picks up a moved alias
  within `REGISTRY_POLL_SECONDS` (default 300). `/predict` answers 503
  until a model is loaded.

The API has no GPU on purpose: the server has one 11 GB card, and an API
holding part of it all day would take it from training.

## Deploy

Every step below writes on the server.

```bash
# 0. Nothing else running? (read-only)
ssh home 'tmux ls; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader'

# 1. The code.
ssh home 'git clone git@github.com:jpcunhadias/b3-pulse.git ~/projects/b3-pulse'

# 2. Accounts on the shared stack and .env.server, written on the server,
#    values never shown. provision_env.sh is in my provisioning repo.
ssh home 'bash -s -- b3_pulse ~/projects/b3-pulse/.env.server bucket mlflow' < "$PROVISION_ENV"
ssh home 'echo PORT=8100 >> ~/projects/b3-pulse/.env.server'
ssh home 'cut -d= -f1 ~/projects/b3-pulse/.env.server'      # key names only
```

The rest runs on the server, inside tmux (the first build downloads
about 6 GB of PyTorch and CUDA libraries; the image is 10.3 GB):

```bash
ssh home
tmux new -s b3-pulse
cd ~/projects/b3-pulse
alias dc='docker compose -f compose.server.yaml --env-file .env.server'

# 3. Build the image (the api and train services share it).
dc build api

# 4. The GPU alone, then the lake, then everything the jobs depend on.
dc run --rm train python -m b3_pulse.smoke --require-gpu --device-only
dc run --rm train b3-pulse
dc run --rm train python -m b3_pulse.smoke --require-gpu

# 5. Something to serve first: the baseline, trained here. It loses to
#    persistence (docs/eval-review-2026-10-20.md); it is here to prove the
#    path from registry to /predict, not to be believed.
dc run --rm train python -m b3_pulse.models.baseline.train

# 6. Start the API.
dc up -d

# 7. The LSTM: train on the GPU, register, and let the rule decide.
dc run --rm train
```

## Serving the LSTM

The run's metrics and the `promotion` tag on the new version (MLflow UI,
`http://gagau:5000`) say whether it became `champion` of `b3-pulse-lstm`.
The API serves it once `.env.server` names that model:

```bash
echo SERVED_MODEL=b3-pulse-lstm >> .env.server
dc up -d                                    # recreates the api container
curl -s http://gagau:8100/health            # from the Mac
```

To serve a version the rule did not promote, move the alias by hand in
the MLflow UI. That is a decision; the job never makes it. A registered
LSTM is pickled by reference to this package, so it loads only where
`b3_pulse` is installed, which the image guarantees.

## Check

```bash
curl -s http://gagau:8100/health                         # from the Mac, over the VPN
curl -s 'http://gagau:8100/predict?ticker=PETR4.SA'
curl -s 'http://gagau:8100/model/metrics?ticker=PETR4.SA'
```

- `/health` names a model version, and `/predict` returns that same
  version in `model_version`.
- On the server, `docker ps` shows the port as `<tailscale-ip>:8100->8000`,
  never `0.0.0.0:8100`. Docker publishes ports past the firewall, so the
  bind address is the only thing keeping the API off the house's LAN.
- The backup: after the next nightly run,
  `ssh home 'du -sh ~/infra/backups/objects/b3-pulse'` shows the lake.
  Until that has been seen, the lake is "not yet confirmed in the backup".
- Coming back after a reboot is only proven by a reboot. That takes the
  whole server down, so it is done on purpose, not as part of a deploy.

## Update

```bash
ssh home 'git -C ~/projects/b3-pulse pull --ff-only'
ssh home 'cd ~/projects/b3-pulse && docker compose -f compose.server.yaml --env-file .env.server up -d --build'
```

`train` uses the image `api` builds, so one build updates both. A change
to `uv.lock` rebuilds the dependency layer; do that one in tmux.

## Roll back

- **A bad model.** Move `champion` back to the previous version in the
  MLflow UI (`http://gagau:5000`). The API follows within five minutes;
  `/health` shows it.
- **Bad code.** On the server, check out the previous commit and rebuild:

  ```bash
  cd ~/projects/b3-pulse && git checkout <previous-commit>
  docker compose -f compose.server.yaml --env-file .env.server up -d --build
  ```

## Take it down

```bash
cd ~/projects/b3-pulse && docker compose -f compose.server.yaml --env-file .env.server down
```

The bucket, the MLflow runs and the accounts stay. Removing the accounts
is a separate step in the provisioning repo.

## What has been checked

On 2026-12-09, before the deploy:

- `ruff`, `mypy` and `pytest` on the Mac; the tests use no live service.
- The retrain job end to end on the Mac's CPU against a throwaway MLflow:
  trained, logged, registered, refused promotion with the reason tagged,
  and the registered version loaded and predicted through the model store.
- The model store against the project's real local registry: it loaded
  `b3-pulse-baseline@champion` and predicted from it.
- The exact `uv.lock` on the server's GPU, in a throwaway container:
  torch 2.15.0 (CUDA 13.2 build) ran an LSTM step forward and backward on
  the RTX 2080 Ti. The installed environment is about 6 GB.
- `compose.server.yaml` as Compose 2.40 on the server reads it: the API on
  the given address and port only, no GPU; `train` with the GPU and
  behind a profile; an empty `TAILSCALE_IP` or a missing key is an error.

On 2026-12-09, on the server:

- The image built from the lock file, and the GPU check passed inside it.
- The pipeline filled the lake in Garage in 17 s (2,222 daily partitions).
- The full check passed: feature store read, a run and an artifact
  through `http://mlflow:5000` and back (client 3.16, server 3.15.1).
- The baseline and the LSTM trained and registered; the LSTM on the GPU.
- The API came up healthy on the Tailscale address only (the same port is
  refused on the LAN address), with no GPU and no volume.
- From the Mac over the VPN: `/health` names `b3-pulse-baseline` version
  1, `/predict` returns that same version, `/model/metrics` its run, and
  an unknown ticker gets a 404. Each answer takes about 0.7 to 1.1 s.

Not checked yet: the lake in a nightly backup, a reboot, and the API
serving a registered LSTM version.

## What comes next

- Three gaps the first server run exposed (details in the build log in
  `architecture.md`): the promotion rule can be passed by a win inside the
  noise, an in-progress trading day is ingested as if it had closed, and
  returns are computed from prices that are not adjusted for dividends.
- What the API should serve, given that the LSTM ties with persistence.
- The weekly retrain as a systemd timer that skips the run when the GPU
  is busy and reports failures.
