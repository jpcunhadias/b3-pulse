# Running on the home server

Part 3 trains on a GPU and serves from a machine that stays up: my home
server (`gagau`, reached with `ssh home`), which already runs a shared
stack of Postgres, an S3-compatible object store (Garage) and MLflow. It
is private: reachable over my VPN (Tailscale) only, and sometimes switched
off for days. Nothing here is a public URL.

**Status: deployed on 2026-12-09.** The API runs on the server and serves
version 2 of `b3-pulse-lstm`; the lake is in Garage and both models are in
the shared MLflow. That version matches persistence and does not beat it,
so the promotion rule did not promote it: its `champion` alias was set by
hand, because the alternative was the baseline, which is four times
worse (build log in `architecture.md`). The weekly timer is installed
and the lake is in the server's backup. Still open: no reboot test has
been done, and the timer has not yet fired on its own.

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
Schedule:       weekly retrain, systemd timer, Sundays 04:00 server time
Writes on the server: clone, 2 accounts, image build, compose up, timer (sudo)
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
  if it beats persistence (tomorrow = today) and the current champion on
  the same days, by more than the noise: the whole 95% interval of the
  day-by-day difference has to be on its side. The reason is written on the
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
- The backup: `ssh home 'du -sh ~/infra/backups/objects/b3-pulse'` shows
  the lake once a backup has run. Seen on 2026-12-09 after a backup run
  by hand: 61 MB, 6,663 files (2,221 days in three layers), next to the
  `mlflow` bucket that holds the models.
- Coming back after a reboot is only proven by a reboot. That takes the
  whole server down, so it is done on purpose, not as part of a deploy.

## The weekly retrain

`deploy/retrain.sh` is the job as the server runs it, by hand in tmux or
from the timer. It runs one retrain at a time, skips the run (with a push
notification) if anything is computing on the GPU, and waits for MLflow
after a boot.

```bash
bash deploy/retrain.sh                                   # by hand, in tmux
ssh -t home 'sudo bash ~/projects/b3-pulse/deploy/install-timer.sh'
ssh home 'systemctl list-timers b3-pulse-retrain.timer --no-pager'
```

- Sundays 04:00 server time (São Paulo): the market is closed, so
  Friday's session is final, and the nightly backup at midnight is long
  done. `Persistent=true`: a run missed while the server was off happens
  after the next boot.
- A skipped run is not queued. Run it later by hand.
- A finished run pushes a notification. A failed or timed-out one is
  reported by the unit's `OnFailure=`, which the installer sets when the
  server's `notify-failure@.service` exists.
- The retrain registers a new version every week. It becomes `champion`
  only under the promotion rule, so most weeks nothing changes in what
  the API serves.
- Logs: `journalctl -u b3-pulse-retrain -n 50 --no-pager`.

To remove it (the second line deletes files):

```bash
sudo systemctl disable --now b3-pulse-retrain.timer
sudo rm /etc/systemd/system/b3-pulse-retrain.service /etc/systemd/system/b3-pulse-retrain.timer
sudo systemctl daemon-reload
```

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
- The pipeline filled the lake in Garage in 17 s (2,221 daily partitions).
- The full check passed: feature store read, a run and an artifact
  through `http://mlflow:5000` and back (client 3.16, server 3.15.1).
- The baseline and the LSTM trained and registered; the LSTM on the GPU.
- The API came up healthy on the Tailscale address only (the same port is
  refused on the LAN address), with no GPU and no volume.
- From the Mac over the VPN: `/health` names `b3-pulse-baseline` version
  2, `/predict` returns that same version, `/model/metrics` its run, and
  an unknown ticker gets a 404. Each answer takes about 0.7 to 1.1 s.

Later the same day the API was switched to `b3-pulse-lstm` version 2
(trained on the GPU, loaded on the CPU): `/health`, `/predict` and
`/model/metrics` agree on it.

The timer was installed the same day and the service started once by
hand under systemd: it finished in 38 s, registered version 4, did not
promote it, and left the API on version 2. A test notification from the
server reached the phone, which is the channel a failed run reports on.

Not checked yet: a run started by the timer itself, a failed run's alert,
and a reboot.

## What comes next

- The first scheduled retrain (Sunday 2026-12-13, 04:00).
- Inputs that might carry information the price history does not: Brent,
  USD/BRL, the Ibovespa. Until something beats persistence beyond the
  noise, the served model is an honest "no change".
