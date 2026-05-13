# AGENTS

This repository is currently a small flat Python workspace, not a packaged library. The core runtime is split across three files:

- `stl_monitor.py`: pure STL monitor logic, in-memory history, optional persistence hooks, and replay support.
- `stl_persistence.py`: async persistence layer plus the Postgres backend and query helpers.
- `ros_monitor.py`: ROS2 adapter that owns parameters, subscriptions, the sampling timer, and lifecycle.

## Runtime Model

At a high level:

1. `ros_monitor.STLCGDistanceMonitor` subscribes to three pose topics.
2. A timer calls `sample_and_monitor()` at `sample_rate_hz`.
3. `STLDistanceMonitor.add_sample()` appends the latest `origin`, `drone1`, and `drone2` pose vectors into a rolling trace buffer.
4. Once `window_steps` samples are available, the monitor evaluates all compiled STL rules and grouped formulas.
5. Results are kept in bounded in-memory deques for fast local access.
6. If persistence is enabled, raw samples and evaluations are also enqueued to the async Postgres writer.

The hot path is the ROS timer callback. Do not add synchronous database I/O, heavy filesystem work, or long blocking operations there.

## STL Monitor

`stl_monitor.py` owns the domain model:

- `RuleEvaluation` and `GroupEvaluation`: live evaluation results for the current window.
- `RuleBeliefSnapshot` and `GroupBeliefSnapshot`: stored history view.
- `CompiledRule`: rule metadata plus compiled predicate/formula functions.
- `STLDistanceMonitor`: the main monitor.

Important behavior:

- Rules are loaded from `stl_rules.yaml`.
- `sample_index` is the discrete timestep counter.
- `timestamp_ns` is the external wall-clock or ROS timestamp used for time-based queries.
- The in-memory history is bounded by `history_limit`.
- The rolling trace buffer is bounded by `window_steps`.

The monitor now supports both query styles:

- Time-based: `get_belief_at(...)`, `get_belief_series(...)`
- Step-based: `get_belief_at_step(...)`, `get_belief_series_by_step(...)`

If persistence is enabled, those queries flush pending async writes first and then read from the backend.

## Persistence Model

`stl_persistence.py` separates raw samples from evaluation runs.

The key idea is:

- A `stream_id` identifies one raw sample stream.
- A `run_id` identifies one evaluation pass over that stream with a particular ruleset/configuration.

This separation is required for safe batch rewrites. If rules change, do not overwrite old rule truth rows. Reuse the same `stream_id` and create a new `run_id`.

Persisted record types:

- `PersistedSample`: raw positions for `origin`, `drone1`, `drone2`
- `PersistedRuleBelief`: per-rule truth and robustness at one timestep
- `PersistedGroupBelief`: per-group truth and robustness at one timestep
- `EvaluationRunRecord`: ruleset snapshot, rules hash, thresholds, and replay metadata

The async writer is `AsyncMonitorPersistence`:

- Callers enqueue rows with `record_sample()` and `record_evaluations()`.
- A background thread flushes rows in batches by count or time.
- `flush()` forces all pending rows to be written before querying.

Do not bypass the async layer from live ROS code.

## Postgres Schema

The schema lives in `sql/stl_monitor_postgres.sql`.

Main tables:

- `sample_streams`
- `evaluation_runs`
- `monitor_samples`
- `rule_evaluations`
- `group_evaluations`

Indexes are designed for:

- latest belief lookup by `run_id + name`
- timestep lookup by `sample_index`
- time lookup by `timestamp_ns`

This schema works on plain Postgres. TimescaleDB is optional and is not required by the current code.

## Replay / Batch Rewrite

Batch rewrite means re-evaluating stored raw samples under a different ruleset or monitor configuration without touching the live sampling path.

Use `STLDistanceMonitor.reprocess_stream(...)` for that:

- it creates a new monitor instance
- it reuses an existing `stream_id`
- it disables re-persisting raw samples
- it writes a fresh `run_id` worth of `rule_evaluations` and `group_evaluations`

Expected pattern:

1. Persist raw samples during live operation.
2. Keep the live node simple and append-only.
3. Replay later with a new `run_id` when rules change.

## ROS Parameters

`ros_monitor.py` adds the following persistence-related parameters:

- `persist_to_postgres`
- `postgres_dsn`
- `postgres_batch_size`
- `postgres_flush_interval_sec`

When Postgres is enabled:

- the schema is created automatically by the backend
- the node logs `stream_id` and `run_id` on startup
- the timer callback still only enqueues writes

## Query Semantics

There are two query axes and they are not interchangeable:

- `sample_index`: use this for discrete timestep questions like “what was true at step 173?”
- `timestamp_ns`: use this for wall-clock questions like “what was true at time T?”

Keep storing both. Do not collapse the model down to only one of them.

## Modification Rules

If you change this code, preserve these invariants:

- Live ROS sampling must remain non-blocking with respect to database writes.
- Raw samples and evaluation results must remain separate.
- A ruleset change should produce a new `run_id`, not mutate old rows.
- `stream_id` must remain stable across replay runs for the same raw sample stream.
- Query helpers must continue to support both timestep and timestamp access.

## Local Verification

Current low-cost checks:

```bash
python3 -m py_compile stl_persistence.py stl_monitor.py ros_monitor.py tests/test_stl_persistence.py
.venv/bin/python -m unittest -v tests.test_stl_persistence
```

Optional dependency for Postgres:

```bash
pip install -r requirements-postgres.txt
```

`psycopg` is intentionally optional so the code can still run without Postgres installed.
