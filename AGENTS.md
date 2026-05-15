# AGENTS

This repository is currently a small flat Python workspace, not a packaged library. The core runtime is split across five files:

- `stl_monitor.py`: pure STL monitor logic, in-memory history, optional persistence hooks, and replay support.
- `stl_persistence.py`: async persistence layer plus the Postgres backend and query helpers.
- `event_extractor.py`: deterministic event extraction from samples and STL truth transitions.
- `graphiti_adapter.py`: optional Graphiti integration for temporal knowledge-graph ingestion.
- `ros_monitor.py`: ROS2 adapter that owns parameters, subscriptions, the sampling timer, and lifecycle.

## Runtime Model

At a high level:

1. `ros_monitor.STLCGDistanceMonitor` subscribes to three pose topics.
2. A timer calls `sample_and_monitor()` at `sample_rate_hz`.
3. `STLDistanceMonitor.add_sample()` appends the latest `origin`, `drone1`, and `drone2` pose vectors into a rolling trace buffer.
4. Once `window_steps` samples are available, the monitor evaluates all compiled STL rules and grouped formulas.
5. Results are kept in bounded in-memory deques for fast local access.
6. If persistence is enabled, raw samples and evaluations are also enqueued to the async Postgres writer.
7. If Graphiti sync is enabled, deterministic movement and rule-transition events are also enqueued to the async knowledge-graph writer.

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

## Event Layer

`event_extractor.py` sits between the raw monitor output and the knowledge-graph layer.

It is intentionally deterministic. It does not ask an LLM to decide whether a drone moved or whether a rule changed truth state.

Current event types:

- `position_change`
- `movement_started`
- `movement_stopped`
- `rule_ok_now_became_true`
- `rule_ok_now_became_false`
- `rule_ok_window_became_true`
- `rule_ok_window_became_false`
- `group_ok_now_became_true`
- `group_ok_now_became_false`
- `group_ok_window_became_true`
- `group_ok_window_became_false`

Design rules:

- Raw samples stay in Postgres.
- Derived events are compact summaries over those samples.
- Graphiti should ingest event episodes, not one episode per raw sample.

The event extractor currently uses configurable movement heuristics:

- `position_change_epsilon_m`
- `motion_start_speed_mps`
- `motion_stop_speed_mps`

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

Postgres remains the exact source of truth for numeric and timestep-level questions.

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

If you also want to rebuild the knowledge graph from stored data, use the replay path rather than trying to reconstruct Graphiti state from ad hoc SQL queries. The replay monitor emits the same derived event stream as the live monitor.

## Graphiti Layer

`graphiti_adapter.py` is an optional sidecar integration. It does not replace Postgres.

Responsibilities:

- register a monitor run and its ruleset as a Graphiti episode
- ingest deterministic STL/movement events as Graphiti JSON episodes
- provide a backfill helper that replays a stored sample stream into Graphiti

Current ontology scaffold:

- Entity types: `Drone`, `Rule`, `RuleGroup`, `MonitorRun`, `PositionChange`, `MotionState`, `RuleTransition`, `GroupTransition`
- Edge types: `PositionObservation`, `StateTransitionEdge`, `ConfiguresRule`

Operational rules:

- Keep Graphiti optional. The monitor must still run without `graphiti-core`.
- Do not block the ROS timer callback on Graphiti ingestion.
- Do not treat Graphiti as the authoritative numeric store.
- Use Graphiti for semantic and temporal event retrieval, not raw telemetry storage.

## ROS Parameters

`ros_monitor.py` adds the following persistence-related parameters:

- `persist_to_postgres`
- `postgres_dsn`
- `postgres_batch_size`
- `postgres_flush_interval_sec`

It also adds the following Graphiti/event parameters:

- `sync_to_graphiti`
- `graphiti_uri`
- `graphiti_user`
- `graphiti_password`
- `graphiti_group_id`
- `graphiti_build_indices`
- `graphiti_batch_size`
- `graphiti_flush_interval_sec`
- `position_change_epsilon_m`
- `motion_start_speed_mps`
- `motion_stop_speed_mps`

When Postgres is enabled:

- the schema is created automatically by the backend
- the node logs `stream_id` and `run_id` on startup
- the timer callback still only enqueues writes

When Graphiti sync is enabled:

- the node still does not perform synchronous graph writes in the timer callback
- the Graphiti writer runs as a background worker
- ruleset registration and derived event ingestion happen out of band

## Query Semantics

There are two query axes and they are not interchangeable:

- `sample_index`: use this for discrete timestep questions like “what was true at step 173?”
- `timestamp_ns`: use this for wall-clock questions like “what was true at time T?”

Keep storing both. Do not collapse the model down to only one of them.

## Modification Rules

If you change this code, preserve these invariants:

- Live ROS sampling must remain non-blocking with respect to database writes.
- Live ROS sampling must remain non-blocking with respect to knowledge-graph writes.
- Raw samples and evaluation results must remain separate.
- Raw samples and derived events must remain separate.
- A ruleset change should produce a new `run_id`, not mutate old rows.
- `stream_id` must remain stable across replay runs for the same raw sample stream.
- Query helpers must continue to support both timestep and timestamp access.
- Deterministic event extraction must remain reproducible between live runs and replay runs.

## Local Verification

Current low-cost checks:

```bash
python3 -m py_compile event_extractor.py graphiti_adapter.py stl_persistence.py stl_monitor.py ros_monitor.py tests/test_event_extractor.py tests/test_graphiti_adapter.py tests/test_stl_persistence.py
.venv/bin/python -m unittest -v tests.test_event_extractor tests.test_graphiti_adapter tests.test_stl_persistence
```

Optional dependency for Postgres:

```bash
pip install -r requirements-postgres.txt
```

`psycopg` is intentionally optional so the code can still run without Postgres installed.

Optional dependency for Graphiti:

```bash
pip install -r requirements-graphiti.txt
```

Graphiti also needs its own runtime dependencies and graph backend configuration, typically Neo4j plus the LLM/embedder credentials required by `graphiti-core`.
