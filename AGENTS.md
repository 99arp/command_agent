# AGENTS

This repository is no longer a flat workspace. It is organized around two runtime packages:

- `stl/`: the live STL monitor, persistence layer, ROS adapter, rules, schema, and visualization assets.
- `opiec/`: the extracted oPIEC runtime, CLI, bundled Prob-EC assets, and application definitions.

There is also a root `main.py` shim that forwards to `stl.main.main()`.

## Current Repository Layout

### STL package

- `stl/monitor.py`: pure STL monitor logic, in-memory history, replay support, and rule loading.
- `stl/opiec_integration.py`: STL-to-oPIEC integration wrapper used by the ROS node, including generated oPIEC package scaffolding and validation.
- `stl/persistence.py`: async persistence layer plus the Postgres backend and query helpers.
- `stl/ros_monitor.py`: ROS2 adapter that owns parameters, subscriptions, sampling, and logging.
- `stl/visualizer.py`: Graphviz-based live STL renderer with an embedded live oPIEC output panel.
- `stl/formula.py`: STL formula implementation used by the monitor.
- `stl/utils.py`: compatibility placeholder for the vendored formula module's relative import. Do not remove casually.
- `stl_rules/drone_rules.yaml`: true YAML rule definitions loaded by the monitor.
- `stl/sql/stl_monitor_postgres.sql`: Postgres schema for persisted samples and evaluations.
- `stl/stl_viz/`: generated visualization artifacts.
- `stl/tests/test_persistence.py`: focused tests for the async persistence layer.
- `stl/tests/test_opiec_integration.py`: focused tests for the live STL-to-oPIEC integration wrapper.
- `stl/tests/test_rules_yaml.py`: focused test for the real YAML STL rules file.
- `stl/tests/test_visualizer.py`: focused tests for the combined live visualization dashboard.

### oPIEC package

- `opiec/cli.py`: modern argparse-based CLI.
- `opiec/core.py`: batch and online oPIEC interval logic.
- `opiec/support.py`: support-set maintenance strategies and resolver selection.
- `opiec/credibility.py`: overlap resolution by interval credibility.
- `opiec/io.py`: Prob-EC-compatible line parsing, series loading, splitting, and file output.
- `opiec/stl_bridge/`: STL-to-oPIEC bridge package with conversion helpers, online bridging, and focused bridge docs.
- `opiec/prob_ec/`: bundled Prob-EC Prolog runtime.
- `opiec/applications/`: bundled CAVIAR, maritime, and toy application assets.
- `opiec/tests/test_runtime.py`: focused tests for the extracted runtime.
- `opiec/tests/test_stl_bridge.py`: focused tests for the STL-to-oPIEC bridge.

## STL Runtime Model

At a high level:

1. `stl.ros_monitor.STLCGDistanceMonitor` subscribes to three pose topics.
2. A timer calls `sample_and_monitor()` at `sample_rate_hz`.
3. `stl.monitor.STLDistanceMonitor.add_sample()` appends the latest `origin`, `drone1`, and `drone2` pose vectors into a rolling trace buffer.
4. Once `window_steps` samples are available, the monitor evaluates all compiled STL rules and grouped formulas.
5. Results are kept in bounded in-memory deques for fast local access.
6. If persistence is enabled, raw samples and evaluations are enqueued to the async Postgres writer.

The hot path is the ROS timer callback. Do not add synchronous database I/O, heavy filesystem work, or long blocking operations there.

## STL Monitor

`stl/monitor.py` owns the STL domain model:

- `RuleEvaluation` and `GroupEvaluation`: live evaluation results for the current window.
- `RuleBeliefSnapshot` and `GroupBeliefSnapshot`: stored history view.
- `CompiledRule`: rule metadata plus compiled predicate/formula functions.
- `STLDistanceMonitor`: the main monitor.

Important behavior:

- Rules are loaded from `stl_rules/drone_rules.yaml`.
- `stl_rules/drone_rules.yaml` now depends on actual YAML parsing via PyYAML rather than the JSON-compatible YAML subset.
- `sample_index` is the discrete timestep counter.
- `timestamp_ns` is the external wall-clock or ROS timestamp used for time-based queries.
- The in-memory history is bounded by `history_limit`.
- The rolling trace buffer is bounded by `window_steps`.

The monitor supports both query styles:

- Time-based: `get_belief_at(...)`, `get_belief_series(...)`
- Step-based: `get_belief_at_step(...)`, `get_belief_series_by_step(...)`

If persistence is enabled, those queries flush pending async writes first and then read from the backend.

## Persistence Model

`stl/persistence.py` separates raw samples from evaluation runs.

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

The schema lives in `stl/sql/stl_monitor_postgres.sql`.

Main tables:

- `sample_streams`
- `evaluation_runs`
- `monitor_samples`
- `rule_evaluations`
- `group_evaluations`
- `opiec_bridge_points`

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

## ROS Parameters

`stl/ros_monitor.py` currently adds the following persistence-related parameters:

- `threshold_m`
- `window_sec`
- `sample_rate_hz`
- `persist_to_postgres`
- `postgres_dsn`
- `postgres_batch_size`
- `postgres_flush_interval_sec`
- `bridge_to_opiec`
- `opiec_threshold`
- `opiec_batch_size`
- `opiec_working_memory_size`
- `opiec_rule_signal`
- `opiec_probability_scale`
- `opiec_probability_midpoint`
- `opiec_probability_epsilon`
- `opiec_verbose`
- `opiec_output_root`
- `opiec_package_name`

When Postgres is enabled:

- the schema is created automatically by the backend
- the node logs `stream_id` and `run_id` on startup
- the timer callback still only enqueues writes

When STL-to-oPIEC bridging is enabled:

- ready monitor results are converted in memory on the ROS timer path
- interval state is updated through `opiec.stl_bridge.OnlineOpiecBridge`
- callers can query the latest bridge points and credible intervals from the node
- startup first generates `opiec_outputs/drone_rules/` (or the configured package name) with:
  - generated `loader.pl`
  - generated `auxiliary/timeModel.pl`
  - generated `event_description/declarations.pl`
  - generated `event_description/prob_initially.pl` with `0` defaults for all bridge fluents
  - human-authored `event_description/rules.pl`
  - human-authored `event_description/hierarchy.pl`
- placeholder human-authored files block live oPIEC startup until they are filled in
- if Postgres persistence is enabled, converted probabilistic points are also saved for audit
- the live dashboard shows the bridge-side declaration chain from STL source to `holdsAt(...)`

## Query Semantics

There are two query axes and they are not interchangeable:

- `sample_index`: use this for discrete timestep questions like “what was true at step 173?”
- `timestamp_ns`: use this for wall-clock questions like “what was true at time T?”

Keep storing both. Do not collapse the model down to only one of them.

## OPIEC Runtime Notes

The `opiec/` package is a modernized extraction of the legacy oPIEC codebase:

- It uses `argparse`, `pathlib`, and pure-Python preprocessing instead of Click, `pkg_resources`, and shell glue.
- The old command surface is preserved as `run-probec`, `run-opiec`, and `run-pipeline`.
- Runtime assets live under `opiec/applications/` and `opiec/prob_ec/`.
- Outputs are written under `opiec/results/` when the CLI runs.

Keep the clean boundary in mind:

- STL produces rule and group beliefs over timesteps.
- oPIEC consumes probabilistic fluent series in the `Pr::holdsAt(..., T)` shape or equivalent in-memory series.
- If you couple STL to oPIEC, do it at the probabilistic fluent-series boundary rather than routing STL through Prob-EC.

## Modification Rules

If you change this code, preserve these invariants:

- Live ROS sampling must remain non-blocking with respect to database writes.
- Raw samples and evaluation results must remain separate.
- A ruleset change should produce a new `run_id`, not mutate old rows.
- `stream_id` must remain stable across replay runs for the same raw sample stream.
- Query helpers must continue to support both timestep and timestamp access.
- The `stl/` and `opiec/` package layouts should remain internally coherent; prefer package-relative imports inside each package.

## Local Verification

Current low-cost STL checks:

```bash
python3 -m py_compile main.py stl/__init__.py stl/__main__.py stl/main.py stl/formula.py stl/monitor.py stl/opiec_integration.py stl/persistence.py stl/ros_monitor.py stl/utils.py stl/visualizer.py stl/tests/__init__.py stl/tests/test_formula.py stl/tests/test_opiec_audit.py stl/tests/test_opiec_integration.py stl/tests/test_persistence.py stl/tests/test_rules_yaml.py stl/tests/test_visualizer.py
python3 -m unittest -v stl.tests.test_formula stl.tests.test_opiec_audit stl.tests.test_opiec_integration stl.tests.test_persistence stl.tests.test_rules_yaml stl.tests.test_visualizer
```

Current low-cost oPIEC checks:

```bash
python3 -m py_compile opiec/__init__.py opiec/__main__.py opiec/cli.py opiec/core.py opiec/credibility.py opiec/io.py opiec/support.py opiec/stl_bridge/__init__.py opiec/stl_bridge/conversion.py opiec/stl_bridge/models.py opiec/stl_bridge/online.py opiec/tests/__init__.py opiec/tests/test_runtime.py opiec/tests/test_stl_bridge.py
python3 -m unittest -v opiec.tests.test_runtime opiec.tests.test_stl_bridge
```

Optional dependency for Postgres:

```bash
pip install -r requirements-postgres.txt
```

`psycopg` is intentionally optional so the code can still run without Postgres installed.
