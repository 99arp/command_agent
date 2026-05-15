# STL-to-oPIEC bridge

This package isolates the STL-to-oPIEC integration layer from the rest of the
oPIEC runtime. The bridge stops at the probabilistic fluent-series boundary:
STL still owns rule and group evaluation, and oPIEC still owns interval
construction and credible-interval selection.

## Module layout

- `models.py`: lightweight bridge types and protocols used to accept STL monitor
  results without importing the STL package directly.
- `conversion.py`: conversion helpers that map STL robustness values into
  probabilistic fluent points and batch-oriented oPIEC input series.
- `online.py`: incremental bridge that feeds dense probabilities into
  `opiec_batch(...)` and maintains credible intervals online.

## How bridging works

1. STL produces rule and group evaluations at a discrete `sample_index`.
2. The bridge chooses the rule signal to expose (`instant_robustness` or
   `window_robustness`) and always uses `window_robustness` for groups.
3. Each robustness value is converted to a probability with
   `probability_from_robustness(...)`, a bounded logistic transform with
   configurable `scale`, `midpoint`, and `epsilon`.
4. The converted value becomes a `ProbabilisticPoint` whose fluent is normalized
   into a Prob-EC/oPIEC-friendly atom:
   - rules become `rule_<rule_name>(<stream_id>)=true`
   - groups become `group_<group_name>(<stream_id>)=true`
5. Those points can then be consumed in one of two ways:
   - `run_opiec_points(...)` groups them into `SeriesPoint` lists and hands the
     data to `run_opiec_series(...)` for offline or replay-style processing.
   - `OnlineOpiecBridge` accepts points incrementally, fills any skipped
     timesteps by repeating the last probability, sends dense batches through
     `opiec_batch(...)`, and merges adjacent intervals across batch boundaries.
6. Credible intervals are always selected at the end with
   `select_credible_intervals(...)`.

## Practical boundary

The bridge is intentionally narrow:

- it does **not** reimplement STL semantics
- it does **not** route STL data through the Prob-EC CLI layer
- it does preserve STL's `sample_index` timeline so interval output stays aligned
  with monitor steps

That boundary keeps the live STL monitor independent from the oPIEC runtime and
makes replay or batch conversion possible without changing the monitor itself.

## Live ROS integration

The live STL ROS node can now wire this bridge in directly.

At runtime the flow is:

1. `stl.ros_monitor.STLCGDistanceMonitor.sample_and_monitor()` gets a ready
   `MonitorResult` from `STLDistanceMonitor`.
2. If `bridge_to_opiec=true`, the node feeds that result into
   `stl.opiec_integration.StlOpiecIntegration`.
3. The integration wrapper uses `OnlineOpiecBridge.feed_monitor_result(...)` to
   turn the latest STL rule/group evaluations into `ProbabilisticPoint` values
   and update oPIEC credible intervals in memory.
4. Callers can then read the current bridge state from the node with:
     - `get_latest_opiec_update()`
     - `get_latest_opiec_points()`
     - `get_opiec_credible_intervals(series_id)`
     - `get_all_opiec_credible_intervals()`
5. `stl.visualizer.STLRuntimeVisualizer` now includes an oPIEC panel in the same
   live dashboard at `stl/stl_viz/stl_live.html`.
6. Before the live bridge starts, `stl.opiec_integration.prepare_opiec_package(...)`
   generates a package under `opiec_outputs/drone_rules/`:
   - `loader.pl` is generated
   - `auxiliary/timeModel.pl` is generated
   - `event_description/declarations.pl` is generated from the STL ruleset
   - `event_description/prob_initially.pl` is generated with `0` initial
     probabilities for every translated bridge fluent
   - `event_description/rules.pl` and `hierarchy.pl` are scaffolded as
     human-owned files if they do not exist yet
7. The live bridge only starts once that package validates, so placeholder
   human-owned files block startup until they are filled in.
8. If `persist_to_postgres=true` and `bridge_to_opiec=true`, the converted
   probabilistic points are also written to Postgres as an audit trail in
   `opiec_bridge_points`.

The live bridge still stays in memory on the ROS timer path. Package generation
and validation happen up front during node startup, not inside the sampling
callback.

When Postgres persistence is enabled, the bridge also saves the intermediate
conversion step for auditing. Each saved row records:

- the source STL rule or group
- the selected robustness signal (`instant` or `window`)
- the converted probability
- the resulting fluent/series identifier
- the conversion parameters (`scale`, `midpoint`, `epsilon`)

That gives you an auditable record of how STL outputs were turned into oPIEC
input points.

The live dashboard also shows the bridge-side declaration chain for each series:

`<source rule/group> -> <fluent(args)=value> -> holdsAt(<fluent(args)=value>, T)`

This is the exact chain the bridge feeds into oPIEC. It is not the bundled
Prob-EC application `event_description/` rule tree unless you explicitly route
data through that application layer.

The generated `opiec_outputs/drone_rules/event_description/declarations.pl`
artifact follows the same boundary:

- the bridge generates the translated fluent declarations only
- the bridge also generates `prob_initially.pl` with `0` defaults for those
  translated fluents
- `hierarchy.pl`, `rules.pl`, and the rest of the application event-description
  semantics remain human-authored

That means the bridge owns the declaration layer for translated STL facts,
while the domain-specific event-description hierarchy above that layer is still
a manual modeling concern.

Launch the node through the package entrypoint and pass ROS parameters in ROS
syntax, for example:

```bash
python main.py --ros-args -p bridge_to_opiec:=true
```

### ROS parameters

- `bridge_to_opiec`: enable live STL-to-oPIEC integration
- `opiec_threshold`: probability threshold used by online oPIEC
- `opiec_batch_size`: online batch size for `opiec_batch(...)`
- `opiec_working_memory_size`: support-set size bound
- `opiec_rule_signal`: `instant` or `window` rule robustness to expose
- `opiec_probability_scale`: logistic scaling applied before conversion
- `opiec_probability_midpoint`: logistic midpoint for zero-crossing tuning
- `opiec_probability_epsilon`: output clamp applied to probabilities
- `opiec_verbose`: print internal oPIEC batch details
- `opiec_output_root`: root folder where generated oPIEC packages are written
- `opiec_package_name`: package subfolder name under `opiec_outputs/`

When the main STL node entrypoint is used, `stl/stl_viz/stl_live.html` shows
both the STL semantic graph and the live oPIEC output panel.
