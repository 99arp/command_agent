create table if not exists sample_streams (
    stream_id text primary key,
    created_at timestamptz not null default now(),
    metadata jsonb not null default '{}'::jsonb
);

create table if not exists evaluation_runs (
    run_id text primary key,
    stream_id text not null references sample_streams (stream_id),
    created_at timestamptz not null default now(),
    threshold_m double precision not null,
    window_steps integer not null,
    history_limit integer not null,
    rules_path text,
    ruleset_hash text not null,
    ruleset_yaml text not null,
    source_run_id text references evaluation_runs (run_id),
    metadata jsonb not null default '{}'::jsonb
);

create table if not exists monitor_samples (
    stream_id text not null references sample_streams (stream_id),
    sample_index bigint not null,
    timestamp_ns bigint not null,
    origin_x double precision not null,
    origin_y double precision not null,
    origin_z double precision not null,
    drone1_x double precision not null,
    drone1_y double precision not null,
    drone1_z double precision not null,
    drone2_x double precision not null,
    drone2_y double precision not null,
    drone2_z double precision not null,
    primary key (stream_id, sample_index)
);

create table if not exists rule_evaluations (
    run_id text not null references evaluation_runs (run_id),
    sample_index bigint not null,
    timestamp_ns bigint not null,
    name text not null,
    label text not null,
    threshold double precision not null,
    op text not null,
    temporal_op text not null,
    interval_start integer not null,
    interval_end integer not null,
    current_value double precision not null,
    instant_robustness double precision not null,
    window_robustness double precision not null,
    ok_now boolean not null,
    ok_window boolean not null,
    primary key (run_id, sample_index, name)
);

create table if not exists group_evaluations (
    run_id text not null references evaluation_runs (run_id),
    sample_index bigint not null,
    timestamp_ns bigint not null,
    name text not null,
    rule_count integer not null,
    window_robustness double precision not null,
    ok_now boolean not null,
    ok_window boolean not null,
    primary key (run_id, sample_index, name)
);

create table if not exists opiec_bridge_points (
    run_id text not null references evaluation_runs (run_id),
    sample_index bigint not null,
    timestamp_ns bigint not null,
    source_kind text not null,
    source_name text not null,
    source_signal text not null,
    series_id text not null,
    fluent text not null,
    arguments jsonb not null default '[]'::jsonb,
    value text not null,
    robustness double precision not null,
    probability double precision not null,
    scale double precision not null,
    midpoint double precision not null,
    epsilon double precision not null,
    primary key (run_id, sample_index, series_id)
);

create table if not exists opiec_interval_facts (
    run_id text not null references evaluation_runs (run_id),
    source_kind text not null,
    source_name text not null,
    source_signal text not null,
    series_id text not null,
    fluent text not null,
    arguments jsonb not null default '[]'::jsonb,
    value text not null,
    interval_start_sample_index bigint not null,
    interval_end_sample_index_exclusive bigint not null,
    probability double precision not null,
    is_open boolean not null,
    created_sample_index bigint not null,
    created_timestamp_ns bigint not null,
    updated_sample_index bigint not null,
    updated_timestamp_ns bigint not null,
    primary key (run_id, series_id, interval_start_sample_index)
);

create table if not exists nemo_facts (
    fact_id text primary key,
    source_table text not null,
    predicate text not null,
    arguments jsonb not null default '[]'::jsonb,
    fact_text text not null,
    stream_id text references sample_streams (stream_id),
    run_id text references evaluation_runs (run_id),
    sample_index bigint,
    timestamp_ns bigint,
    sort_group integer not null default 0
);

create index if not exists idx_monitor_samples_stream_timestamp
    on monitor_samples (stream_id, timestamp_ns desc);

create index if not exists idx_rule_evals_run_name_timestamp
    on rule_evaluations (run_id, name, timestamp_ns desc);

create index if not exists idx_rule_evals_run_name_step
    on rule_evaluations (run_id, name, sample_index desc);

create index if not exists idx_group_evals_run_name_timestamp
    on group_evaluations (run_id, name, timestamp_ns desc);

create index if not exists idx_group_evals_run_name_step
    on group_evaluations (run_id, name, sample_index desc);

create index if not exists idx_opiec_bridge_run_series_step
    on opiec_bridge_points (run_id, series_id, sample_index desc);

create index if not exists idx_opiec_bridge_run_source_step
    on opiec_bridge_points (run_id, source_name, sample_index desc);

create index if not exists idx_opiec_interval_facts_run_series_start
    on opiec_interval_facts (run_id, series_id, interval_start_sample_index asc);

create index if not exists idx_opiec_interval_facts_run_source_start
    on opiec_interval_facts (run_id, source_name, interval_start_sample_index asc);

create index if not exists idx_opiec_interval_facts_run_series_open
    on opiec_interval_facts (run_id, series_id, is_open);

create index if not exists idx_nemo_facts_run_sample
    on nemo_facts (run_id, sample_index asc, sort_group asc);

create index if not exists idx_nemo_facts_stream_sample
    on nemo_facts (stream_id, sample_index asc, sort_group asc);
