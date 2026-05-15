% Auto-generated query predicates for bridge-produced STL sources.

satisfied_at(Source, T):-
    bridge_point(Source, T, _Timestamp, _Kind, _Signal, _SeriesId, _Fluent, _Arguments, _Value, Robustness, _Probability),
    Robustness > 0.

violated_at(Source, T):-
    bridge_point(Source, T, _Timestamp, _Kind, _Signal, _SeriesId, _Fluent, _Arguments, _Value, Robustness, _Probability),
    Robustness =< 0.

group_failure_cause(Group, T, Rule):-
    violated_at(Group, T),
    source_member(Group, Rule),
    violated_at(Rule, T).

threshold_failure(Source, T, CurrentValue, Threshold, Op):-
    bridge_metric(Source, T, CurrentValue, Threshold, Op),
    violated_at(Source, T).

satisfied_interval(Source, Start, End):-
    credible_interval(Source, Start, End, _Probability).
