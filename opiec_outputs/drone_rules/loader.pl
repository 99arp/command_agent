% Auto-generated loader for bridge-produced STL declarations.
load_event_description:-
    ['auxiliary/timeModel'],
    ['event_description/declarations'],
    ['event_description/query_facts'],
    ['event_description/query_rules'],
    ['event_description/rules'],
    ['event_description/hierarchy'],
    ['event_description/prob_initially'],
    ( current_predicate(assertFirstTimepoint/0) -> assertFirstTimepoint ; true ),
    ( current_predicate(assertInitialProbabilities/0) -> assertInitialProbabilities ; true ).
