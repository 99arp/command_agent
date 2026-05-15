% Human-authored oPIEC package file.

% ============================================================
% Atomic STL rule fluents
% ============================================================

holdsAt(rule_origin_to_drone1(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_origin_to_drone1), T).

holdsAt(rule_origin_to_drone2(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_origin_to_drone2), T).

holdsAt(rule_drone1_to_drone2(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone1_to_drone2), T).


holdsAt(rule_drone1_height_min(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone1_height_min), T).

holdsAt(rule_drone1_height_max(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone1_height_max), T).

holdsAt(rule_drone1_height_max_50(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone1_height_max_50), T).


holdsAt(rule_drone2_height_min(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone2_height_min), T).

holdsAt(rule_drone2_height_max(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone2_height_max), T).

holdsAt(rule_drone2_height_max_50(Stream)=true, T) :-
    happensAt(stl_sat(Stream, rule_drone2_height_max_50), T).


% ============================================================
% Group fluents
% ============================================================

% source: group:distance
% Meaning:
%   origin -> drone1 distance rule holds
%   AND origin -> drone2 distance rule holds
%   AND drone1 -> drone2 distance rule holds

holdsAt(group_distance(Stream)=true, T) :-
    holdsAt(rule_origin_to_drone1(Stream)=true, T),
    holdsAt(rule_origin_to_drone2(Stream)=true, T),
    holdsAt(rule_drone1_to_drone2(Stream)=true, T).


% source: group:height
% Meaning:
%   all drone height constraints hold

holdsAt(group_height(Stream)=true, T) :-
    holdsAt(rule_drone1_height_min(Stream)=true, T),
    holdsAt(rule_drone1_height_max(Stream)=true, T),
    holdsAt(rule_drone1_height_max_50(Stream)=true, T),
    holdsAt(rule_drone2_height_min(Stream)=true, T),
    holdsAt(rule_drone2_height_max(Stream)=true, T),
    holdsAt(rule_drone2_height_max_50(Stream)=true, T).