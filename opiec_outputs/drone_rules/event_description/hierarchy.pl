% Human-authored oPIEC package file.

% dependency(First, Second) means:
%   compute First before Second.

% ============================================================
% Distance group dependencies
% ============================================================

dependency(rule_origin_to_drone1, group_distance).
dependency(rule_origin_to_drone2, group_distance).
dependency(rule_drone1_to_drone2, group_distance).


% ============================================================
% Height group dependencies
% ============================================================

dependency(rule_drone1_height_min, group_height).
dependency(rule_drone1_height_max, group_height).
dependency(rule_drone1_height_max_50, group_height).

dependency(rule_drone2_height_min, group_height).
dependency(rule_drone2_height_max, group_height).
dependency(rule_drone2_height_max_50, group_height).