% Auto-generated query metadata for bridge-produced STL sources.
% Runtime bridge facts can be materialized separately without editing this file.

:- dynamic bridge_point/11.
:- dynamic bridge_metric/5.
:- dynamic credible_interval/4.
:- dynamic bridge_source/4.
:- dynamic source_member/2.

bridge_source('group', 'distance', 'window', 'group_distance').
source_member('distance', 'origin_to_drone1').
source_member('distance', 'origin_to_drone2').
source_member('distance', 'drone1_to_drone2').
bridge_source('group', 'height', 'window', 'group_height').
source_member('height', 'drone1_height_min').
source_member('height', 'drone1_height_max').
source_member('height', 'drone2_height_min').
source_member('height', 'drone2_height_max').
source_member('height', 'drone1_height_max_50').
source_member('height', 'drone2_height_max_50').
bridge_source('rule', 'drone1_height_max', 'instant', 'rule_drone1_height_max').
bridge_source('rule', 'drone1_height_max_50', 'instant', 'rule_drone1_height_max_50').
bridge_source('rule', 'drone1_height_min', 'instant', 'rule_drone1_height_min').
bridge_source('rule', 'drone1_to_drone2', 'instant', 'rule_drone1_to_drone2').
bridge_source('rule', 'drone2_height_max', 'instant', 'rule_drone2_height_max').
bridge_source('rule', 'drone2_height_max_50', 'instant', 'rule_drone2_height_max_50').
bridge_source('rule', 'drone2_height_min', 'instant', 'rule_drone2_height_min').
bridge_source('rule', 'origin_to_drone1', 'instant', 'rule_origin_to_drone1').
bridge_source('rule', 'origin_to_drone2', 'instant', 'rule_origin_to_drone2').
