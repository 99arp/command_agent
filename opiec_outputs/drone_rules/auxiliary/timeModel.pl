% Auto-generated shared time-model hook for bridge-generated packages.
% Override or extend it manually if your oPIEC application needs custom time setup.

%assertFirstTimepoint :-
%    assertz(firstTimepoint(0)).
firstTimepoint(0).
nextTimepoint(T, Tnext):-
    Tnext is T+1.
prevTimepoint(T, Tprev):-
    Tprev is T-1.
