from __future__ import annotations

ScoredInterval = tuple[tuple[int, int], float]


def compute_credibility(interval: tuple[int, int], probability: float) -> float:
    return (interval[1] - interval[0]) * probability


def select_credible_intervals(
    intervals_and_probabilities: list[ScoredInterval],
) -> list[tuple[int, int]]:
    return [
        interval
        for interval, _probability in select_scored_credible_intervals(
            intervals_and_probabilities
        )
    ]


def select_scored_credible_intervals(
    intervals_and_probabilities: list[ScoredInterval],
) -> list[ScoredInterval]:
    if not intervals_and_probabilities:
        return []

    sorted_items = sorted(intervals_and_probabilities, key=lambda item: item[0])
    current_interval, current_probability = sorted_items[0]
    current_region_end = current_interval[1]
    best_interval = current_interval
    best_probability = current_probability
    best_credibility = compute_credibility(current_interval, current_probability)
    non_overlapping: list[ScoredInterval] = []

    for interval, probability in sorted_items[1:]:
        credibility = compute_credibility(interval, probability)
        if interval[0] < current_region_end:
            current_region_end = max(current_region_end, interval[1])
            if credibility >= best_credibility:
                best_interval = interval
                best_probability = probability
                best_credibility = credibility
            continue

        non_overlapping.append((best_interval, best_probability))
        best_interval = interval
        best_probability = probability
        best_credibility = credibility
        current_region_end = interval[1]

    non_overlapping.append((best_interval, best_probability))
    return non_overlapping
