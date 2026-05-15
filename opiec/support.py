from __future__ import annotations

import math
import random
import sys
from collections.abc import Iterable
from typing import Callable

SupportSetItem = tuple[int, float]
ResolverSpec = tuple[Callable[..., list[SupportSetItem]], object | None]


def smallest_ranges(
    support_set: list[SupportSetItem],
    new_entries: list[SupportSetItem],
    verbose: bool = False,
) -> list[SupportSetItem]:
    m = len(support_set)
    k = len(new_entries)
    candidates = support_set + new_entries

    if verbose:
        print(f"\tS: {candidates}")

    def find_longest_range(items: list[tuple[int, float, float]]) -> tuple[int, float]:
        max_size = -sys.maxsize
        max_index = -1
        for index, (_, _, size) in enumerate(items):
            if size > max_size:
                max_size = size
                max_index = index
        return max_index, max_size

    selected: list[tuple[int, float, float]] = []
    longest = (-1, -1.0)
    for index in range(m + k):
        if index == 0:
            score_range_size = sys.maxsize
        else:
            score_range_size = candidates[index - 1][1] - candidates[index][1]
        if index < k:
            selected.append(
                (candidates[index][0], candidates[index][1], score_range_size)
            )
            if index == k - 1:
                longest = find_longest_range(selected)
        elif score_range_size < longest[1]:
            selected.pop(longest[0])
            selected.append(
                (candidates[index][0], candidates[index][1], score_range_size)
            )
            longest = find_longest_range(selected)

    remaining = list(candidates)
    for timestamp, prefix_score, _ in selected:
        remaining.remove((timestamp, prefix_score))
    return remaining


def duration_likelihood(
    support_set: list[SupportSetItem],
    new_entries: list[SupportSetItem],
    durations: list[tuple[float, float]],
    prefix: float,
    threshold: float,
    now: int,
    verbose: bool = False,
) -> list[SupportSetItem]:
    m = len(support_set)
    k = len(new_entries)
    candidates = support_set + new_entries

    if verbose:
        print(f"S: {candidates}")
        print(f"Durations: {durations}")

    if len(durations) > m:
        raise ValueError("Duration bins exceed current support set size.")
    if len(durations) < m:
        adjusted = list(durations)
        while len(adjusted) < m:
            adjusted.extend(adjusted)
            if not adjusted:
                break
        durations = adjusted[:m]
        if verbose:
            print(f"Durations compromised: {durations}")
    if len(durations) != m:
        raise ValueError("Duration bins must match current support set size.")

    support_index = 0
    duration_index = len(durations) - 1
    to_delete: list[SupportSetItem] = []

    while duration_index >= 0 and support_index - ((m - 1) - duration_index) < k:
        item = candidates[support_index]
        duration_window = durations[duration_index]
        score = item[1]
        elapsed_time = now - item[0]
        duration_offset_min = duration_window[0] - elapsed_time
        duration_offset_max = duration_window[1] - elapsed_time
        predicted_end = (duration_offset_min + duration_offset_max) // 2 + now - 1

        if verbose:
            print(f"\tTime={now}")
            print(f"\tPrefix={prefix}")
            print(f"\tElem={item}")
            print(f"\tDurations={duration_window}")
            print(f"\tpredictedEnd={predicted_end}")

        remaining_time = predicted_end - now
        if verbose:
            print(f"\tremainingTime={remaining_time}")

        if remaining_time > 0:
            probability_limit = (score - prefix) / remaining_time + threshold
            if verbose:
                print(f"\tprobLimit={probability_limit}")
            if probability_limit <= 1 and support_index - (m - duration_index) < k:
                if verbose:
                    print("\tForecast Found!")
                duration_index -= 1
            else:
                if verbose:
                    print("\tRemove elem found!")
                to_delete.append(item)
        else:
            if verbose:
                print("\tRemove elem found!")
            to_delete.append(item)
        support_index += 1

    while support_index < m + k and support_index - ((m - 1) - duration_index) < k:
        if verbose:
            print("Deleting Rest")
            print(f"\tTodelete elem: {candidates[support_index]}")
        to_delete.append(candidates[support_index])
        support_index += 1

    remaining = list(candidates)
    for item in to_delete:
        remaining.remove(item)
    return remaining


def fix_durations(
    event_durations: Iterable[float],
    working_memory_size: int,
) -> list[tuple[float, float]]:
    durations = sorted(float(duration) for duration in event_durations)
    if not durations:
        raise ValueError("Predictive mode requires at least one duration value.")
    if working_memory_size <= 0:
        raise ValueError("Predictive mode requires a positive memory size.")

    if len(durations) <= working_memory_size:
        return [(duration, duration) for duration in durations]

    chunk_size = math.ceil(len(durations) / working_memory_size)
    bins: list[tuple[float, float]] = []
    previous_end = float("-inf")
    for start_index in range(0, len(durations), chunk_size):
        end_index = min(start_index + chunk_size - 1, len(durations) - 1)
        start = durations[start_index]
        end = durations[end_index]
        if start <= previous_end:
            start = previous_end
        bins.append((start, end))
        previous_end = end
    return bins


def random_resolver(
    support_set: list[SupportSetItem],
    new_entries: list[SupportSetItem],
    verbose: bool = False,
) -> list[SupportSetItem]:
    m = len(support_set)
    candidates = support_set + new_entries
    result = random.sample(candidates, m)
    if verbose:
        print(f"\tRandom selection to keep: {result}")
    return result


def no_resolver(
    support_set: list[SupportSetItem],
    new_entries: list[SupportSetItem],
) -> list[SupportSetItem]:
    del new_entries
    return support_set


def parse_durations_argument(raw_durations: str) -> list[float]:
    stripped = raw_durations.strip()
    if stripped in {"", "[]"}:
        return []
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    return [float(value.strip()) for value in stripped.split(",") if value.strip()]


def build_resolver(
    strategy: str,
    raw_durations: str,
    working_memory_size: int,
) -> ResolverSpec:
    if strategy == "unbiased":
        return smallest_ranges, None
    if strategy == "predictive":
        durations = parse_durations_argument(raw_durations)
        duration_bins = fix_durations(durations, working_memory_size)
        return duration_likelihood, duration_bins
    raise ValueError(f"Unsupported support-set strategy: {strategy}")
