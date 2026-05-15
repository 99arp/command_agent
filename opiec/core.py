from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator, Sequence

from .support import ResolverSpec, SupportSetItem, duration_likelihood, smallest_ranges

ScoredInterval = tuple[tuple[int, int], float]


def _generate_batches(
    probabilities: Sequence[float],
    batch_size: int,
) -> Iterator[list[float]]:
    for index in range(0, len(probabilities), batch_size):
        yield list(probabilities[index : index + batch_size])


def _merge_interval(
    intervals: list[ScoredInterval],
    start: int,
    end: int,
    probability: float,
) -> list[ScoredInterval]:
    filtered = [
        item
        for item in intervals
        if not (item[0][0] >= start and item[0][1] <= end)
    ]

    meeting_index = next(
        (
            index
            for index, ((_, existing_end), _) in enumerate(filtered)
            if existing_end == start
        ),
        None,
    )
    if meeting_index is None:
        filtered.append(((start, end), probability))
        return sorted(filtered, key=lambda item: item[0])

    (existing_start, existing_end), existing_probability = filtered.pop(meeting_index)
    merged_probability = (
        (existing_end - existing_start) * existing_probability
        + (end - start) * probability
    ) / (end - existing_start)
    filtered.append(((existing_start, end), merged_probability))
    return sorted(filtered, key=lambda item: item[0])


def _interval_probability(prefix_before_start: float, prefix_end: float, size: int, threshold: float) -> float:
    return (prefix_end - prefix_before_start) / size + threshold


def opiec_batch(
    probabilities: Sequence[float],
    threshold: float,
    start_timestamp: int = 0,
    ignore_value: float = sys.maxsize,
    support_set: list[SupportSetItem] | None = None,
    previous_prefix: float = 0.0,
    working_memory_size: int = sys.maxsize,
    resolver: ResolverSpec | None = None,
    verbose: bool = False,
) -> tuple[list[tuple[tuple[int, int], float]], list[SupportSetItem], float, float, int]:
    result: list[tuple[tuple[int, int], float]] = []
    input_size = len(probabilities)
    if input_size == 0:
        return result, support_set or [], previous_prefix, ignore_value, start_timestamp

    if verbose:
        print(f"Batch input: {list(probabilities)}")

    end_timestamp = start_timestamp + (input_size - 1)
    if not support_set:
        support_set = []

    prefix = [0.0] * input_size
    dp = [0.0] * input_size
    shifted_probabilities = [value - threshold for value in probabilities]

    prefix[0] = previous_prefix + shifted_probabilities[0]
    for index in range(1, input_size):
        prefix[index] = prefix[index - 1] + shifted_probabilities[index]

    dp[-1] = prefix[-1]
    for index in range(input_size - 2, -1, -1):
        dp[index] = max(dp[index + 1], prefix[index])

    if verbose:
        print(f"\tSupport Set: {support_set}")

    def add_interval_from_support_set(item: SupportSetItem, local_end: int) -> None:
        result.append(
            (
                (item[0], local_end + start_timestamp),
                _interval_probability(
                    item[1],
                    prefix[local_end],
                    local_end + start_timestamp - item[0] + 1,
                    threshold,
                ),
            )
        )

    def add_interval_from_batch(start: int, end: int) -> None:
        if start - 1 >= start_timestamp:
            prefix_before_start = prefix[start - 1 - start_timestamp]
        else:
            prefix_before_start = previous_prefix
        result.append(
            (
                (start, end),
                _interval_probability(
                    prefix_before_start,
                    prefix[end - start_timestamp],
                    end - start + 1,
                    threshold,
                ),
            )
        )

    support_index = 0
    support_length = len(support_set)
    start = start_timestamp
    end = start_timestamp
    has_interval = False

    while start <= end_timestamp and end <= end_timestamp:
        if support_index <= support_length - 1:
            dp_range = round(dp[end - start_timestamp], 6) - round(
                support_set[support_index][1], 6
            )
            if round(dp_range, 6) >= 0:
                has_interval = True
                end += 1
            else:
                if has_interval:
                    add_interval_from_support_set(
                        support_set[support_index],
                        end - 1 - start_timestamp,
                    )
                has_interval = False
                support_index += 1
        else:
            if start == start_timestamp:
                dp_range = round(dp[end - start_timestamp], 6) - round(
                    previous_prefix, 6
                )
            else:
                dp_range = round(dp[end - start_timestamp], 6) - round(
                    prefix[start - 1 - start_timestamp],
                    6,
                )
            if round(dp_range, 6) >= 0:
                has_interval = True
                end += 1
            else:
                if start < end and has_interval:
                    add_interval_from_batch(start, end - 1)
                has_interval = False
                start += 1

    if has_interval and support_index < len(support_set):
        add_interval_from_support_set(
            support_set[support_index],
            end - 1 - start_timestamp,
        )
    elif has_interval:
        add_interval_from_batch(start, end - 1)

    if verbose:
        print(f"\tNew PMIs: {result}")

    if working_memory_size > 0:
        new_entries: list[SupportSetItem] = []
        for index in range(input_size):
            if index == 0:
                score = (start_timestamp, previous_prefix)
            else:
                score = (start_timestamp + index, prefix[index - 1])
            if round(score[1], 6) < round(ignore_value, 6):
                if len(support_set) < working_memory_size:
                    support_set.append(score)
                elif resolver is None:
                    del support_set[0]
                    support_set.append(score)
                else:
                    new_entries.append(score)
                ignore_value = score[1]
        if new_entries:
            if verbose:
                print(f"\tNew support set entries: {new_entries}")
            if resolver[0] is smallest_ranges:
                support_set = resolver[0](support_set, new_entries, verbose=verbose)
            elif resolver[0] is duration_likelihood:
                support_set = resolver[0](
                    support_set,
                    new_entries,
                    resolver[1],
                    prefix[-1],
                    threshold,
                    end_timestamp,
                    verbose=verbose,
                )
            else:
                support_set = resolver[0](support_set, new_entries, verbose=verbose)
            if verbose:
                print(f"\tNew support set: {support_set}")

    previous_prefix = prefix[-1]
    return result, support_set, previous_prefix, ignore_value, end_timestamp


def run_batches(
    probabilities: Sequence[float] | Iterable[float],
    threshold: float,
    batch_size: int = 1,
    start_timestamp: int = 0,
    working_memory_size: int = sys.maxsize,
    resolver: ResolverSpec | None = None,
    verbose: bool = False,
) -> list[ScoredInterval]:
    values = list(probabilities)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if start_timestamp < 0:
        raise ValueError("start_timestamp must be non-negative")

    previous_prefix = 0.0
    support_set: list[SupportSetItem] | None = None
    intervals: list[ScoredInterval] = []
    ignore_value = float(sys.maxsize)
    end_timestamp = start_timestamp - 1

    for batch in _generate_batches(values, batch_size):
        batch_intervals, support_set, previous_prefix, ignore_value, end_timestamp = (
            opiec_batch(
                batch,
                threshold=threshold,
                start_timestamp=end_timestamp + 1,
                ignore_value=ignore_value,
                support_set=support_set,
                previous_prefix=previous_prefix,
                working_memory_size=working_memory_size,
                resolver=resolver,
                verbose=verbose,
            )
        )
        if verbose:
            print(f"Intervals of batch: {batch_intervals}")
        for (start, inclusive_end), probability in batch_intervals:
            intervals = _merge_interval(
                intervals,
                start,
                inclusive_end + 1,
                probability,
            )

    return intervals
