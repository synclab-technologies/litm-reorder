"""Lost-in-the-Middle sandwich reordering.

Reference: Liu, N., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M.,
Petroni, F., & Liang, P. (2023). *Lost in the Middle: How Language Models
Use Long Contexts*. arXiv:2307.03172.

LLMs extract information better from the **beginning** and **end** of their
context window. The middle (~positions 40-60 %) is an attention dead zone.
Sandwich reordering places the most relevant items at the edges and pushes
the least relevant ones to the centre.

Given N items sorted by descending relevance [0 .. N-1]:

    Position:  [0]  [1]  [2]  …  [m]   [m+1]  …  [N-2] [N-1]
    Rank:       0    2    4   …  N-2    N-1    …    3     1

    Start: even ranks  (0, 2, 4, …)  → best, 3rd, 5th …
    End:   odd ranks   (1, 3, 5, …) reversed → 2nd, 4th, 6th …
    Middle: the weakest from both groups meet in the centre
"""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def sandwich_reorder(items: list[T]) -> list[T]:
    """Reorder *items* in sandwich pattern (best at edges, worst in middle).

    Parameters
    ----------
    items:
        Items **pre-sorted by descending relevance** (best first).

    Returns
    -------
    list
        Same items reordered so the most relevant sit at the start and end
        of the list, with the least relevant in the centre.

    Example
    -------
    ::

        >>> sandwich_reorder(["best", "2nd", "3rd", "4th", "5th"])
        ['best', '3rd', '5th', '4th', '2nd']
    """
    n = len(items)
    if n <= 2:
        return list(items)

    result: list[T | None] = [None] * n
    left = 0
    right = n - 1

    for i, item in enumerate(items):
        if i % 2 == 0:
            result[left] = item
            left += 1
        else:
            result[right] = item
            right -= 1

    return result  # type: ignore[return-value]
