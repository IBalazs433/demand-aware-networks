"""Optimal static binary search tree implementation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import inf

from .binary_search_tree import BinarySearchTree


class BinaryOptimalSearchTree(BinarySearchTree):
    """
    Optimal static binary search tree for a given access sequence.

    The tree is constructed using dynamic programming to minimize
    the total number of nodes visited during successful searches.

    Parameters
    ----------
    node_keys : Iterable[int]
        Distinct node identifiers from 0 to n - 1.
    access_seq : Iterable[int]
        Sequence of successful accesses.

    Attributes
    ----------
    frequencies : Counter[int]
        Number of accesses to each key.

    Notes
    -----
    The dynamic programming algorithm requires O(n^3) time
    and O(n^2) space.
    """

    def __init__(
        self,
        node_keys: Iterable[int],
        access_seq: Iterable[int],
    ) -> None:
        keys = sorted(node_keys)
        accesses = list(access_seq)

        self.frequencies: Counter[int] = Counter(accesses)

        frequencies = [
            self.frequencies[key] for key in keys
        ]

        roots = self._optimal_bst_dp(frequencies)

        insertion_order = self._insertion_order(
            keys,
            roots,
            0,
            len(keys) - 1,
        )

        super().__init__(
            node_keys=insertion_order,
            access_seq=accesses,
            insertion_strategy="fixed",
        )

    @staticmethod
    def _optimal_bst_dp(
        frequencies: list[int],
    ) -> list[list[int]]:
        """
        Compute the optimal root of every nonempty key interval.

        Parameters
        ----------
        frequencies : list[int]
            Access frequencies in increasing key order.

        Returns
        -------
        list[list[int]]
            Matrix of optimal root indices.
        """
        n = len(frequencies)

        # Prefix sums for constant-time interval weights.
        prefix_sums = [0] * (n + 1)

        for i, frequency in enumerate(frequencies):
            prefix_sums[i + 1] = prefix_sums[i] + frequency

        costs = [[0] * n for _ in range(n)]
        roots = [[0] * n for _ in range(n)]

        # Process intervals in increasing order of length.
        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1

                weight = prefix_sums[j + 1] - prefix_sums[i]
                best_cost = inf

                # Consider every possible root of [i, j].
                for r in range(i, j + 1):
                    left_cost = costs[i][r - 1] if r > i else 0
                    right_cost = costs[r + 1][j] if r < j else 0

                    cost = left_cost + right_cost + weight

                    if cost < best_cost:
                        best_cost = cost
                        roots[i][j] = r

                costs[i][j] = best_cost

        return roots

    @staticmethod
    def _insertion_order(
        node_keys: list[int],
        roots: list[list[int]],
        start: int,
        end: int,
    ) -> list[int]:
        """
        Reconstruct the optimal tree using preorder traversal.

        Parameters
        ----------
        node_keys : list[int]
            Sorted node identifiers.
        roots : list[list[int]]
            Matrix of optimal root indices.
        start : int
            First index of the interval.
        end : int
            Last index of the interval.

        Returns
        -------
        list[int]
            Preorder insertion sequence.
        """
        insertion_order: list[int] = []
        stack = [(start, end)]

        while stack:
            i, j = stack.pop()

            if i > j:
                continue

            r = roots[i][j]
            insertion_order.append(node_keys[r])

            # Push the right interval first to process the left one.
            stack.append((r + 1, j))
            stack.append((i, r - 1))

        return insertion_order
