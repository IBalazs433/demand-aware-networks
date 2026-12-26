"""Optimal static binary search tree for successful accesses."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import inf

from .binary_search_tree import BinarySearchTree


class BinaryOptimalSearchTree(BinarySearchTree):
    """
    Construct a static BST minimizing the total number of visited nodes.

    Parameters
    ----------
    node_keys : Iterable[int]
        Distinct identifiers from 0 to n - 1, supplied in any order.
    access_seq : Iterable[int]
        Complete sequence of successful accesses. The same sequence is
        used to determine the topology and measure its search cost.

    Attributes
    ----------
    frequencies : Counter[int]
        Number of accesses to each identifier. Unused keys have count zero.
    root : BinaryNode or None
        Root of the reconstructed tree, or None for an empty set of keys.
    num_accesses : int
        Number of processed accesses.
    total_search_cost : int
        Sum of search costs over the supplied sequence.
    total_restructuring_cost : int
        Always zero because the tree is static.
    total_access_cost : int
        Equal to the total search cost.
    cumulative_search_costs : list[int]
        Running search cost after each access.
    cumulative_restructuring_costs : list[int]
        Sequence of zeros, one for each access.
    cumulative_access_costs : list[int]
        Running total access cost after each access.
    average_search_cost : float
        Average search cost per access.
    average_restructuring_cost : float
        Always zero because the tree is static.
    average_access_cost : float
        Equal to the average search cost.

    Methods
    -------
    _optimal_bst_dp(frequencies)
        Find an optimal root for each nonempty interval of sorted keys.
    _insertion_order(node_keys, roots, start, end)
        Recover the preorder insertion sequence from the root table.

    Notes
    -----
    Only access frequencies affect the topology. The dynamic programming
    phase takes O(n^3) time and O(n^2) space. The cost counters exclude
    both this phase and tree construction.
    """

    def __init__(self, node_keys: Iterable[int], access_seq: Iterable[int]) -> None:
        """Count accesses, reconstruct the optimal tree and replay the sequence."""
        keys = sorted(node_keys)
        accesses = list(access_seq)
        self.frequencies: Counter[int] = Counter(accesses)
        frequencies = [self.frequencies[key] for key in keys]
        roots = self._optimal_bst_dp(frequencies)
        insertion_order = self._insertion_order(keys, roots, 0, len(keys) - 1)
        super().__init__(
            node_keys=insertion_order,
            access_seq=accesses,
            insertion_strategy="fixed",
        )

    @staticmethod
    def _optimal_bst_dp(frequencies: list[int]) -> list[list[int]]:
        """
        Compute an optimal root index for each inclusive interval.

        Parameters
        ----------
        frequencies : list[int]
            Access counts in increasing key order, including zero counts.

        Returns
        -------
        list[list[int]]
            Entry roots[i][j] stores the index of the selected root for
            positions i through j. Only entries with i <= j are used.

        Notes
        -----
        For each candidate root, add the optimal costs of its left and
        right intervals to the interval weight. This weight accounts for
        one visit to the root per access. Empty intervals cost zero.
        Equal costs are resolved in favor of the smallest root index.
        """
        n = len(frequencies)
        prefix_sums = [0] * (n + 1)
        for i, frequency in enumerate(frequencies):
            prefix_sums[i + 1] = prefix_sums[i] + frequency

        costs = [[0] * n for _ in range(n)]
        roots = [[0] * n for _ in range(n)]
        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                weight = prefix_sums[j + 1] - prefix_sums[i]
                best_cost = inf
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
        Recover the selected tree's preorder traversal using a stack.

        Parameters
        ----------
        node_keys : list[int]
            Identifiers in increasing order.
        roots : list[list[int]]
            Root indices returned by _optimal_bst_dp.
        start : int
            First index of the interval, inclusive.
        end : int
            Last index of the interval, inclusive.

        Returns
        -------
        list[int]
            Keys in root, left subtree, right subtree order. Inserting
            them into an empty BST reproduces the selected topology.
            An empty interval returns an empty list.
        """
        insertion_order: list[int] = []
        stack = [(start, end)]
        while stack:
            i, j = stack.pop()
            if i > j:
                continue
            r = roots[i][j]
            insertion_order.append(node_keys[r])
            stack.append((r + 1, j))
            stack.append((i, r - 1))
        return insertion_order
