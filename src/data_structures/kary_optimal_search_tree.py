"""Optimal successful searches with separate left and right forests."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from itertools import accumulate
from math import inf

from .kary_search_tree import KArySearchTree, SplitChoice, TreeChoices

DPCost = list[list[list[float]]]


class KAryOptimalSearchTree(KArySearchTree):
    """
    Minimize the total search cost over trees built from left and right
    forests.

    Parameters
    ----------
    node_keys : Iterable[int]
        Distinct identifiers from 0 to n - 1.
    access_seq : Iterable[int]
        Sequence of accesses to existing identifiers.
    k : int, default=3
        Maximum number of children per node. Must be at least two.

    Attributes
    ----------
    root : KAryNode or None
        Root of the current tree, or None for an empty tree.
    k : int
        Maximum number of children per node.
    num_accesses : int
        Number of searches, including unsuccessful searches.
    total_restructuring_cost : int
        Total rotation units, zero for static trees.
    total_access_cost : int
        Search cost plus restructuring cost, excluding construction.
    cumulative_restructuring_costs : list[int]
        Running rotation units after each access.
    cumulative_access_costs : list[int]
        Running total access costs, computed on demand.
    average_search_cost, average_restructuring_cost, average_access_cost : float
        Corresponding totals per access, or zero for an empty sequence.
    total_search_cost : int
        Total number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Running total of visited nodes after each access.

    Methods
    -------
    _optimal_kary_tree_dp(frequencies, k)
        Compute optimal trees and forests in increasing order of interval
        length.
    _forest_cost(start, end, count, k)
        Look up the cost of an interval with a specified number of roots.

    Notes
    -----
    Each child subtree lies entirely on one side of its parent identifier.
    All k positions may be used on one side. The optimum is restricted to
    this model. The dynamic programming tables require O(n^3 k) time and
    O(n^2 k) space.
    """

    def __init__(
        self, node_keys: Iterable[int], access_seq: Iterable[int], k: int = 3
    ) -> None:
        """
        Initialize the KAryOptimalSearchTree instance.
        """
        if k < 2:
            raise ValueError("k must be at least 2")
        keys = sorted(node_keys)
        accesses = list(access_seq)
        self.frequencies = Counter(accesses)
        frequencies = [self.frequencies[key] for key in keys]
        self.dp_cost, self.tree_choice, self.split_choice = (
            self._optimal_kary_tree_dp(frequencies, k)
        )
        super().__init__(
            keys, accesses, k=k, insertion_strategy="fixed",
            tree_choice=self.tree_choice, split_choice=self.split_choice,
        )

    @classmethod
    def _optimal_kary_tree_dp(
        cls, frequencies: list[int], k: int
    ) -> tuple[DPCost, TreeChoices, SplitChoice]:
        """
        Compute optimal trees and forests in increasing order of interval
        length.

        Parameters
        ----------
        frequencies : list[int]
            Access counts in increasing identifier order.
        k : int
            Maximum number of children per node. Must be at least two.

        Returns
        -------
        costs : DPCost
            Minimum search costs for each interval and forest size.
        trees : TreeChoices
            Root index and left and right forest sizes for each tree.
        splits : SplitChoice
            First split position for each forest with multiple roots.

        Notes
        -----
        For each candidate root, the right forest budget increases as the left
        count decreases. Keeping the best right cost so far takes O(k) time per
        root.
        """
        n = len(frequencies)
        prefix = list(accumulate(frequencies, initial=0))
        costs = [[[inf] * (k + 1) for _ in range(n)] for _ in range(n)]
        trees: TreeChoices = [[None] * n for _ in range(n)]
        splits: SplitChoice = [
            [[None] * (k + 1) for _ in range(n)] for _ in range(n)
        ]
        empty = [0] + [inf] * k

        for length in range(1, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                weight = prefix[j + 1] - prefix[i]
                row = costs[i][j]
                for r in range(i, j + 1):
                    left = costs[i][r - 1] if r > i else empty
                    right = costs[r + 1][j] if r < j else empty

                    # Increase the right budget while decreasing the left count.
                    # Prefer the smallest counts on ties, as in the original DP.
                    best_right = 0
                    best_for_root = inf
                    for budget in range(k + 1):
                        if right[budget] < right[best_right]:
                            best_right = budget
                        a = k - budget
                        cost = left[a] + right[best_right] + weight
                        if cost <= best_for_root and cost < row[1]:
                            best_for_root = cost
                            choice = (r, a, best_right)
                    if best_for_root < row[1]:
                        row[1] = best_for_root
                        trees[i][j] = choice

                for t in range(2, min(k, length) + 1):
                    for l in range(i, j - t + 2):
                        cost = costs[i][l][1] + costs[l + 1][j][t - 1]
                        if cost < row[t]:
                            row[t] = cost
                            splits[i][j][t] = l
        return costs, trees, splits

    @staticmethod
    def _forest_cost(
        costs: DPCost, start: int, end: int, count: int, k: int
    ) -> float:
        """
        Look up the cost of an interval with a specified number of roots.

        Parameters
        ----------
        costs : DPCost
            Table of minimum costs indexed by interval and tree count.
        start : int
            First index of the interval, inclusive.
        end : int
            Last index of the interval, inclusive.
        count : int
            Number of trees in the forest.
        k : int
            Maximum number of forest roots allowed.

        Returns
        -------
        float
            Minimum cost, or infinity for an infeasible state. An empty interval
            with zero roots costs zero.
        """
        if start > end:
            return 0 if count == 0 else inf
        return costs[start][end][count] if 1 <= count <= k else inf
