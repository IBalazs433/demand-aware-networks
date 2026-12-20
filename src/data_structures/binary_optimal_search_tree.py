"""
Class representing a Binary Optimal Search Tree (Optimal BST).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import inf

from .binary_search_tree import BinarySearchTree


class BinaryOptimalSearchTree(BinarySearchTree):
    """
    Class representing a binary optimal search tree (Optimal BST).

    The tree is constructed to minimize the total search cost for the given
    access sequence. After initialization, all keys will be inserted and the
    access sequence will be processed.

    Parameters
    ----------
    node_keys : Iterable[int]
        The keys to insert into the Optimal BST.
    access_seq : Iterable[int]
        The sequence of keys to access after insertion.

    Attributes
    ----------
    root : BinaryNode | None
        The root node of the Optimal BST.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.
    frequencies : Counter[int]
        The frequencies of each key in the access sequence.

    Methods
    -------
    _optimal_bst_dp(frequencies)
        Compute the minimum costs and root indices for each key interval.
    _insertion_order(node_keys, roots, start, end)
        Compute the preorder insertion order for the Optimal BST.
    """

    def __init__(
        self,
        node_keys: Iterable[int],
        access_seq: Iterable[int],
    ) -> None:
        """
        Initialize the Optimal Binary Search Tree.
        """
        node_keys_list: list[int] = sorted(list(node_keys))
        access_seq_list: list[int] = list(access_seq)

        self.frequencies: Counter[int] = Counter(access_seq_list)
        frequencies: list[int] = [
            self.frequencies[key] for key in node_keys_list
        ]

        roots: list[list[int]] = self._optimal_bst_dp(frequencies)
        insertion_order: list[int] = self._insertion_order(
            node_keys_list,
            roots,
            0,
            len(node_keys_list) - 1,
        )

        super().__init__(
            insertion_order,
            access_seq_list,
            insertion_strategy="fixed",
        )

    @staticmethod
    def _optimal_bst_dp(frequencies: list[int]) -> list[list[int]]:
        """
        Compute the minimum costs and root indices for every key interval using dynamic programming.

        Parameters
        ----------
        frequencies : list of int
            The frequencies of each key in the access sequence.

        Returns
        -------
        roots : list of list of int
            The root indices for each key interval.
        """
        # Compute prefix sums of frequencies for efficient interval weight calculation.
        size = len(frequencies)
        prefix_sums = [0] * (size + 1)
        for index, frequency in enumerate(frequencies):
            prefix_sums[index + 1] = prefix_sums[index] + frequency

        # Initialize the cost and root matrices for dynamic programming.
        costs = [[0] * size for _ in range(size)]
        roots = [[0] * size for _ in range(size)]

        # Fill the cost and root matrices using dynamic programming.
        # Consider all possible roots for the current interval and choose the one with the minimum cost.
        for interval_size in range(1, size + 1):
            for start in range(size - interval_size + 1):
                end = start + interval_size - 1
                interval_weight = prefix_sums[end + 1] - prefix_sums[start]
                best_cost = inf

                for root in range(start, end + 1):
                    left_cost = costs[start][root - 1] if root > start else 0
                    right_cost = costs[root + 1][end] if root < end else 0
                    cost = left_cost + right_cost + interval_weight

                    if cost < best_cost:
                        best_cost = cost
                        roots[start][end] = root

                costs[start][end] = best_cost

        return roots

    @classmethod
    def _insertion_order(
        cls,
        node_keys: list[int],
        roots: list[list[int]],
        start: int,
        end: int,
    ) -> list[int]:
        """
        Compute the insertion order for the Optimal BST based on the root indices.

        Parameters
        ----------
        node_keys : list[int]
            The keys to be inserted into the Optimal BST.
        roots : list[list[int]]
            The root indices for each key interval.
        start : int
            The starting index of the current key interval.
        end : int
            The ending index of the current key interval.

        Returns
        -------
        insertion_order : list[int]
            The order in which keys should be inserted to form the Optimal BST.
        """
        if start > end:
            return []

        root = roots[start][end]
        return (
            [node_keys[root]]
            + cls._insertion_order(node_keys, roots, start, root - 1)
            + cls._insertion_order(node_keys, roots, root + 1, end)
        )
