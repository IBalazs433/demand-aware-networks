"""
Class representing an Optimal Binary Search Tree (Optimal BST).
"""
import numpy as np
from collections import Counter

from .bst import BinarySearchTree


class OptimalBinarySearchTree(BinarySearchTree):
    """
    A class representing an Optimal Binary Search Tree (Optimal BST).

    The tree is constructed to minimize the total search cost for the given access sequence.

    Parameters
    ----------
    node_keys : list[int]
        The keys to be inserted into the Optimal BST.
    access_seq : list[int]
        The sequence of keys to access after insertion.

    Attributes
    ----------
    root : Node or None
        The root node of the Optimal BST.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list of int
        Cumulative search costs after each search.
    frequencies : collections.Counter
        The frequencies of each key in the access sequence.
    """

    def __init__(
        self,
        node_keys: list[int],
        access_seq: list[int]
    ) -> None:
        """
        Initialize the Optimal Binary Search Tree.

        Parameters
        ----------
        node_keys : list[int]
            The keys to be inserted into the Optimal BST.
        access_seq : list[int]
            The sequence of keys to access after insertion.
        """
        node_keys = sorted(list(node_keys))
        access_seq = list(access_seq)

        self.frequencies = Counter(access_seq)
        frequencies = [self.frequencies[key] for key in node_keys]

        roots = self._optimal_bst_dp(frequencies)
        insertion_order = self._insertion_order(node_keys, roots, 0, len(node_keys) - 1)

        super().__init__(insertion_order, access_seq, insertion_strategy="fixed")

    @staticmethod
    def _optimal_bst_dp(frequencies):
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
                best_cost = np.inf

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
