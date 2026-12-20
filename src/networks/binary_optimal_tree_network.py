"""
Class representing an optimal binary tree network.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import inf

from .binary_tree_network import BinaryTreeNetwork


class BinaryOptimalTreeNetwork(BinaryTreeNetwork):
    """
    Class representing an optimal binary tree network.

    The network is constructed to minimize communication cost for the given
    request sequence. After initialization, all keys are inserted and the request
    sequence isprocessed.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.

    Attributes
    ----------
    root : BinaryNode | None
        The root node of the network.
    total_communication_cost : int
        Total path length of all requests.
    cumulative_communication_costs : list[int]
        Cumulative communication costs after each request.

    Methods
    -------
    _build_request_matrix(num_nodes, requests)
        Build the matrix of directed request counts.
    _interval_weights(num_nodes, request_matrix)
        Build weights for routing requests in key intervals.
    _optimal_bst_network_dp(num_nodes, request_matrix)
        Compute optimal root indices for key intervals.
    _insertion_order(dp_roots, i, j)
        Compute a preorder insertion order from the root table.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
    ) -> None:
        """
        Initialize a new optimal binary tree network.
        """
        node_keys_list: list[int] = sorted(list(node_keys))
        request_seq_list: list[tuple[int, int]] = list(request_seq)
        num_nodes: int = len(node_keys_list)

        request_matrix: list[list[int]] = self._build_request_matrix(
            num_nodes,
            request_seq_list,
        )
        dp_roots: list[list[int]] = self._optimal_bst_network_dp(
            num_nodes,
            request_matrix,
        )
        insertion_order: list[int] = self._insertion_order(
            dp_roots,
            0,
            num_nodes - 1,
        )

        super().__init__(
            node_keys=insertion_order,
            request_seq=request_seq_list,
            insertion_strategy="fixed",
        )

    @staticmethod
    def _build_request_matrix(
        num_nodes: int,
        requests: Iterable[tuple[int, int]],
    ) -> list[list[int]]:
        """
        Build the request matrix, where entry (i, j) counts requests from i to j.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        requests : Iterable[tuple[int, int]]
            Requests represented as sender and receiver key pairs.

        Returns
        -------
        list[list[int]]
            The request matrix where entry (i, j) counts requests from i to j.
        """
        request_matrix = [[0] * num_nodes for _ in range(num_nodes)]
        for sender, receiver in requests:
            request_matrix[sender][receiver] += 1
        return request_matrix

    @staticmethod
    def _interval_weights(
        num_nodes: int,
        request_matrix: list[list[int]],
    ) -> list[list[list[int]]]:
        """
        Compute interval weights for routing requests.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list[list[int]]
            The matrix of request counts between nodes.

        Returns
        -------
        list[list[list[int]]]
            The interval weights for each segment [i, j].
        """
        W = [[None] * num_nodes for _ in range(num_nodes)]

        for i in range(num_nodes):
            for j in range(i, num_nodes):
                vec = [0] * num_nodes

                for v in range(i, j + 1):
                    for u in range(num_nodes):
                        if not i <= u <= j:
                            vec[v] += (
                                request_matrix[u][v]
                                + request_matrix[v][u]
                            )
                W[i][j] = vec
        return W

    @classmethod
    def _optimal_bst_network_dp(
        cls,
        num_nodes: int,
        request_matrix: list[list[int]],
    ) -> list[list[int]]:
        """
        Compute the optimal root index for every key interval.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list[list[int]]
            The request matrix where entry (i, j) counts requests from i to j.

        Returns
        -------
        list[list[int]]
            The table of optimal root indices for each key interval.
        """
        W = cls._interval_weights(num_nodes, request_matrix)

        # Initialize the cost and root matrices for dynamic programming.
        dp_cost = [[0] * num_nodes for _ in range(num_nodes)]
        dp_roots = [[0] * num_nodes for _ in range(num_nodes)]

        # Fill the cost and root matrices using dynamic programming.
        # Consider all possible roots for the current interval and choose the one with the minimum cost.
        for length in range(1, num_nodes + 1):
            for i in range(num_nodes - length + 1):
                j = i + length - 1
                best_cost = inf
                best_root = -1

                for root in range(i, j + 1):
                    cost = 0
                    if root > i:
                        cost += dp_cost[i][root - 1]
                        cost += sum(W[i][root - 1][i:root])
                    if root < j:
                        cost += dp_cost[root + 1][j]
                        cost += sum(W[root + 1][j][root + 1:j + 1])
                    if cost < best_cost:
                        best_cost = cost
                        best_root = root

                dp_cost[i][j] = best_cost
                dp_roots[i][j] = best_root

        return dp_roots

    @classmethod
    def _insertion_order(
        cls,
        dp_roots: list[list[int]],
        i: int,
        j: int,
    ) -> list[int]:
        """
        Compute a preorder insertion order from the root table.

        Parameters
        ----------
        dp_roots : list[list[int]]
            The table of optimal root indices for each key interval.
        i : int
            The starting index of the key interval.
        j : int
            The ending index of the key interval.

        Returns
        -------
        list[int]
            The preorder insertion order of keys for the given interval.
        """
        if i > j:
            return []
        r = dp_roots[i][j]
        return (
            [r]
            + cls._insertion_order(dp_roots, i, r - 1)
            + cls._insertion_order(dp_roots, r + 1, j)
        )
