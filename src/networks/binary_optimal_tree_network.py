"""Optimal static binary search tree network for a known request sequence."""

from __future__ import annotations

from collections.abc import Iterable

from .binary_tree_network import BinaryTreeNetwork


class BinaryOptimalTreeNetwork(BinaryTreeNetwork):
    """
    Minimize the sum of pairwise distances over static binary search trees.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Each identifier from 0 to n - 1 exactly once, in any order.
        The implementation assumes identifiers are matrix indices.
    request_seq : Iterable[tuple[int, int]], default=()
        Complete sequence of sender and receiver pairs. The network is
        optimized for this sequence and then replays it in input order.

    Attributes
    ----------
    root : BinaryNode or None
        Root of the network, or None for an empty tree.
    total_service_cost : int
        Sum of distances in edges between communicating endpoints.
    total_restructuring_cost : int
        Zero on a fixed topology.
    total_communication_cost : int
        Sum of service and restructuring costs.
    cumulative_service_costs, cumulative_restructuring_costs, cumulative_communication_costs : list[int]
        Running totals after each request.
    average_service_cost, average_restructuring_cost, average_communication_cost : float
        Per-request means, zero for an empty sequence.

    Methods
    -------
    _build_request_matrix(num_nodes, requests)
        Count requests in each direction.
    _interval_weights(num_nodes, request_matrix)
        Compute the external demand of each interval.
    _optimal_bst_network_dp(num_nodes, request_matrix)
        Choose an optimal root for each interval.
    _insertion_order(dp_roots, i, j)
        Recover the preorder insertion sequence.

    Notes
    -----
    The DP takes O(n^3) time and O(n^2) space. Storing m requests and
    their cost history takes O(m) additional space. Replay takes
    O(m(h + 1)) time for a tree of height h.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
    ) -> None:
        """Construct the optimal topology before replaying the requests."""
        n = len(list(node_keys))
        requests = list(request_seq)
        matrix = self._build_request_matrix(n, requests)
        roots = self._optimal_bst_network_dp(n, matrix)
        order = self._insertion_order(roots, 0, n - 1)
        super().__init__(order, requests, insertion_strategy="fixed")

    @staticmethod
    def _build_request_matrix(
        num_nodes: int, requests: Iterable[tuple[int, int]]
    ) -> list[list[int]]:
        """
        Count directed requests, including repeated pairs.

        Parameters
        ----------
        num_nodes : int
            Number of network nodes.
        requests : Iterable[tuple[int, int]]
            Ordered sender and receiver identifiers.

        Returns
        -------
        list[list[int]]
            Entry [u][v] counts requests from u to v.
        """
        matrix = [[0] * num_nodes for _ in range(num_nodes)]
        for sender, receiver in requests:
            matrix[sender][receiver] += 1
        return matrix

    @staticmethod
    def _interval_weights(
        num_nodes: int, request_matrix: list[list[int]]
    ) -> list[list[int]]:
        """
        Compute the demand crossing each interval boundary in O(n^2) time.

        Parameters
        ----------
        num_nodes : int
            Number of network nodes.
        request_matrix : list[list[int]]
            Directed request counts indexed by sender and receiver.

        Returns
        -------
        list[list[int]]
            Entry [i][j] counts requests with exactly one endpoint in
            the inclusive interval [i, j]. Only i <= j is used.

        Notes
        -----
        Adding j to [i, j-1] adds all its incident nonlocal requests,
        except that requests to the old interval stop crossing the cut.
        Subtract twice their count to account for both changes.
        """
        n = num_nodes
        weights = [[0] * n for _ in range(n)]
        for j in range(n):
            row = request_matrix[j]
            incident = sum(row) + sum(r[j] for r in request_matrix) - 2 * row[j]
            weights[j][j] = incident
            inside = 0
            for i in range(j - 1, -1, -1):
                inside += row[i] + request_matrix[i][j]
                weights[i][j] = weights[i][j - 1] + incident - 2 * inside
        return weights

    @classmethod
    def _optimal_bst_network_dp(
        cls, num_nodes: int, request_matrix: list[list[int]]
    ) -> list[list[int]]:
        """
        Select the best root for every nonempty interval.

        Parameters
        ----------
        num_nodes : int
            Number of network nodes.
        request_matrix : list[list[int]]
            Directed request counts.

        Returns
        -------
        list[list[int]]
            Entry [i][j] gives the smallest optimal root index for [i, j].

        Notes
        -----
        Each subtree cost includes the edge to its parent. The demand
        crossing this edge depends only on the subtree interval. At the
        network root the external demand is zero. Empty intervals
        contribute zero when the root is an interval endpoint.
        """
        n = num_nodes
        costs = cls._interval_weights(n, request_matrix)
        roots = [[0] * n for _ in range(n)]
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                left = costs[i]
                best_root = i
                best = costs[i + 1][j]
                for r in range(i + 1, j):
                    candidate = left[r - 1] + costs[r + 1][j]
                    if candidate < best:
                        best, best_root = candidate, r
                if left[j - 1] < best:
                    best, best_root = left[j - 1], j
                left[j] += best
                roots[i][j] = best_root
        for i in range(n):
            roots[i][i] = i
        return roots

    @classmethod
    def _insertion_order(cls, dp_roots: list[list[int]], i: int, j: int) -> list[int]:
        """
        Reconstruct the network by iterative preorder traversal.

        Parameters
        ----------
        dp_roots : list[list[int]]
            Optimal root indices for each interval.
        i, j : int
            Inclusive lower and upper identifier bounds.

        Returns
        -------
        list[int]
            Insertion order that reproduces the tree, or an empty list
            when the interval is empty.
        """
        order = []
        stack = [(i, j)]
        while stack:
            lo, hi = stack.pop()
            if lo <= hi:
                root = dp_roots[lo][hi]
                order.append(root)
                stack.append((root + 1, hi))
                stack.append((lo, root - 1))
        return order
