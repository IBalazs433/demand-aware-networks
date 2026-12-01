"""
Class representing an Optimal Binary Search Tree Network.
"""

from .bst_network import BinarySearchTreeNetwork


class OptimalBinarySearchTreeNetwork(BinarySearchTreeNetwork):
    """
    A class representing an Optimal Binary Search Tree Network.

    The network is constructed to minimize the total search cost for the given access sequence.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int]
        Requests represented as ``(sender_key, receiver_key)`` pairs.

    Attributes
    ----------
    root : Node or None
        The root node of the network.
    total_communication_cost : int
        Total path length of successful requests.
    cumulative_communication_costs : list of int
        Cumulative communication cost after each request.
    """

    def __init__(self, node_keys=(), request_seq=()):
        """
        Initialize the Optimal Binary Search Tree Network.


        Parameters
        ----------
        node_keys : iterable of int, optional
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        """
        node_keys = sorted(list(node_keys))
        request_seq = list(request_seq)
        num_nodes = len(node_keys)

        request_matrix = self._build_request_matrix(num_nodes, request_seq)
        dp_roots = self._optimal_bst_network_dp(num_nodes, request_matrix)
        insertion_order = self._insertion_order(dp_roots, 0, num_nodes - 1)

        super().__init__(
            node_keys=insertion_order,
            request_seq=request_seq,
            insertion_strategy="fixed",
        )

    @staticmethod
    def _build_request_matrix(num_nodes, requests):
        """
        Build the request matrix, where entry (i, j) counts requests from i to j.

        Requests with out-of-range keys are ignored.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        requests : iterable of tuple[int, int]
            The requests represented as ``(sender_key, receiver_key)`` pairs.

        Returns
        -------
        list of list of int
            The request matrix where entry (i, j) counts requests from i to j.  
        """
        request_matrix = [[0] * num_nodes for _ in range(num_nodes)]
        for sender, receiver in requests:
            request_matrix[sender][receiver] += 1
        return request_matrix

    @staticmethod
    def _interval_weights(num_nodes, request_matrix):
        """
        Compute interval weights for routing requests.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list of list of int
            The matrix of request counts between nodes.

        Returns
        -------
        list of list of list of int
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
    def _optimal_bst_network_dp(cls, num_nodes, request_matrix):
        """
        Compute the optimal root index for every key interval.

        Parameters
        ----------
        num_nodes : int
            The number of nodes in the network.
        request_matrix : list of list of int
            The request matrix where entry (i, j) counts requests from i to j.

        Returns
        -------
        list of list of int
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
                best_cost = float("inf")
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
    def _insertion_order(cls, dp_roots, i, j):
        """
        Compute a preorder insertion order from the root table.

        Parameters
        ----------
        dp_roots : list of list of int
            The table of optimal root indices for each key interval.
        i : int
            The starting index of the key interval.
        j : int
            The ending index of the key interval.

        Returns
        -------
        list of int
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
