"""Static binary search tree network."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import BinarySearchTree
from ..nodes import BinaryNode


class BinaryTreeNetwork(BinarySearchTree):
    """
    Serve pairwise requests on a fixed binary search tree.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1 in insertion order.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered pairs of existing sender and receiver identifiers.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Insert in the supplied order or shuffle a copy before insertion.
    seed : int or None, default=None
        Seed used to reproduce the random topology.

    Attributes
    ----------
    root : BinaryNode or None
        Root of the network, or None for an empty tree.
    total_communication_cost : int
        Sum of distances in edges between communicating endpoints.
    cumulative_communication_costs : list[int]
        Running total after each request.

    Methods
    -------
    _find_node_and_depth(key)
        Locate a node and count edges from the root.
    _find_node_depth(key)
        Return only the depth.
    _lca(key1, key2)
        Compute the depth of the lowest common ancestor.
    _request(sender_key, receiver_key)
        Record the distance between two endpoints.

    Notes
    -----
    Endpoint lookups do not contribute to the inherited search counters.
    Each request takes O(h + 1) time for a tree of height h.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """Build the tree before processing the requests in order."""
        super().__init__(
            node_keys=node_keys, insertion_strategy=insertion_strategy, seed=seed
        )
        self.total_communication_cost = 0
        self.cumulative_communication_costs: list[int] = []
        for sender, receiver in request_seq:
            self._request(sender, receiver)

    def _find_node_and_depth(self, key: int) -> tuple[BinaryNode | None, int]:
        """
        Follow the search path without updating the search counters.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        tuple[BinaryNode or None, int]
            Matching node and its depth, with the root at depth zero.
            A missing key yields None and its insertion depth.
        """
        node = self.root
        depth = 0
        while node is not None and node.key != key:
            node = node.left if key < node.key else node.right
            depth += 1
        return node, depth

    def _find_node_depth(self, key: int) -> int:
        """
        Find the depth of a node or its insertion position.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        int
            Number of edges from the root to the position.
        """
        return self._find_node_and_depth(key)[1]

    def _lca(self, key1: int, key2: int) -> int:
        """
        Find the depth of the lowest common ancestor of two present keys.

        Parameters
        ----------
        key1, key2 : int
            Endpoint identifiers.

        Returns
        -------
        int
            Depth of the first node whose key lies between the endpoints,
            including either endpoint.
        """
        lo, hi = sorted((key1, key2))
        node = self.root
        depth = 0
        while node is not None and not lo <= node.key <= hi:
            node = node.left if hi < node.key else node.right
            depth += 1
        return depth

    def _request(self, sender_key: int, receiver_key: int) -> int | None:
        """
        Charge the unique path between the endpoints.

        Parameters
        ----------
        sender_key, receiver_key : int
            Sender and receiver identifiers, respectively.

        Returns
        -------
        int or None
            Distance in edges, or None if either endpoint is missing.
            A missing endpoint leaves the cumulative total unchanged.

        Notes
        -----
        Subtract twice the LCA depth to remove the shared part of the
        two paths from the root.
        """
        sender, ds = self._find_node_and_depth(sender_key)
        receiver, dr = self._find_node_and_depth(receiver_key)
        distance = None
        if sender is not None and receiver is not None:
            distance = ds + dr - 2 * self._lca(sender_key, receiver_key)
            self.total_communication_cost += distance
        self.cumulative_communication_costs.append(self.total_communication_cost)
        return distance
