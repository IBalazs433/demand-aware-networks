"""
Class representing a binary search tree network.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import BinarySearchTree
from ..nodes import BinaryNode


class BinaryTreeNetwork(BinarySearchTree):
    """
    Class representing a binary tree network.

    After initialization, all keys are inserted and the request sequence is
    processed.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Sender and receiver key pairs to process after insertion.
    insertion_strategy : Literal["fixed", "random"], default="fixed"
        The strategy used to determine the insertion order.
    seed : int | None, default=None
        The random seed used when insertion_strategy is "random".

    Attributes
    ----------
    root : BinaryNode | None
        The root node of the network.
    total_communication_cost : int
        Total path length of all processed requests.
    cumulative_communication_costs : list[int]
        Cumulative communication costs after each request.

    Methods
    -------
    _find_node_depth(key)
        Find a key's depth, or the insertion-depth of an absent key.
    _request(sender_key, receiver_key)
        Process one request and return its path length.
    _lca(key1, key2)
        Find the depth of the lowest common ancestor.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """
        Initialize a new binary tree network.
        """
        request_seq_list: list[tuple[int, int]] = list(request_seq)

        super().__init__(
            node_keys=node_keys,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )
        self.total_communication_cost: int = 0
        self.cumulative_communication_costs: list[int] = []

        for sender_key, receiver_key in request_seq_list:
            self._request(sender_key, receiver_key)

    def _find_node_and_depth(
        self,
        key: int,
    ) -> tuple[BinaryNode | None, int]:
        """
        Return the node containing a key and its depth.

        Parameters
        ----------
        key : int
            The key to locate.

        Returns
        -------
        tuple[BinaryNode | None, int]
            The node, or None if absent, and its depth or insertion depth.
        """
        current_node = self.root
        depth: int = 0

        while current_node:
            if current_node.key == key:
                break
            if key < current_node.key:
                current_node = current_node.left
            else:
                current_node = current_node.right
            depth += 1

        return current_node, depth

    def _find_node_depth(self, key: int) -> int:
        """
        Return the depth of a key, or the depth where an absent key would be inserted.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        int
            The depth of the key or of the insertion position for an absent key.
        """
        current_node = self.root
        depth: int = 0

        while current_node:
            if current_node.key == key:
                break
            if key < current_node.key:
                current_node = current_node.left
                depth += 1
            else:
                current_node = current_node.right
                depth += 1

        return depth

    def _request(self, sender_key: int, receiver_key: int) -> int | None:
        """
        Process one request and return its path length.

        Parameters
        ----------
        sender_key : int
            The key of the sender node.
        receiver_key : int
            The key of the receiver node.

        Returns
        -------
        int | None
            The path length of the request, or None if either key is absent.
        """
        sender_node, sender_depth = self._find_node_and_depth(sender_key)
        receiver_node, receiver_depth = self._find_node_and_depth(receiver_key)

        if sender_node is None or receiver_node is None:
            self.cumulative_communication_costs.append(self.total_communication_cost)
            return None

        lca_depth: int = self._lca(sender_key, receiver_key)

        path_length: int = sender_depth + receiver_depth - 2 * lca_depth

        self.total_communication_cost += path_length
        self.cumulative_communication_costs.append(self.total_communication_cost)

        return path_length

    def _lca(self, key1: int, key2: int) -> int:
        """
        Return the depth of the lowest common ancestor of two present keys.

        Parameters
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        int
            The depth of the lowest common ancestor, or the insertion divergence depth.
        """
        current_node = self.root
        depth: int = 0

        while current_node is not None:
            if key1 < current_node.key and key2 < current_node.key:
                current_node = current_node.left
                depth += 1
            elif key1 > current_node.key and key2 > current_node.key:
                current_node = current_node.right
                depth += 1
            else:
                return depth

        return depth
