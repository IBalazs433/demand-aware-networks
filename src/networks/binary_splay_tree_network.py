"""
Class for BinarySplayTreeNetwork, a self-adjusting binary search tree network.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import BinarySplayTree
from ..nodes import BinaryNode


class BinarySplayTreeNetwork(BinarySplayTree):
    """
    Class representing a self-adjusting binary search tree network.

    After initialization, all keys are inserted and the request sequence is
    processed.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.
    insertion_strategy : Literal["fixed", "random"], default="fixed"
        The strategy for inserting keys into the network.
    seed : int | None, default=None
        The random seed used when insertion_strategy is "random".

    Attributes
    ----------
    root : BinaryNode | None
        The root node of the network.
    request_seq : list[tuple[int, int]]
        The processed request sequence.
    total_communication_cost : int
        The total communication cost after processing all requests.
    cumulative_communication_costs : list[int]
        Cumulative communication cost after each request.
    total_rotations : int
        Total number of rotations performed during splay operations.
    cumulative_rotations : list[int]
        Cumulative number of rotations after each request.

    Methods
    -------
    _search(key)
        Search for a key without changing the tree.
    _request(sender_key, receiver_key)
        Process one request and restructure the network.
    _lca(key1, key2)
        Return the lowest common ancestor of two keys.
    _splay_from_to(node, target)
        Splay a node toward a target boundary.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """
        Initialize a new binary splay tree network.
        """
        self.request_seq: list[tuple[int, int]] = list(request_seq)

        super().__init__(
            node_keys=node_keys,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )

        self.total_communication_cost: int = 0
        self.cumulative_communication_costs: list[int] = []
        self.total_rotations: int = 0
        self.cumulative_rotations: list[int] = []

        for sender_key, receiver_key in self.request_seq:
            self._request(sender_key, receiver_key)

    def _search(self, key: int) -> BinaryNode | None:
        """
        Return the node containing a key, or None if it is absent.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        BinaryNode | None
            The node containing the key, or None if it is absent.
        """
        current_node = self.root

        while current_node is not None:
            if current_node.key == key:
                break
            if key < current_node.key:
                current_node = current_node.left
            else:
                current_node = current_node.right

        return current_node

    def _request(
        self,
        sender_key: int,
        receiver_key: int,
    ) -> tuple[BinaryNode | None, BinaryNode | None]:
        """
        Process one request and return the sender and receiver nodes.
        
        Parameters
        ----------
        sender_key : int
            The key of the sender node.
        receiver_key : int
            The key of the receiver node.
        
        Returns
        -------
        tuple[BinaryNode | None, BinaryNode | None]
            The sender and receiver nodes.
        """
        sender_node = self._search(sender_key)
        receiver_node = self._search(receiver_key)

        if sender_node is None or receiver_node is None:
            self.cumulative_communication_costs.append(self.total_communication_cost)
            self.cumulative_rotations.append(self.total_rotations)
            return sender_node, receiver_node

        lca_node = self._lca(sender_key, receiver_key)
        if lca_node is None:
            self.cumulative_communication_costs.append(self.total_communication_cost)
            self.cumulative_rotations.append(self.total_rotations)
            return sender_node, receiver_node

        self._splay_from_to(sender_node, lca_node.parent)
        self._splay_from_to(receiver_node, sender_node)
        
        self.total_communication_cost += 1  # One for the request itself
        self.cumulative_communication_costs.append(self.total_communication_cost)
        self.cumulative_rotations.append(self.total_rotations)

        return sender_node, receiver_node

    def _lca(self, key1: int, key2: int) -> BinaryNode | None:
        """
        Return the lowest common ancestor of two keys, or None if the tree is empty.

        Parameters
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        BinaryNode | None
            The lowest common ancestor node, or None if the tree is empty.
        """
        current_node = self.root

        while current_node:
            if key1 < current_node.key and key2 < current_node.key:
                current_node = current_node.left
            elif key1 > current_node.key and key2 > current_node.key:
                current_node = current_node.right
            else:
                break
            
        return current_node

    def _splay_from_to(
        self,
        node: BinaryNode | None,
        target: BinaryNode | None,
    ) -> None:
        """
        Splay node toward target without rotating past the target's
        subtree boundary.

        Parameters
        ----------
        node : BinaryNode | None
            The node to be splayed.
        target : BinaryNode | None
            The node whose child node should become, or None for the root.
        """
        if node is None:
            return

        while target not in (node, node.parent):
            if node.parent is None:
                break
            if target is not None and node.parent.parent == target:
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else:
                    self._rotate_left(node.parent)
            elif node.parent.parent is None:
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else:
                    self._rotate_left(node.parent)
            elif node.is_left_child and node.parent.is_left_child:
                self._rotate_right(node.parent.parent)
                self._rotate_right(node.parent)
            elif node.is_right_child and node.parent.is_right_child:
                self._rotate_left(node.parent.parent)
                self._rotate_left(node.parent)
            elif node.is_right_child and node.parent.is_left_child:
                self._rotate_left(node.parent)
                self._rotate_right(node.parent)
            else: # node is left child and parent is right child
                self._rotate_right(node.parent)
                self._rotate_left(node.parent)
