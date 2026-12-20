"""
Class representing a Binary Search Tree (BST).
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Literal

from ..nodes import BinaryNode


class BinarySearchTree:
    """
    Class representing a binary search tree (BST).

    After initialization, all keys will be inserted and the access sequence
    will be processed.

    Parameters
    ----------
    node_keys : Iterable[int]
        The keys to insert into the BST.
    access_seq : Iterable[int]
        The sequence of keys to access after insertion.
    insertion_strategy : Literal["fixed", "random"], default="fixed"
        Strategy used to determine the insertion order.
    seed : int | None, default=None
        The random seed used when insertion strategy is "random".

    Attributes
    ----------
    root : BinaryNode | None
        The root node of the BST.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.

    Methods
    -------
    _insert(key)
        Insert a key into the BST.
    _search(key)
        Search for a key and update the search costs.
    """

    node_class = BinaryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """
        Initialize the Binary Search Tree (BST).
        """
        node_keys_list: list[int] = list(node_keys)
        access_seq_list: list[int] = list(access_seq)

        self.root: BinaryNode | None = None
        self.total_search_cost: int = 0
        self.cumulative_search_costs: list[int] = []

        self._rng: random.Random = random.Random(seed)

        if insertion_strategy == "random":
            self._rng.shuffle(node_keys_list)

        for key in node_keys_list:
            self._insert(key)

        for access_key in access_seq_list:
            self._search(access_key)

    def _insert(self, key: int) -> BinaryNode:
        """
        Insert a key into the BST.

        Parameters
        ----------
        key : int
            The key to be inserted into the BST.

        Returns
        -------
        BinaryNode
            The newly inserted node.
        """
        if self.root is None:
            self.root = self.node_class(key)
            return self.root

        current_node: BinaryNode | None = self.root
        while True:
            if key < current_node.key:
                if current_node.left is None:
                    child = self.node_class(key, parent=current_node)
                    current_node.set_left(child)
                    return child
                current_node = current_node.left
            else:
                if current_node.right is None:
                    child = self.node_class(key, parent=current_node)
                    current_node.set_right(child)
                    return child
                current_node = current_node.right

    def _search(self, key: int) -> BinaryNode | None:
        """
        Search for a key in the BST and update the search costs.

        Parameters
        ----------
        key : int
            The key to search for in the BST.

        Returns
        -------
        BinaryNode or None
            The node containing the key if found, otherwise None.
        """
        current_node: BinaryNode | None = self.root
        cost = 0

        while current_node is not None:
            cost += 1
            if current_node.key == key:
                break
            if key < current_node.key:
                current_node = current_node.left
            else:
                current_node = current_node.right

        self.cumulative_search_costs.append(self.total_search_cost + cost)
        self.total_search_cost += cost

        return current_node
