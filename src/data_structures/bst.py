"""
Class representing a Binary Search Tree (BST).
"""

import random

from ..nodes import BinaryNode


class BinarySearchTree:
    """
    A class representing a binary search tree (BST).

    After initialization, the BST will have all the keys inserted and 
    the access sequence processed.

    Parameters
    ----------
    node_keys : list[int]
        The keys to be inserted into the BST.
    access_seq : list[int]
        The sequence of keys to access after insertion.
    insertion_strategy : "fixed" or "random", default is "fixed"
        Strategy used to determine the insertion order (default is "fixed").
    seed : int or None, optional
        The random seed used when insertion_strategy is "random".

    Attributes
    ----------
    root : BinaryNode or None
        The root node of the BST.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.
    """

    node_class = BinaryNode

    def __init__(
        self,
        node_keys: list[int] = [],
        access_seq: list[int] = [],
        insertion_strategy: str = "fixed", 
        seed: int | None = None
    ) -> None:
        """
        Initialize the Binary Search Tree (BST) with the given keys and access sequence.
        """
        node_keys = list(node_keys)
        access_seq = list(access_seq)

        self.root = None
        self.total_search_cost = 0
        self.cumulative_search_costs = []

        self._rng = random.Random(seed)

        if insertion_strategy == "random":
            self._rng.shuffle(node_keys)

        for key in node_keys:
            self._insert(key)

        for access_key in access_seq:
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

        current_node = self.root
        while True:
            if key < current_node.key:
                if current_node.left is None:
                    current_node.left = self.node_class(key, parent=current_node)
                    return current_node.left
                current_node = current_node.left
            else:
                if current_node.right is None:
                    current_node.right = self.node_class(key, parent=current_node)
                    return current_node.right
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
        current_node = self.root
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
