"""Static binary search tree with search cost counters."""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Literal

from ..nodes import BinaryNode


class BinarySearchTree:
    """
    Build a binary search tree and process the accesses in order.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1 in the initial insertion order.
    access_seq : Iterable[int], default=()
        Sequence of accesses to existing identifiers.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Insert keys in the supplied order or shuffle a copy before insertion.
    seed : int or None, default=None
        Seed for the local random number generator used to shuffle the keys.

    Attributes
    ----------
    node_class : type[BinaryNode]
        Class used to create each node. Subclasses may override it.
    root : BinaryNode or None
        Root of the tree, or None for an empty tree.
    total_search_cost : int
        Total number of nodes visited during searches.
    cumulative_search_costs : list[int]
        Running total after each access, excluding construction.

    Methods
    -------
    _insert(key)
        Insert one new identifier without changing the search counters.
    _search(key)
        Find a node and record the number of visited nodes.

    Raises
    ------
    ValueError
        If the insertion strategy is neither "fixed" nor "random".

    Notes
    -----
    A successful search at depth d costs d + 1, including the root and
    the matching node. Inserting sorted keys in fixed order forms a chain.
    """

    node_class = BinaryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """Insert all keys before processing the first access."""
        if insertion_strategy not in ("fixed", "random"):
            raise ValueError("insertion_strategy must be 'fixed' or 'random'")

        self.root: BinaryNode | None = None
        self.total_search_cost: int = 0
        self.cumulative_search_costs: list[int] = []
        self._rng = random.Random(seed)
        keys = list(node_keys)
        if insertion_strategy == "random":
            self._rng.shuffle(keys)

        for key in keys:
            self._insert(key)
        for key in access_seq:
            self._search(key)

    def _insert(self, key: int) -> BinaryNode:
        """
        Follow the search path and attach a new leaf.

        Parameters
        ----------
        key : int
            Identifier assumed to be absent from the tree.

        Returns
        -------
        BinaryNode
            Newly inserted node, which becomes the root if the tree was empty.
        """
        if self.root is None:
            self.root = self.node_class(key)
            return self.root
        current = self.root
        while True:
            if key < current.key:
                if current.left is None:
                    child = self.node_class(key)
                    current.set_left(child)
                    return child
                current = current.left
            else:
                if current.right is None:
                    child = self.node_class(key)
                    current.set_right(child)
                    return child
                current = current.right

    def _search(self, key: int) -> BinaryNode | None:
        """
        Search from the root and update both search cost counters.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        BinaryNode or None
            Matching node, or None if the search reaches an empty position.
            Only visited nodes contribute to the cost.
        """
        current = self.root
        cost = 0
        while current is not None:
            cost += 1
            if key == current.key:
                break
            if key < current.key:
                current = current.left
            else:
                current = current.right

        self.total_search_cost += cost
        self.cumulative_search_costs.append(self.total_search_cost)
        return current
