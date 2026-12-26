"""Static binary search tree with search and access cost counters."""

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
    num_accesses : int
        Number of processed accesses.
    total_search_cost : int
        Total number of nodes visited during searches.
    total_restructuring_cost : int
        Total number of elementary restructuring operations.
    total_access_cost : int
        Sum of the search and restructuring costs.
    cumulative_search_costs : list[int]
        Running search cost after each access.
    cumulative_restructuring_costs : list[int]
        Running restructuring cost after each access.
    cumulative_access_costs : list[int]
        Running total access cost after each access.
    average_search_cost : float
        Average search cost per access.
    average_restructuring_cost : float
        Average restructuring cost per access.
    average_access_cost : float
        Average total cost per access.

    Methods
    -------
    _insert(key)
        Insert one new identifier without changing the cost counters.
    _search(key)
        Find a node and record the access costs.

    Raises
    ------
    ValueError
        If the insertion strategy is neither "fixed" nor "random".

    Notes
    -----
    A successful search at depth d costs d + 1, including the root and
    the matching node. Static trees incur no restructuring costs.
    Tree construction is excluded from all cost measurements.
    Average costs are zero for an empty access sequence.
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
        self.total_restructuring_cost: int = 0

        self.cumulative_search_costs: list[int] = []
        self.cumulative_restructuring_costs: list[int] = []

        self._rng = random.Random(seed)
        keys = list(node_keys)
        if insertion_strategy == "random":
            self._rng.shuffle(keys)

        for key in keys:
            self._insert(key)
        for key in access_seq:
            self._search(key)

    @property
    def num_accesses(self) -> int:
        """Number of processed accesses."""
        return len(self.cumulative_search_costs)

    @property
    def total_access_cost(self) -> int:
        """Sum of search and restructuring costs."""
        return self.total_search_cost + self.total_restructuring_cost

    @property
    def cumulative_access_costs(self) -> list[int]:
        """Running total access cost after each access."""
        return [
            search + restructuring
            for search, restructuring in zip(
                self.cumulative_search_costs,
                self.cumulative_restructuring_costs,
            )
        ]

    @property
    def average_search_cost(self) -> float:
        """Average number of visited nodes per access."""
        return self.total_search_cost / self.num_accesses if self.num_accesses else 0.0

    @property
    def average_restructuring_cost(self) -> float:
        """Average restructuring cost per access."""
        return self.total_restructuring_cost / self.num_accesses if self.num_accesses else 0.0

    @property
    def average_access_cost(self) -> float:
        """Average total cost per access."""
        return self.total_access_cost / self.num_accesses if self.num_accesses else 0.0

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
        Search from the root and update the cost counters.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        BinaryNode or None
            Matching node, or None if the search reaches an empty position.
            Only visited nodes contribute to the search cost.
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
        self.cumulative_restructuring_costs.append(self.total_restructuring_cost)

        return current
