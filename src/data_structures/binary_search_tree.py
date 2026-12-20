"""Binary search tree implementation."""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Literal

from ..nodes import BinaryNode


class BinarySearchTree:
    """
    Binary search tree with fixed or random insertion order.

    All keys are inserted before processing the access sequence.
    Each search costs one unit per visited node.

    Parameters
    ----------
    node_keys : Iterable[int]
        Distinct node identifiers from 0 to n - 1.
    access_seq : Iterable[int]
        Sequence of successful accesses.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Strategy used to determine the insertion order.
    seed : int | None, default=None
        Random seed used for random insertion.

    Attributes
    ----------
    root : BinaryNode | None
        Root of the tree.
    total_search_cost : int
        Total number of visited nodes.
    cumulative_search_costs : list[int]
        Cumulative search cost after each access.
    """

    node_class = BinaryNode

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        if insertion_strategy not in ("fixed", "random"):
            raise ValueError(
                "insertion_strategy must be 'fixed' or 'random'"
            )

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
        """Insert a new key and return the corresponding node."""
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
        """Search for a key and update the search cost."""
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
