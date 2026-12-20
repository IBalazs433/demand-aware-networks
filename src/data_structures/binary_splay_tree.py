"""Binary splay tree implementation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..nodes import BinaryNode
from .binary_search_tree import BinarySearchTree


class BinarySplayTree(BinarySearchTree):
    """
    Binary splay tree using zig, zig-zig and zig-zag rotations.

    After each successful search, the accessed node is splayed
    to the root. Search and restructuring costs are recorded
    separately.

    Parameters
    ----------
    node_keys : Iterable[int]
        Distinct node identifiers from 0 to n - 1.
    access_seq : Iterable[int]
        Sequence of successful accesses.
    insertion_strategy : {"fixed", "random"}, default="random"
        Strategy used to determine the insertion order.
    seed : int | None, default=None
        Random seed used for random insertion.

    Attributes
    ----------
    total_rotations : int
        Total number of rotations.
    cumulative_rotations : list[int]
        Cumulative number of rotations after each access.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
    ) -> None:
        self.total_rotations: int = 0
        self.cumulative_rotations: list[int] = []

        super().__init__(
            node_keys=node_keys,
            access_seq=access_seq,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )

    def _search(self, key: int) -> BinaryNode | None:
        """Search for a key and splay the accessed node to the root."""
        node = super()._search(key)

        if node is not None:
            self._splay(node)

        self.cumulative_rotations.append(self.total_rotations)

        return node

    def _splay(self, node: BinaryNode) -> BinaryNode:
        """Move the given node to the root using splay rotations."""
        while node.parent is not None:
            parent = node.parent
            grandparent = parent.parent

            # Zig or zag
            if grandparent is None:
                if node.is_left_child:
                    self._rotate_right(parent)
                else:
                    self._rotate_left(parent)

            # Zig-zig
            elif node.is_left_child and parent.is_left_child:
                self._rotate_right(grandparent)
                self._rotate_right(parent)

            # Zag-zag
            elif node.is_right_child and parent.is_right_child:
                self._rotate_left(grandparent)
                self._rotate_left(parent)

            # Zig-zag
            elif node.is_left_child and parent.is_right_child:
                self._rotate_right(parent)
                self._rotate_left(grandparent)

            # Zag-zig
            else:
                self._rotate_left(parent)
                self._rotate_right(grandparent)

        return node

    def _rotate_left(self, node: BinaryNode) -> None:
        """Perform a left rotation around the given node."""
        child = node.right

        if child is None:
            return

        parent = node.parent

        # Transfer the left subtree of the promoted child.
        node.set_right(child.left)

        # Connect the promoted child to the former parent.
        if parent is None:
            self.root = child
            child.parent = None
        elif parent.left is node:
            parent.set_left(child)
        else:
            parent.set_right(child)

        child.set_left(node)

        self.total_rotations += 1

    def _rotate_right(self, node: BinaryNode) -> None:
        """Perform a right rotation around the given node."""
        child = node.left

        if child is None:
            return

        parent = node.parent

        # Transfer the right subtree of the promoted child.
        node.set_left(child.right)

        # Connect the promoted child to the former parent.
        if parent is None:
            self.root = child
            child.parent = None
        elif parent.left is node:
            parent.set_left(child)
        else:
            parent.set_right(child)

        child.set_right(node)

        self.total_rotations += 1
