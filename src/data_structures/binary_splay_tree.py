"""
Class representing a binary splay tree.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..nodes import BinaryNode
from .binary_search_tree import BinarySearchTree


class BinarySplayTree(BinarySearchTree):
    """
    Class representing a binary splay tree.

    After initialization, all keys will be inserted and the access sequence
    will be processed.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the splay tree.
    access_seq : Iterable[int], default=()
        The sequence of keys to access after insertion.
    insertion_strategy : Literal["fixed", "random"], default="random"
        The strategy for inserting keys into the splay tree.
    seed : int | None, default=None
        The random seed used when insertion strategy is "random".

    Attributes
    ----------
    root : BinaryNode | None
        The root node of the splay tree.
    total_search_cost : int
        Cumulative number of nodes visited during all searches.
    cumulative_search_costs : list[int]
        Cumulative search costs after each search.
    total_rotations : int
        Total number of rotations performed during splay operations.
    cumulative_rotations : list[int]
        Cumulative number of rotations after each splay operation.

    Methods
    -------
    _search(key)
        Search for a key and splay the accessed node to the root.
    _splay(node)
        Splay a node to the root.
    _rotate_left(node)
        Perform a left rotation.
    _rotate_right(node)
        Perform a right rotation.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
    ) -> None:
        """
        Initialize a new splay tree.
        """
        self.total_rotations: int = 0
        self.cumulative_rotations: list[int] = []
        
        super().__init__(
            node_keys=node_keys,
            access_seq=access_seq,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )

    def _search(self, key: int) -> BinaryNode | None:
        """
        Search for a key and splay the accessed node to the root.

        Parameters
        ----------
        key : int
            The key to search for in the splay tree.

        Returns
        -------
        BinaryNode | None
            The accessed node if found, otherwise None.
        """
        current_node: BinaryNode | None = self.root
        last_accessed: BinaryNode | None = None
        cost: int = 0

        while current_node:
            cost += 1
            if key == current_node.key:
                last_accessed = current_node
                self._splay(current_node)
                break
            elif key < current_node.key:
                if current_node.left:
                    last_accessed = current_node
                    current_node = current_node.left
                else:
                    self._splay(current_node)
                    current_node = None
            else: # key > current_node.key
                if current_node.right:
                    last_accessed = current_node
                    current_node = current_node.right
                else:
                    self._splay(current_node)
                    current_node = None

        self.total_search_cost += cost
        self.cumulative_search_costs.append(self.total_search_cost)
        self.cumulative_rotations.append(self.total_rotations)
        return last_accessed

    def _splay(self, node: BinaryNode) -> BinaryNode:
        """
        Splay the given node to the root of the splay tree.

        Parameters
        ----------
        node : BinaryNode
            The node to splay to the root.

        Returns
        -------
        BinaryNode
            The node after being splayed to the root.
        """
        while node.parent:
            if not node.parent.parent:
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
            elif node.is_left_child and node.parent.is_right_child:
                self._rotate_right(node.parent)
                self._rotate_left(node.parent)
            else:  # node.is_right_child and node.parent.is_left_child
                self._rotate_left(node.parent)
                self._rotate_right(node.parent)
        return node

    def _rotate_left(self, node: BinaryNode) -> None:
        """
        Perform a left rotation on the given node.

        Parameters
        ----------
        node : BinaryNode
            The node to rotate left.
        """
        self.total_rotations += 1

        right_child = node.right
        if right_child is None:
            return

        node.set_right(right_child.left)
        right_child.parent = node.parent
        if not node.parent:
            self.root = right_child
        elif node == node.parent.left:
            node.parent.set_left(right_child)
        else:
            node.parent.set_right(right_child)
        right_child.set_left(node)

    def _rotate_right(self, node: BinaryNode) -> None:
        """
        Perform a right rotation on the given node.

        Parameters
        ----------
        node : BinaryNode
            The node to rotate right.
        """
        self.total_rotations += 1

        left_child = node.left
        if left_child is None:
            return

        node.set_left(left_child.right)
        left_child.parent = node.parent
        if not node.parent:
            self.root = left_child
        elif node == node.parent.left:
            node.parent.set_left(left_child)
        else:
            node.parent.set_right(left_child)
        left_child.set_right(node)
