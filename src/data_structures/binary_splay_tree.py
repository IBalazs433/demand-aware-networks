"""Binary splay tree with separate search and rotation costs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..nodes import BinaryNode
from .binary_search_tree import BinarySearchTree


class BinarySplayTree(BinarySearchTree):
    """
    Move each successfully accessed node to the root by rotations.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1.
    access_seq : Iterable[int], default=()
        Sequence of accesses to existing identifiers.
    insertion_strategy : {"fixed", "random"}, default="random"
        Use the supplied insertion order or shuffle the keys before insertion.
    seed : int or None, default=None
        Seed used to reproduce the initial random tree.

    Attributes
    ----------
    root : BinaryNode or None
        Current root, or None for an empty tree.
    total_search_cost : int
        Number of nodes visited across all searches before splaying.
    cumulative_search_costs : list[int]
        Running search cost after each access.
    total_rotations : int
        Number of individual rotations. A double rotation contributes two.
    cumulative_rotations : list[int]
        Running rotation count after each access, including root accesses.

    Methods
    -------
    _search(key)
        Find a node and splay it to the root.
    _splay(node)
        Choose single or double rotations from the current parent links.
    _rotate_left(node)
        Promote the right child of a node.
    _rotate_right(node)
        Promote the left child of a node.

    Notes
    -----
    Construction uses ordinary BST insertion. A successful search at
    depth d visits d + 1 nodes and performs d rotations. After m successful
    searches, total_search_cost equals total_rotations + m, provided no
    additional rotations were performed outside those searches.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        access_seq: Iterable[int] = (),
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
    ) -> None:
        """Initialize rotation counters before the base class processes accesses."""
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
        Record the search cost, then splay the matching node.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        BinaryNode or None
            New root on success. A missing key returns None and leaves
            the topology unchanged.

        Notes
        -----
        Each call appends one entry to both cumulative histories, even
        when the rotation count remains unchanged.
        """
        node = super()._search(key)
        if node is not None:
            self._splay(node)
        self.cumulative_rotations.append(self.total_rotations)
        return node

    def _splay(self, node: BinaryNode) -> BinaryNode:
        """
        Promote a node until it has no parent.

        Parameters
        ----------
        node : BinaryNode
            Node belonging to this tree.

        Returns
        -------
        BinaryNode
            The same node, now at the root.

        Notes
        -----
        With two ancestors, use zig-zig for matching child directions
        and zig-zag for opposite directions, including their mirror cases.
        A single rotation suffices when the parent is the root.
        """
        while node.parent is not None:
            parent = node.parent
            grandparent = parent.parent
            if grandparent is None:
                if node.is_left_child:
                    self._rotate_right(parent)
                else:
                    self._rotate_left(parent)
            elif node.is_left_child and parent.is_left_child:
                self._rotate_right(grandparent)
                self._rotate_right(parent)
            elif node.is_right_child and parent.is_right_child:
                self._rotate_left(grandparent)
                self._rotate_left(parent)
            elif node.is_left_child and parent.is_right_child:
                self._rotate_right(parent)
                self._rotate_left(grandparent)
            else:
                self._rotate_left(parent)
                self._rotate_right(grandparent)
        return node

    def _rotate_left(self, node: BinaryNode) -> None:
        """
        Rotate left around a node and promote its right child.

        Parameters
        ----------
        node : BinaryNode
            Root of the subtree to rotate.

        Notes
        -----
        The promoted child's left subtree becomes the right subtree
        of the original node. The rotation preserves the in-order sequence.
        If the right child is absent, the tree and counter stay unchanged.
        """
        child = node.right
        if child is None:
            return

        parent = node.parent
        node.set_right(child.left)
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
        """
        Rotate right around a node and promote its left child.

        Parameters
        ----------
        node : BinaryNode
            Root of the subtree to rotate.

        Notes
        -----
        The promoted child's right subtree becomes the left subtree
        of the original node. The rotation preserves the in-order sequence.
        If the left child is absent, the tree and counter stay unchanged.
        """
        child = node.left
        if child is None:
            return

        parent = node.parent
        node.set_left(child.right)
        if parent is None:
            self.root = child
            child.parent = None
        elif parent.left is node:
            parent.set_left(child)
        else:
            parent.set_right(child)

        child.set_right(node)
        self.total_rotations += 1
