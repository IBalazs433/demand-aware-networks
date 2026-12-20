"""Binary search tree node."""

from __future__ import annotations

from typing import Literal

from .node import Node


class BinaryNode(Node):
    """
    Node of a binary search tree.

    Parameters
    ----------
    key : int
        The identifier of the node.
    parent : BinaryNode | None, default=None
        The parent of the node.
    """

    def __init__(
        self,
        key: int,
        parent: BinaryNode | None = None,
    ) -> None:
        super().__init__(key, parent)

        self.left: BinaryNode | None = None
        self.right: BinaryNode | None = None

    def set_left(self, child: BinaryNode | None) -> None:
        """Set the left child and update the parent references."""
        previous = self.left

        if previous is not None and previous is not child:
            if previous.parent is self:
                previous.parent = None

        self.left = child

        if child is not None:
            child.parent = self

    def set_right(self, child: BinaryNode | None) -> None:
        """Set the right child and update the parent references."""
        previous = self.right

        if previous is not None and previous is not child:
            if previous.parent is self:
                previous.parent = None

        self.right = child

        if child is not None:
            child.parent = self

    def set_child(
        self,
        side: Literal["left", "right"],
        child: BinaryNode | None,
    ) -> None:
        """Set the child on the specified side."""
        if side == "left":
            self.set_left(child)
        elif side == "right":
            self.set_right(child)
        else:
            raise ValueError("side must be 'left' or 'right'")

    @property
    def is_left_child(self) -> bool:
        """Return whether the node is a left child."""
        return self.parent is not None and self.parent.left is self

    @property
    def is_right_child(self) -> bool:
        """Return whether the node is a right child."""
        return self.parent is not None and self.parent.right is self

    def __repr__(self) -> str:
        """Return a string representation of the node."""
        return f"Node(key={self.key})"