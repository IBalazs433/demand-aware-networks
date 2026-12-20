"""
Class representing a binary tree node.
"""

from __future__ import annotations

from typing import Literal

from .node import Node


class BinaryNode(Node):
    """
    Class representing a binary tree node.

    Parameters
    ----------
    key : int
        The identifier of the node.
    parent : BinaryNode | None, default=None
        The parent of the node.

    Attributes
    ----------
    _key : int
        The identifier of the node.
    left : BinaryNode | None
        The left child of the node.
    right : BinaryNode | None
        The right child of the node.

    Properties
    ----------
    key : int
        The key of the node.
    parent : BinaryNode | None
        The parent of the node.
    is_left_child : bool
        Whether this node is the left child of its parent.
    is_right_child : bool
        Whether this node is the right child of its parent.

    Methods
    -------
    set_left(child)
        Set the left child and update its parent link.
    set_right(child)
        Set the right child and update its parent link.
    set_child(side, child)
        Set the child on either side and update its parent link.
    """

    def __init__(
        self,
        key: int,
        parent: BinaryNode | None = None,
    ) -> None:
        """
        Initialize a new BinaryNode.
        """
        super().__init__(key, parent)
        self.left: BinaryNode | None = None
        self.right: BinaryNode | None = None

    def set_left(self, child: BinaryNode | None) -> None:
        """
        Set the left child and update the child's parent link.

        Parameters
        ----------
        child : BinaryNode | None
            The node to set as the left child.
        """
        previous = self.left
        if previous is not None and previous is not child and previous.parent is self:
            previous.parent = None

        self.left = child
        if child is not None:
            child.parent = self

    def set_right(self, child: BinaryNode | None) -> None:
        """
        Set the right child and update the child's parent link.

        Parameters
        ----------
        child : BinaryNode | None
            The node to set as the right child.
        """
        previous = self.right
        if previous is not None and previous is not child and previous.parent is self:
            previous.parent = None

        self.right = child
        if child is not None:
            child.parent = self

    def set_child(
        self,
        side: Literal["left", "right"],
        child: BinaryNode | None,
    ) -> None:
        """
        Set a left or right child and update the child's parent link.

        Parameters
        ----------
        side : Literal["left", "right"]
            The side on which to set the child.
        child : BinaryNode | None
            The node to set as the child.
        """
        if side == "left":
            self.set_left(child)
        elif side == "right":
            self.set_right(child)
        else:
            raise ValueError("side must be 'left' or 'right'")

    def __repr__(self) -> str:
        """
        Return a string representation of the node.
        """
        return f"Node(key={self.key})"

    @property
    def is_left_child(self) -> bool:
        """
        Return True if the node is a left child of its parent.
        """
        return self.parent is not None and self.parent.left is self

    @property
    def is_right_child(self) -> bool:
        """
        Return True if the node is a right child of its parent.
        """
        return self.parent is not None and self.parent.right is self
