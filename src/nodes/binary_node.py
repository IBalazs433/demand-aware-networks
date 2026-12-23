"""Binary search tree node."""

from __future__ import annotations

from typing import Literal

from .node import Node


class BinaryNode(Node):
    """
    Represent a binary tree node with a fixed identifier.

    Parameters
    ----------
    key : int
        Identifier of the node.
    parent : BinaryNode or None, default=None
        Initial parent reference. The caller sets the corresponding child link.

    Attributes
    ----------
    left : BinaryNode or None
        Left child, or None if the position is empty.
    right : BinaryNode or None
        Right child, or None if the position is empty.

    Properties
    ----------
    key : int
        Identifier inherited from Node.
    parent : BinaryNode or None
        Current parent, or None at the root.
    is_left_child : bool
        Whether the parent's left link points to this node.
    is_right_child : bool
        Whether the parent's right link points to this node.

    Methods
    -------
    set_left(child)
        Replace the left child and update parent references.
    set_right(child)
        Replace the right child and update parent references.
    set_child(side, child)
        Choose the child position by name.

    Notes
    -----
    When moving a subtree, the caller must also replace the link from
    its former parent. The setters do not check the search property.
    """

    def __init__(
        self,
        key: int,
        parent: BinaryNode | None = None,
    ) -> None:
        """Initialize both child positions as empty."""
        super().__init__(key, parent)
        self.left: BinaryNode | None = None
        self.right: BinaryNode | None = None

    def set_left(self, child: BinaryNode | None) -> None:
        """
        Replace the left child and update its parent reference.

        Parameters
        ----------
        child : BinaryNode or None
            Root of the new left subtree, or None to clear the link.

        Notes
        -----
        The previous child's parent is cleared only if it still points
        to this node. This preserves links already updated by a rotation.
        """
        previous = self.left
        if previous is not None and previous is not child:
            if previous.parent is self:
                previous.parent = None

        self.left = child
        if child is not None:
            child.parent = self

    def set_right(self, child: BinaryNode | None) -> None:
        """
        Replace the right child and update its parent reference.

        Parameters
        ----------
        child : BinaryNode or None
            Root of the new right subtree, or None to clear the link.

        Notes
        -----
        The previous child's parent is cleared only if it still points
        to this node. This preserves links already updated by a rotation.
        """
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
        """
        Replace the child on the specified side.

        Parameters
        ----------
        side : {"left", "right"}
            Child position to update.
        child : BinaryNode or None
            Subtree root to attach, or None to clear the position.

        Raises
        ------
        ValueError
            If the side is neither "left" nor "right".
        """
        if side == "left":
            self.set_left(child)
        elif side == "right":
            self.set_right(child)
        else:
            raise ValueError("side must be 'left' or 'right'")

    @property
    def is_left_child(self) -> bool:
        """Return True if this node is its parent's left child."""
        return self.parent is not None and self.parent.left is self

    @property
    def is_right_child(self) -> bool:
        """Return True if this node is its parent's right child."""
        return self.parent is not None and self.parent.right is self

    def __repr__(self) -> str:
        """Return a short representation containing the identifier."""
        return f"Node(key={self.key})"
