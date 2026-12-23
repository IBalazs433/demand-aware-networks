"""Binary nodes with cached subtree bounds."""

from __future__ import annotations

from .binary_node import BinaryNode
from .distributed_states import NodeState


class DistributedBinaryNode(BinaryNode):
    """
    Store a binary search tree node and its current endpoint role.

    Parameters
    ----------
    key : int
        Unique identifier of the node.
    parent : DistributedBinaryNode or None, default=None
        Parent reference, or None for a root.

    Attributes
    ----------
    left, right : DistributedBinaryNode or None
        Child references inherited from BinaryNode.
    smallest, largest : int
        Inclusive extrema of the subtree, including this node.
    state : NodeState
        Endpoint role, initially passive.

    Methods
    -------
    update_subtree_bounds()
        Refresh the extrema using the current children.
    """

    def __init__(
        self, key: int, parent: DistributedBinaryNode | None = None
    ) -> None:
        """Initialize a passive leaf with a singleton range."""
        super().__init__(key, parent)
        self.smallest = self.largest = self.key
        self.state = NodeState.PASSIVE

    def __repr__(self) -> str:
        """Return the node type and identifier."""
        return f"DistributedBinaryNode(key={self.key})"

    def update_subtree_bounds(self) -> None:
        """
        Recompute both bounds in constant time.

        Notes
        -----
        Refresh the children first. In a BST the minimum is either in
        the left subtree or at this node. The maximum is symmetric.
        """
        self.smallest = self.left.smallest if self.left else self.key
        self.largest = self.right.largest if self.right else self.key
