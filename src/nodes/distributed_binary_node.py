"""
Class representing a node in a distributed binary search tree network.
"""

from __future__ import annotations

from .binary_node import BinaryNode
from .distributed_states import NodeState


class DistributedBinaryNode(BinaryNode):
    """
    Class representing a node in a distributed binary search tree network.

    Parameters
    ----------
    key : int
        The identifier of the node.
    parent : DistributedBinaryNode | None, default=None
        The parent of the node.

    Attributes
    ----------
    _key : int
        The identifier of the node.
    parent : DistributedBinaryNode | None
        The parent of the node.
    left : DistributedBinaryNode | None
        The left child of the node.
    right : DistributedBinaryNode | None
        The right child of the node.
    smallest : int
        The smallest key in the node's subtree.
    largest : int
        The largest key in the node's subtree.
    state : NodeState
        The current state of the node.

    Properties
    ----------
    key : int
        The key of the node.
    is_left_child : bool
        Whether this node is the left child of its parent.
    is_right_child : bool
        Whether this node is the right child of its parent.

    Methods
    -------
    update_subtree_bounds()
        Update the smallest and largest keys in the subtree.
    """

    def __init__(
        self,
        key: int,
        parent: DistributedBinaryNode | None = None,
    ) -> None:
        """
        Initialize a new distributed binary node.
        """
        super().__init__(key, parent)

        self.left: DistributedBinaryNode | None = None
        self.right: DistributedBinaryNode | None = None
        self.smallest: int = self.key
        self.largest: int = self.key
        self.state: NodeState = NodeState.PASSIVE

    def __repr__(self) -> str:
        """
        Return a string representation of the node.
        """
        return f"DistributedBinaryNode(key={self.key})"

    def update_subtree_bounds(self) -> None:
        """
        Update the smallest and largest keys in the subtree.

        This method should be called whenever the subtree structure changes
        to ensure that the smallest and largest keys are correctly maintained.
        """
        self.smallest = self.key
        self.largest = self.key

        if self.left is not None:
            self.smallest = self.left.smallest

        if self.right is not None:
            self.largest = self.right.largest
