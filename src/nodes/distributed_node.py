"""
Class representing a node in a distributed binary search tree network.
"""
from .distributed_states import NodeState
from .binary_node import BinaryNode


class DistributedNode(BinaryNode):
    """
    Class representing a node in a distributed binary search tree network.

    Attributes
    ----------
    _key : int
        The value stored in the node.
    parent : DistributedNode | None, default is None
        The parent of the node.
    left : DistributedNode | None, default is None
        The left child of the node.
    right : DistributedNode | None, default is None
        The right child of the node.
    smallest : int
        The smallest key in the node's subtree.
    largest : int
        The largest key in the node's subtree.
    state : NodeState
        The current state of the node.

    Properties
    ----------
    key
        The value stored in the node.
    is_left_child
        Returns True if the node is a left child of its parent.
    is_right_child
        Returns True if the node is a right child of its parent.

    Methods
    -------
    update_subtree_bounds(self)
        Update the smallest and largest keys in the subtree.
    """

    def __init__(
        self,
        key: int,
        parent: "DistributedNode" | None = None
    ) -> None:
        """
        Initialize a distributed node with the given key and optional parent.

        Parameters
        ----------
        key : int
            The value stored in the node.
        parent : DistributedNode | None, default is None
            The parent of the node.
        """
        super().__init__(key, parent)

        self.smallest = self.key
        self.largest = self.key

        self.state = NodeState.PASSIVE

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
