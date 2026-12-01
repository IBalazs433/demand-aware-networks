"""
Class representing a binary tree node.
"""

from .node import Node

class BinaryNode(Node):
    """
    Class representing a binary tree node.

    Attributes
    ----------
    _key : any
        The value stored in the node.
    parent : BinaryNode, optional
        The parent of the node (default is None).
    left : BinaryNode, optional
        The left child of the node (default is None).
    right : BinaryNode, optional
        The right child of the node (default is None).

    Properties
    ----------
    key
        The value stored in the node.
    is_left_child
        Returns True if the node is a left child of its parent.
    is_right_child
        Returns True if the node is a right child of its parent.
    """

    def __init__(self, key, parent=None):
        """
        Initialize a new BinaryNode.

        Parameters
        ----------
        key : any
            The value to be stored in the node.
        parent : BinaryNode, optional
            The parent of the node (default is None).
        """
        super().__init__(key, parent)
        self.left = None
        self.right = None

    def __repr__(self):
        """
        Return a string representation of the node.
        """
        return f"Node(key={self.key})"

    @property
    def key(self):
        """
        Return the value stored in the node.
        """
        return self._key
    
    @property
    def is_left_child(self):
        """
        Return True if the node is a left child of its parent.
        """
        return self.parent is not None and self.parent.left is self

    @property
    def is_right_child(self):
        """
        Return True if the node is a right child of its parent.
        """
        return self.parent is not None and self.parent.right is self