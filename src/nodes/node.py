"""
Class representing a generic node.
"""

from __future__ import annotations


class Node:
    """
    Class representing a generic node.

    Parameters
    ----------
    key : int
        The identifier of the node.
    parent : Node | None, default=None
        The parent of the node.

    Attributes
    ----------
    _key : int
        The identifier of the node.

    Properties
    ----------
    key : int
        The key of the node.
    parent : Node | None
        The parent of the node.
    """

    def __init__(
        self,
        key: int,
        parent: Node | None = None,
    ) -> None:
        """
        Initialize a new Node.
        """
        self._key = key
        self._parent = parent

    def __repr__(self) -> str:
        """
        Return a string representation of the node.
        """
        return f"Node(key={self.key})"

    @property
    def key(self) -> int:
        """
        Get the key of the node.
        """
        return self._key

    @property
    def parent(self) -> Node | None:
        """
        Get the parent of the node.
        """
        return self._parent

    @parent.setter
    def parent(self, value: Node | None) -> None:
        self._parent = value
