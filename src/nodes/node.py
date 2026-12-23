"""Common node interface."""

from __future__ import annotations


class Node:
    """
    Store a node identifier and a mutable reference to its parent.

    Parameters
    ----------
    key : int
        Fixed identifier of the node.
    parent : Node | None, default=None
        Parent of the node, or None for a root.

    Attributes
    ----------
    _key : int
        Fixed identifier of the node.
    _parent : Node or None
        Parent reference, initially supplied by the caller.

    Properties
    ----------
    key
        Return the fixed identifier of the node.
    parent
        Return the current parent reference.

    Notes
    -----
    Assigning a parent changes only this reference. Subclasses manage child
    links.
    """

    def __init__(self, key: int, parent: Node | None = None) -> None:
        """
        Initialize the Node instance.
        """
        self._key = key
        self._parent = parent

    def __repr__(self) -> str:
        """
        Return a string representation of the node.

        Returns
        -------
        str
            A description of the node.
        """
        return f"Node(key={self.key})"

    @property
    def key(self) -> int:
        """
        Return the fixed identifier of the node.

        Returns
        -------
        int
            The node identifier.
        """
        return self._key

    @property
    def parent(self) -> Node | None:
        """
        Return the current parent reference.

        Returns
        -------
        Node | None
            The parent, or None for a root.
        """
        return self._parent

    @parent.setter
    def parent(self, value: Node | None) -> None:
        """
        Update the parent reference.

        Parameters
        ----------
        value : Node | None
            New parent reference.
        """
        self._parent = value
