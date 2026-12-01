"""
Class representing a generic node.
"""

class Node:
    """
    Class representing a generic node.

    Attributes
    ----------
    _key : int
        The identifier of the node.

    Properties
    ----------
    key : int
        The key of the node.
    parent : "Node" | None
        The parent of the node.
    """

    def __init__(
        self,
        key: int,
        parent:"Node" | None = None,
    ) -> None:
        """
        Initialize a new Node.
        """
        self._key = key
        self._parent = parent

    @property
    def key(self) -> int:
        """
        Get the key of the node.
        """
        return self._key

    @property
    def parent(self) -> "Node" | None:
        """
        Get the parent of the node.
        """
        return self._parent

    @parent.setter
    def parent(self, value: "Node" | None) -> None:
        self._parent = value
