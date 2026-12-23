"""Sequential binary SplayNet with separate communication and rotation costs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import BinarySplayTree
from ..nodes import BinaryNode


class BinarySplayTreeNetwork(BinarySplayTree):
    """
    Bring each pair of distinct endpoints together by double-splaying.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered sender and receiver pairs processed after construction.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Use the supplied insertion order or shuffle it before insertion.
    seed : int or None, default=None
        Seed used for random construction.

    Attributes
    ----------
    root : BinaryNode or None
        Current network root.
    request_seq : list[tuple[int, int]]
        Requests supplied to the constructor.
    total_communication_cost : int
        One unit per successful request between distinct endpoints.
    cumulative_communication_costs : list[int]
        Running communication cost after each request.
    total_rotations : int
        Number of individual rotations across both splays.
    cumulative_rotations : list[int]
        Running rotation count after each request.

    Methods
    -------
    _search(key)
        Locate an endpoint without splaying it.
    _lca(key1, key2)
        Return the lowest common ancestor node.
    _splay_from_to(node, target)
        Promote a node up to a specified parent boundary.
    _request(sender_key, receiver_key)
        Promote the sender, then make the receiver its child.

    Notes
    -----
    Add the communication and rotation counters for the experimental
    total cost. Even for adjacent endpoints, the sender is promoted
    if the receiver was its parent.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        insertion_strategy: Literal["fixed", "random"] = "fixed",
        seed: int | None = None,
    ) -> None:
        """Build the initial BST and process requests sequentially."""
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys=node_keys, insertion_strategy=insertion_strategy, seed=seed
        )
        self.total_communication_cost = 0
        self.cumulative_communication_costs: list[int] = []
        for sender, receiver in self.request_seq:
            self._request(sender, receiver)

    def _search(self, key: int) -> BinaryNode | None:
        """
        Locate an endpoint without changing the tree or cost counters.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        BinaryNode or None
            Matching node, or None if absent.
        """
        node = self.root
        while node is not None and node.key != key:
            node = node.left if key < node.key else node.right
        return node

    def _lca(self, key1: int, key2: int) -> BinaryNode | None:
        """
        Locate the lowest common ancestor of two present keys.

        Parameters
        ----------
        key1, key2 : int
            Endpoint identifiers.

        Returns
        -------
        BinaryNode or None
            First node on the common search path lying in the closed
            key interval, or None if the path ends before reaching it.
        """
        lo, hi = sorted((key1, key2))
        node = self.root
        while node is not None and not lo <= node.key <= hi:
            node = node.left if hi < node.key else node.right
        return node

    def _request(
        self, sender_key: int, receiver_key: int
    ) -> tuple[BinaryNode | None, BinaryNode | None]:
        """
        Serve a request within the subtree rooted at the original LCA.

        Parameters
        ----------
        sender_key, receiver_key : int
            Sender and receiver identifiers, respectively.

        Returns
        -------
        tuple[BinaryNode or None, BinaryNode or None]
            Located endpoints in request order. Missing endpoints appear
            as None.

        Notes
        -----
        The sender replaces the LCA. The receiver then becomes a child
        of the sender. A self-request or missing endpoint costs zero
        and leaves the topology unchanged. Both histories advance once.
        """
        sender = self._search(sender_key)
        receiver = self._search(receiver_key)
        if sender is not None and receiver is not None and sender is not receiver:
            lca = self._lca(sender_key, receiver_key)
            if lca is None:
                raise RuntimeError("Present endpoints must have a common ancestor")
            self._splay_from_to(sender, lca.parent)
            self._splay_from_to(receiver, sender)
            self.total_communication_cost += 1

        self.cumulative_communication_costs.append(self.total_communication_cost)
        self.cumulative_rotations.append(self.total_rotations)
        return sender, receiver

    def _splay_from_to(
        self, node: BinaryNode | None, target: BinaryNode | None
    ) -> None:
        """
        Promote a node until its parent is the target.

        Parameters
        ----------
        node : BinaryNode or None
            Node to promote. None or the target itself requires no work.
        target : BinaryNode or None
            Ancestor that stays above the rebuilt subtree, or None to
            promote the node to the network root.

        Notes
        -----
        If the grandparent is the target, a single rotation finishes
        the splay. A double rotation would cross the boundary.
        """
        if node is None or node is target:
            return
        while node.parent is not target:
            parent = node.parent
            if parent is None:
                raise ValueError("target must be an ancestor of node")
            grandparent = parent.parent
            if grandparent is target or grandparent is None:
                if node.is_left_child:
                    self._rotate_right(parent)
                else:
                    self._rotate_left(parent)
            elif node.is_left_child and parent.is_left_child:
                self._rotate_right(grandparent)
                self._rotate_right(parent)
            elif node.is_right_child and parent.is_right_child:
                self._rotate_left(grandparent)
                self._rotate_left(parent)
            elif node.is_left_child:
                self._rotate_right(parent)
                self._rotate_left(grandparent)
            else:
                self._rotate_left(parent)
                self._rotate_right(grandparent)
