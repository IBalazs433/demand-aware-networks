"""Sequential k-ary SplayNet."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures.kary_search_tree import SplitChoice, TreeChoices
from ..data_structures.kary_splay_tree import KArySplayTree
from ..nodes.kary_node import KAryNode


class KArySplayTreeNetwork(KArySplayTree):
    """
    Bring each pair of distinct endpoints together by double-splaying.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        Distinct identifiers from 0 to n - 1.
    request_seq : Iterable[tuple[int, int]], default=()
        Ordered pairs of existing sender and receiver identifiers.
    k : int, default=3
        Maximum number of children per node, at least two.
    insertion_strategy : {"fixed", "random"}, default="random"
        Reconstruct a tree from DP choices or sample random partitions.
    seed : int or None, default=None
        Seed used for random construction.
    tree_choice : TreeChoices or None, default=None
        Root indices and child counts required for fixed construction.
    split_choice : SplitChoice or None, default=None
        Forest split positions required for fixed construction.

    Attributes
    ----------
    root : KAryNode or None
        Root of the network, or None for an empty tree.
    request_seq : list[tuple[int, int]]
        Requests supplied to the constructor.
    total_communication_cost : int
        One unit per successful request between distinct endpoints.
    cumulative_communication_costs : list[int]
        Running communication cost after each request.
    total_rotations : int
        One rotation unit per semi-splay and two per full splay.
    cumulative_rotations : list[int]
        Running rotation count after each request.

    Methods
    -------
    _search(key)
        Locate an endpoint without restructuring.
    _lca(key1, key2)
        Return the current lowest common ancestor.
    _splay_from_to(node, target)
        Promote a node up to a parent boundary.
    _request(sender_key, receiver_key)
        Promote the sender and then the receiver.

    Notes
    -----
    Communication and restructuring are recorded separately. Add
    total_communication_cost and total_rotations for the experimental
    total cost. The inherited search counters exclude endpoint lookups.
    """

    def __init__(
        self,
        node_keys: Iterable[int] = (),
        request_seq: Iterable[tuple[int, int]] = (),
        k: int = 3,
        insertion_strategy: Literal["fixed", "random"] = "random",
        seed: int | None = None,
        tree_choice: TreeChoices | None = None,
        split_choice: SplitChoice | None = None,
    ) -> None:
        """Build the network before serving requests in input order."""
        self.request_seq = list(request_seq)
        super().__init__(
            node_keys=node_keys,
            k=k,
            insertion_strategy=insertion_strategy,
            seed=seed,
            tree_choice=tree_choice,
            split_choice=split_choice,
        )
        self.total_communication_cost = 0
        self.cumulative_communication_costs: list[int] = []
        for sender, receiver in self.request_seq:
            self._request(sender, receiver)

    def _search(self, key: int) -> KAryNode | None:
        """
        Locate a node without changing the topology or counters.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        KAryNode or None
            Matching node, or None if absent.
        """
        node = self.root
        while node is not None and node.key != key:
            node = node.children[node.child_index_for(key)]
        return node

    @staticmethod
    def _common_ancestor(first: KAryNode, second: KAryNode) -> KAryNode:
        """
        Find the first shared ancestor using two parent chains.

        Parameters
        ----------
        first, second : KAryNode
            Located endpoints in the same tree.

        Returns
        -------
        KAryNode
            Lowest common ancestor, possibly one of the endpoints.

        Notes
        -----
        Each pointer follows both chains in opposite order. Switching
        chains after passing the root compensates for unequal depths.
        The traversal uses constant auxiliary space.
        """
        a, b = first, second
        while a is not b:
            a = a.parent if a is not None else second
            b = b.parent if b is not None else first
        if a is None:
            raise ValueError("Endpoints belong to different trees")
        return a

    def _lca(self, key1: int, key2: int) -> KAryNode | None:
        """
        Find the LCA without changing the network.

        Parameters
        ----------
        key1, key2 : int
            Endpoint identifiers.

        Returns
        -------
        KAryNode or None
            Lowest common ancestor, or None if either key is missing.
        """
        first, second = self._search(key1), self._search(key2)
        if first is None or second is None:
            return None
        return self._common_ancestor(first, second)

    def _request(
        self, sender_key: int, receiver_key: int
    ) -> tuple[KAryNode | None, KAryNode | None]:
        """
        Move the sender into the original LCA position and the receiver
        directly below the sender.

        Parameters
        ----------
        sender_key, receiver_key : int
            Sender and receiver identifiers, respectively.

        Returns
        -------
        tuple[KAryNode or None, KAryNode or None]
            Located nodes in request order. Missing nodes appear as None.

        Notes
        -----
        A self-request or missing endpoint costs zero and leaves the
        topology unchanged. Each call advances both cumulative histories.
        """
        sender = self._search(sender_key)
        receiver = self._search(receiver_key)
        if sender is not None and receiver is not None and sender is not receiver:
            ancestor = self._common_ancestor(sender, receiver)
            self._splay_from_to(sender, ancestor.parent)
            self._splay_from_to(receiver, sender)
            self.total_communication_cost += 1
        self.cumulative_communication_costs.append(self.total_communication_cost)
        self.cumulative_rotations.append(self.total_rotations)
        return sender, receiver

    def _splay_from_to(
        self, node: KAryNode | None, target: KAryNode | None
    ) -> None:
        """
        Promote a node until its parent is the target.

        Parameters
        ----------
        node : KAryNode or None
            Endpoint to promote. None or the target itself requires no work.
        target : KAryNode or None
            Ancestor above the rebuilt subtree, or None for a root splay.

        Notes
        -----
        Use a semi-splay when a single promotion remains. A full splay
        would otherwise move the endpoint past the requested boundary.
        """
        if node is None or node is target:
            return
        while node.parent is not target:
            if node.parent is None:
                raise ValueError("target must be an ancestor of node")
            if node.parent.parent is target:
                self._k_semi_splay(node)
            else:
                self._k_splay(node)
