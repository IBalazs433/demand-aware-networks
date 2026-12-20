"""
Class for k-ary splay tree networks.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import KArySplayTree, SplitChoice, TreeChoices
from ..nodes import KAryNode


class KArySplayTreeNetwork(KArySplayTree):
    """
    Class representing a self-adjusting k-ary splay tree network.

    After initialization, all keys are inserted and the request sequence is
    processed.

    Each successful request restructures the tree so the sender is above the
    lowest common ancestor and the receiver becomes a direct child.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.
    k : int, default=3
        The maximum number of children per node.
    insertion_strategy : Literal["fixed", "random"], default="random"
        The strategy for building the initial network.
    seed : int | None, default=None
        The random seed used when insertion_strategy is "random".
    tree_choice : TreeChoices | None, default=None
        Dynamic-programming choices for fixed construction.
    split_choice : SplitChoice | None, default=None
        Dynamic-programming split choices for fixed construction.

    Attributes
    ----------
    root : KAryNode | None
        The root node of the network.
    request_seq : list[tuple[int, int]]
        The processed request sequence.
    total_communication_cost : int
        Total communication and restructuring cost.
    cumulative_communication_costs : list[int]
        Cumulative communication cost after each request.
    total_rotations : int
        Total number of k-ary splay rebuilds.
    cumulative_rotations : list[int]
        Cumulative rebuild counts after each request.

    Methods
    -------
    _search(key)
        Search for a key without restructuring.
    _request(sender_key, receiver_key)
        Process one request and restructure the network.
    _lca(key1, key2)
        Return the lowest common ancestor of two keys.
    _splay_from_to(node, target)
        Splay a node until it is the target's child.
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
        """
        Initialize a new k-ary splay tree network.
        """
        self.request_seq: list[tuple[int, int]] = list(request_seq)

        if k < 1:
            raise ValueError("k must be at least 1")

        super().__init__(
            node_keys=node_keys,
            k=k,
            insertion_strategy=insertion_strategy,
            seed=seed,
            tree_choice=tree_choice,
            split_choice=split_choice,
        )

        self.total_communication_cost: int = 0
        self.cumulative_communication_costs: list[int] = []
        self.total_rotations: int = 0
        self.cumulative_rotations: list[int] = []

        for sender_key, receiver_key in self.request_seq:
            self._request(sender_key, receiver_key)

    def _search(self, key: int) -> KAryNode | None:
        """
        Return the node containing a key without restructuring.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        KAryNode | None
            The node containing the key, or None if not found.
        """
        current_node = self.root

        while current_node is not None:
            if current_node.key == key:
                return current_node
            current_node = current_node.children[current_node.child_index_for(key)]

        return None
    
    def _request(
        self,
        sender_key: int,
        receiver_key: int,
    ) -> tuple[KAryNode | None, KAryNode | None]:
        """
        Process one request and return the sender and receiver nodes.

        Parameters
        ----------
        sender_key : int
            The key of the sender node.
        receiver_key : int
            The key of the receiver node.

        Returns
        -------
        tuple[KAryNode | None, KAryNode | None]
            The sender and receiver nodes.
        """
        lca_node = self._lca(sender_key, receiver_key)
        sender_node = self._search(sender_key)
        receiver_node = self._search(receiver_key)

        if lca_node is None or sender_node is None or receiver_node is None:
            self.cumulative_communication_costs.append(self.total_communication_cost)
            self.cumulative_rotations.append(self.total_rotations)
            return sender_node, receiver_node

        self._splay_from_to(sender_node, lca_node.parent)
        self._splay_from_to(receiver_node, sender_node)

        self.total_communication_cost += 1 
        self.cumulative_communication_costs.append(self.total_communication_cost)
        self.cumulative_rotations.append(self.total_rotations)

        return sender_node, receiver_node

    def _lca(
        self,
        key1: int,
        key2: int,
    ) -> KAryNode | None:
        """
        Return the lowest common ancestor without restructuring.

        Parameters
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        KAryNode | None
            The lowest common ancestor node, or None if either key is absent.
        """
        node1 = self._search(key1)
        node2 = self._search(key2)
        if node1 is None or node2 is None:
            return None

        ancestors = set()
        current_node = node1
        while current_node is not None:
            ancestors.add(current_node)
            current_node = current_node.parent

        current_node = node2
        while current_node not in ancestors:
            current_node = current_node.parent

        return current_node

    def _splay_from_to(
        self,
        node: KAryNode | None,
        target: KAryNode | None,
    ) -> None:
        """
        Splay node until it is the target's child.

        Parameters
        ----------
        node : KAryNode | None
            The node to splay.
        target : KAryNode | None
            The target node that should become the parent of node.
        """
        while node.parent is not target:
            if node.parent is None:
                raise ValueError("The target is not an ancestor of the node.")
            if node.parent.parent is target:
                self._k_semi_splay(node)
            else:
                self._k_splay(node)
