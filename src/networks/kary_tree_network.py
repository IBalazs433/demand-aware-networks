"""
Class representing a k-ary tree network.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures import KArySearchTree, SplitChoice, TreeChoices
from ..nodes import KAryNode


class KAryTreeNetwork(KArySearchTree):
    """
    Class representing a k-ary tree network.

    After initialization, all keys are inserted and the request sequence is
    processed.

    Parameters
    ----------
    node_keys : Iterable[int], default=()
        The keys to insert into the network.
    request_seq : Iterable[tuple[int, int]], default=()
        Requests represented as sender and receiver key pairs.
    k : int, default=3
        The maximum number of children per node.
    insertion_strategy : Literal["fixed", "random"], default="random"
        The strategy for building the network.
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
    total_communication_cost : int
        Total path length of successful requests.
    cumulative_communication_costs : list[int]
        Cumulative communication cost after each request.

    Methods
    -------
    _find_node_and_depth(key)
        Find a node and its depth, or the insertion depth of an absent key.
    _find_node_depth(key)
        Return a node's depth or insertion depth.
    _request(sender_key, receiver_key)
        Process one request and return its path length.
    _lca(key1, key2)
        Return the lowest-common-ancestor node and depth.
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
        Initialize a new k-ary tree network.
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

        for sender_key, receiver_key in self.request_seq:
            self._request(sender_key, receiver_key)

    def _find_node_and_depth(
        self,
        key: int,
    ) -> tuple[KAryNode | None, int]:
        """
        Return the node containing the key and its depth, or None and the
        depth where the key would be if it is absent.

        Parameters
        ----------
        key : int
            The key to find in the network.

        Returns
        -------
        tuple[KAryNode | None, int]
            The node containing the key, or None for an absent key, and its depth or insertion depth.
        """
        current_node = self.root
        depth: int = 0

        while current_node is not None and current_node.key != key:
            current_node = current_node.children[current_node.child_index_for(key)]
            depth += 1

        return current_node, depth

    def _find_node_depth(self, key: int) -> int:
        """
        Return a node's depth or the depth of an absent key's insertion position.

        Parameters
        ----------
        key : int
            The key to locate.

        Returns
        -------
        int
            The depth of the node or insertion position.
        """
        _, depth = self._find_node_and_depth(key)
        return depth

    def _request(
        self,
        sender_key: int,
        receiver_key: int,
    ) -> int | None:
        """
        Process one request and return its path length.

        Parameters
        ----------
        sender_key : int
            The key of the sender node.
        receiver_key : int
            The key of the receiver node.

        Returns
        -------
        int | None
            The path length of the request, or None if either key is absent.
        """
        sender_node, sender_depth = self._find_node_and_depth(sender_key)
        receiver_node, receiver_depth = self._find_node_and_depth(receiver_key)

        if sender_node is None or receiver_node is None:
            self.cumulative_communication_costs.append(self.total_communication_cost)
            return None

        _, lca_depth = self._lca(sender_key, receiver_key)
        path_length = sender_depth + receiver_depth - 2 * lca_depth

        self.total_communication_cost += path_length
        self.cumulative_communication_costs.append(self.total_communication_cost)

        return path_length

    def _lca(
        self,
        key1: int,
        key2: int,
    ) -> tuple[KAryNode | None, int]:
        """
        Return the lowest common ancestor node and depth for two keys.

        Parameters
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        tuple[KAryNode | None, int]
            The lowest common ancestor and its depth, or None and the divergence depth.
        """
        current_node = self.root
        depth = 0

        while current_node is not None:
            if current_node.key == key1 or current_node.key == key2:
                return current_node, depth
            child_index1 = current_node.child_index_for(key1)
            child_index2 = current_node.child_index_for(key2)
            if child_index1 != child_index2:
                return current_node, depth
            current_node = current_node.children[child_index1]
            depth += 1

        return None, depth
