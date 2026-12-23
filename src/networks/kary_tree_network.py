"""Static k-ary networks with communication costs measured in edges."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from ..data_structures.kary_search_tree import KArySearchTree, SplitChoice, TreeChoices
from ..nodes.kary_node import KAryNode


class KAryTreeNetwork(KArySearchTree):
    """
    Serve pairwise requests on a fixed k-ary search tree.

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
        Sum of distances in edges between the endpoints.
    cumulative_communication_costs : list[int]
        Running communication cost after each request.

    Methods
    -------
    _find_node_and_depth(key)
        Find a node and its depth without charging search costs.
    _find_node_depth(key)
        Return only the depth.
    _lca(key1, key2)
        Find the last shared node on the two search paths.
    _request(sender_key, receiver_key)
        Record the distance between two endpoints.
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

    def _find_node_and_depth(self, key: int) -> tuple[KAryNode | None, int]:
        """
        Follow the routing array at each visited node.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        tuple[KAryNode or None, int]
            Matching node and its depth, with the root at depth zero.
            A missing key yields None and the depth of the empty position.
        """
        node = self.root
        depth = 0
        while node is not None and node.key != key:
            node = node.children[node.child_index_for(key)]
            depth += 1
        return node, depth

    def _find_node_depth(self, key: int) -> int:
        """
        Return the depth reached by a search.

        Parameters
        ----------
        key : int
            Identifier to locate.

        Returns
        -------
        int
            Depth of the matching node or empty child position.
        """
        return self._find_node_and_depth(key)[1]

    def _lca(self, key1: int, key2: int) -> tuple[KAryNode | None, int]:
        """
        Follow the common search path until an endpoint or a fork.

        Parameters
        ----------
        key1, key2 : int
            Identifiers assumed to exist in the network.

        Returns
        -------
        tuple[KAryNode or None, int]
            Lowest common ancestor and its depth. Reaching an empty
            position yields None and its depth.
        """
        node = self.root
        depth = 0
        while node is not None:
            if node.key in (key1, key2):
                break
            slot = node.child_index_for(key1)
            if slot != node.child_index_for(key2):
                break
            node = node.children[slot]
            depth += 1
        return node, depth

    def _request(self, sender_key: int, receiver_key: int) -> int | None:
        """
        Charge the unique path between the two endpoints.

        Parameters
        ----------
        sender_key, receiver_key : int
            Sender and receiver identifiers, respectively.

        Returns
        -------
        int or None
            Distance in edges, or None for a missing endpoint. The latter
            leaves the total unchanged and still advances the history.

        Notes
        -----
        Subtract twice the LCA depth to exclude the common part of the
        two paths from the root. A self-request costs zero.
        """
        sender, ds = self._find_node_and_depth(sender_key)
        receiver, dr = self._find_node_and_depth(receiver_key)
        distance = None
        if sender is not None and receiver is not None:
            _, depth = self._lca(sender_key, receiver_key)
            distance = ds + dr - 2 * depth
            self.total_communication_cost += distance
        self.cumulative_communication_costs.append(self.total_communication_cost)
        return distance
