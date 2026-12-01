"""
Class representing a k-ary Search Tree Network.
"""

from ..data_structures.kary_tree import KaryTree


class KaryTreeNetwork(KaryTree):
    """
    A k-ary search tree network evaluated over a request sequence.

    After initialization, the network will have all the keys inserted and
    the request sequence processed.

    Parameters
    ----------
    node_keys : iterable of int, optional
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int], optional
        Requests represented as ``(sender_key, receiver_key)`` pairs.
    k : int, default=3
        The maximum number of children per node.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for building the network.
    seed : int or None, optional
        The random seed used when ``insertion_strategy`` is ``"random"``.
    tree_choice : list of list of tuple, optional
        The DP choices for fixed tree construction.
    split_choice : list of list of tuple, optional
        The DP split choices for fixed tree construction.

    Attributes
    ----------
    root : KaryNode or None
        The root node of the network.
    total_communication_cost : int
        Total path length of successful requests.
    cumulative_communication_costs : list of int
        Cumulative communication cost after each request.
    """

    def __init__(
        self,
        node_keys=(),
        request_seq=(),
        k=3,
        insertion_strategy="random",
        seed=None,
        tree_choice=None,
        split_choice=None,
    ):
        """
        Initialize the k-ary search tree network.

        Parameters
        ----------
        node_keys : iterable of int, optional
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        k : int, default=3
            The maximum number of children per node.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for building the network.
        seed : int or None, optional
            The random seed used when ``insertion_strategy`` is ``"random"``.
        tree_choice : list of list of tuple, optional
            The DP choices for fixed tree construction.
        split_choice : list of list of tuple, optional
            The DP split choices for fixed tree construction.
        """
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
        self.cumulative_communication_costs = []

        for sender_key, receiver_key in self.request_seq:
            self._request(sender_key, receiver_key)

    def _find_node_and_depth(self, key):
        """
        Return the node containing the key and its depth, or None and the
        depth where the key would be if it is absent.

        Parameters
        ----------
        key : int
            The key to find in the network.

        Returns
        -------
        int
            The depth of the node containing the key, or the depth where the key would be if not found.
        """
        current_node = self.root
        depth = 0

        while current_node is not None and current_node.key != key:
            current_node = current_node.children[current_node.child_index_for(key)]
            depth += 1

        return current_node, depth

    def _find_node_depth(self, key):
        """Return the depth of the node or of the position where it would be."""
        _, depth = self._find_node_and_depth(key)
        return depth

    def _request(self, sender_key, receiver_key):
        """
        Process one request and return its path length, or None if either key is absent.

        Parameters
        ----------
        sender_key : int
            The key of the sender node.
        receiver_key : int
            The key of the receiver node.

        Returns
        -------
        int or None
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

    def _lca(self, key1, key2):
        """
        Return the depth of the lowest common ancestor for two keys.

        Parameters
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        int
            The depth of the lowest common ancestor, or the depth where the paths diverge if not found.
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
