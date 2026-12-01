"""
Class for k-ary Splay Network, a self-adjusting k-ary search tree network.
"""

from ..data_structures.kary_splay_tree import KarySplayTree


class KarySplayNetwork(KarySplayTree):
    """
    A self-adjusting k-ary search tree network evaluated over a request sequence.

    Each distinct successful request restructures the tree so the sender is
    above the lowest common ancestor and the receiver becomes a direct child
    of the sender.

    Parameters
    ----------
    node_keys : iterable of int, optional
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int], optional
        Requests represented as ``(sender_key, receiver_key)`` pairs.
    k : int, default=3
        The maximum number of children per node.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for building the initial network.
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
        Total successful-request communication and restructuring cost.
    cumulative_communication_costs : list of int
        Cumulative communication cost after each request.
    total_rotations : int
        Total number of k-ary splay rebuilds.
    cumulative_rotations : list of int
        Cumulative number of rebuilds after each request.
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
        Initialize the k-ary splay network with the given keys and requests.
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
        self.total_rotations = 0
        self.cumulative_rotations = []

        for sender_key, receiver_key in self.request_seq:
            self._request(sender_key, receiver_key)

    def _search(self, key):
        """
        Return the node containing ``key`` without restructuring, or None if absent.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        KaryNode or None
            The node containing the key, or None if not found.
        """
        current_node = self.root

        while current_node is not None:
            if current_node.key == key:
                return current_node
            current_node = current_node.children[current_node.child_index_for(key)]

        return None
    
    def _request(self, sender_key, receiver_key):
        """
        Process one request and return its cost (one plus the rotations it
        performed), or None if the keys are equal or either key is absent.

        Parameters
        ----------
        sender_key : int
            The key of the sender node.
        receiver_key : int
            The key of the receiver node.

        Returns
        -------
        int or None
            The cost of the request, or None if the keys are equal or either key is absent.
        """
        lca_node = self._lca(sender_key, receiver_key)
        sender_node = self._search(sender_key)
        receiver_node = self._search(receiver_key)

        self._splay_from_to(sender_node, lca_node.parent)
        self._splay_from_to(receiver_node, sender_node)

        self.total_communication_cost += 1 
        self.cumulative_communication_costs.append(self.total_communication_cost)
        self.cumulative_rotations.append(self.total_rotations)

        return sender_node, receiver_node

    def _lca(self, key1, key2):
        """
        Return the lowest common ancestor without restructuring,
        or ``None`` if either key is absent.

        Parameterss
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        Node or None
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

    def _splay_from_to(self, node, target):
        """
        Splay ``node`` until it is the target's child.

        Parameters
        ----------
        node : Node
            The node to splay.
        target : Node
            The target node that should become the parent of ``node``.
        """
        while node.parent is not target:
            if node.parent is None:
                raise ValueError("The target is not an ancestor of the node.")
            if node.parent.parent is target:
                self._k_semi_splay(node)
            else:
                self._k_splay(node)
