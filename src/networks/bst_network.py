"""
Class representing a Binary Search Tree (BST) Network.
"""

from ..data_structures.bst import BinarySearchTree


class BinarySearchTreeNetwork(BinarySearchTree):
    """
    A Binary Search Tree Network evaluated over a request sequence.

    After initialization, the network will have all the keys inserted and 
    the request sequence processed.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to be inserted into the network.
    request_seq : iterable of tuple[int, int]
        The request sequence of pairs of sender and receiver keys after insertion.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        Strategy used to determine the insertion order (default is "fixed").
    seed : int or None, optional
        The random seed used when insertion_strategy is "random".

    Attributes
    ----------
    root : Node or None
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
        insertion_strategy="fixed",
        seed=None,
    ):
        """
        Initialize the Binary Search Tree Network.

        Parameters
        ----------
        node_keys : iterable of int, optional
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        insertion_strategy : {"fixed", "random"}, default="fixed"
            The strategy for inserting keys into the BST.
        seed : int or None, optional
            The random seed used when ``insertion_strategy`` is ``"random"``.
        """
        request_seq = list(request_seq)

        super().__init__(
            node_keys=node_keys,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )
        self.total_communication_cost = 0
        self.cumulative_communication_costs = []

        for sender_key, receiver_key in request_seq:
            self._request(sender_key, receiver_key)

    def _find_node_depth(self, key):
        """
        Return the depth of the node containing the key, or the depth where the key would be if not found.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        depth: int
            The depth of the node containing the key, or the depth where the key would be if not found.
        """
        current_node = self.root
        depth = 0

        while current_node:
            if current_node.key == key:
                break
            if key < current_node.key:
                current_node = current_node.left
                depth += 1
            else:
                current_node = current_node.right
                depth += 1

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
        sender_depth = self._find_node_depth(sender_key)
        receiver_depth = self._find_node_depth(receiver_key)
        lca_depth = self._lca(sender_key, receiver_key)

        path_length = sender_depth + receiver_depth - 2 * lca_depth

        self.total_communication_cost += path_length
        self.cumulative_communication_costs.append(self.total_communication_cost)

        return path_length

    def _lca(self, key1, key2):
        """
        Return the depth of the lowest common ancestor of two present keys.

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
            if key1 < current_node.key and key2 < current_node.key:
                current_node = current_node.left
                depth += 1
            elif key1 > current_node.key and key2 > current_node.key:
                current_node = current_node.right
                depth += 1
            else:
                return depth

        return depth
