"""
Class for SplayNet, a self-adjusting binary search tree network.
"""

from src.data_structures.splay_tree import SplayTree


class SplayNetwork(SplayTree):
    """
    A splay tree network based on Sleator and Tarjan's splay tree and
    Chen Avin and Stefan Schmid's SplayNet.

    After initialization, the Splay Tree will have all the keys inserted and 
    the access sequence processed.

    Parameters
    ----------
    node_keys : iterable of int
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int], optional
        Requests represented as ``(sender_key, receiver_key)`` pairs.
    insertion_strategy : {"fixed", "random"}, default="fixed"
        The strategy for inserting keys into the network.
    seed : int or None, optional
        The random seed used when ``insertion_strategy`` is ``"random"``.

    Attributes
    ----------
    root : Node or None
        The root node of the network.
    total_communication_cost : int
        The total communication cost after processing all requests.
    cumulative_communication_costs : list of int
        Cumulative communication cost after each request.
    total_rotations : int
        Total number of rotations performed during splay operations.
    cumulative_rotations : list of int
        Cumulative number of rotations performed after each request.
    """

    def __init__(
        self,
        node_keys=(),
        request_seq=(),
        insertion_strategy="fixed",
        seed=None,
    ):
        """
        Initialize the Splay Network.

        Parameters
        ----------
        node_keys : iterable of int, optional
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        insertion_strategy : {"fixed", "random"}, default="fixed"
            The strategy for inserting keys into the network.
        seed : int or None, optional
            The random seed used when ``insertion_strategy`` is ``"random"``.
        """
        self.request_seq = list(request_seq)

        super().__init__(
            node_keys=node_keys,
            insertion_strategy=insertion_strategy,
            seed=seed,
        )

        self.total_communication_cost = 0
        self.cumulative_communication_costs = []
        self.total_rotations = 0
        self.cumulative_rotations = []

        for sender_key, receiver_key in self.request_seq:
            self._request(sender_key, receiver_key)

    def _search(self, key):
        """
        Return the node for ``key``, or None if it is absent.

        Parameters
        ----------
        key : int
            The key to search for.

        Returns
        -------
        Node or None
            The node containing the key, or None if it is absent.
        """
        current_node = self.root

        while current_node is not None:
            if current_node.key == key:
                break
            if key < current_node.key:
                current_node = current_node.left
            else:
                current_node = current_node.right

        return current_node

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
            The cost of processing the request, or None if the keys are equal or either key is absent.
        """
        lca_node = self._lca(sender_key, receiver_key)
        sender_node = self._search(sender_key)
        receiver_node = self._search(receiver_key)

        self._splay_from_to(sender_node, lca_node.parent)
        self._splay_from_to(receiver_node, sender_node)
        
        self.total_communication_cost += 1  # One for the request itself
        self.cumulative_communication_costs.append(self.total_communication_cost)
        self.cumulative_rotations.append(self.total_rotations)

        return sender_node, receiver_node

    def _lca(self, key1, key2):
        """
        Return the lowest common ancestor of two keys, or None if the tree is empty.

        Parameters
        ----------
        key1 : int
            The first key.
        key2 : int
            The second key.

        Returns
        -------
        Node or None
            The lowest common ancestor node, or None if the tree is empty.
        """
        current_node = self.root

        while current_node:
            if key1 < current_node.key and key2 < current_node.key:
                current_node = current_node.left
            elif key1 > current_node.key and key2 > current_node.key:
                current_node = current_node.right
            else:
                break
            
        return current_node

    def _splay_from_to(self, node, target):
        """
        Splay ``node`` towards ``target`` without rotating past the target's
        subtree boundary.

        Parameters
        ----------
        node : Node
            The node to be splayed.
        target : Node or None
            The node whose child ``node`` should become, or None for the root.
        """
        while target not in (node, node.parent):
            if node.parent is None:
                break
            if target is not None and node.parent.parent == target:
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else:
                    self._rotate_left(node.parent)
            elif node.parent.parent is None:
                if node.is_left_child:
                    self._rotate_right(node.parent)
                else:
                    self._rotate_left(node.parent)
            elif node.is_left_child and node.parent.is_left_child:
                self._rotate_right(node.parent.parent)
                self._rotate_right(node.parent)
            elif node.is_right_child and node.parent.is_right_child:
                self._rotate_left(node.parent.parent)
                self._rotate_left(node.parent)
            elif node.is_right_child and node.parent.is_left_child:
                self._rotate_left(node.parent)
                self._rotate_right(node.parent)
            else: # node is left child and parent is right child
                self._rotate_right(node.parent)
                self._rotate_left(node.parent)
