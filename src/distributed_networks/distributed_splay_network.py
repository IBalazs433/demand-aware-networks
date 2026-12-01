"""
Class for DiSplayNet, a distributed self-adjusting binary search tree network.
"""

from src.data_structures.splay_tree import SplayTree
from src.distributed_networks.distributed_network import DistributedNetworkMixin
from src.nodes.distributed_node import DistributedNode


class DistributedSplayNetwork(DistributedNetworkMixin, SplayTree):
    """
    A distributed, concurrent splay tree network (DiSplayNet) based on
    Peres et al., "Distributed Self-Adjusting Tree Networks".

    One request arrives per round in sequence order. Endpoints
    form exclusive pairs and move towards their lowest common ancestor (LCA)
    with zig, zig-zig or zig-zag steps. Each round selects disjoint clusters
    from the same topology, giving earlier requests priority, before applying
    the steps and communicating adjacent pairs.

    Parameters
    ----------
    node_keys : iterable of int, optional
        The keys to insert into the network.
    request_seq : iterable of tuple[int, int], optional
        Requests represented as ``(sender_key, receiver_key)`` pairs. The
        index of a request in the sequence is its priority.
    insertion_strategy : {"fixed", "random"}, default="random"
        The strategy for inserting keys into the network.
    seed : int or None, optional
        The random seed used when ``insertion_strategy`` is ``"random"``.

    Attributes
    ----------
    root : DistributedNode or None
        The root node of the network.
    request_seq : list of tuple[int, int]
        The requests processed during initialization.
    communication_cost : int
        Total work: the rotations of all steps plus one per served request.
    cumulative_communication_costs : list of int
        Cumulative work after each request, in request order. A request's
        work is its rotations plus one; requests with equal or missing keys
        cost nothing.
    rounds : int
        Number of rounds needed to serve all requests (the makespan).
    active_requests_per_round : list of int
        Number of requests still running at the start of each round.
    progressed_requests_per_round : list of int
        Number of requests that communicated or executed a step in each round.
    total_rotations : int
        Total number of rotations performed.
    """

    node_class = DistributedNode

    def __init__(
        self,
        node_keys=(),
        request_seq=(),
        insertion_strategy="random",
        seed=None,
    ):
        """
        Initialize the distributed splay network with the given parameters.

        Parameters
        ----------
        node_keys : iterable of int, optional
            The keys to insert into the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        insertion_strategy : {"fixed", "random"}, default="random"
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
        
        self._run_requests()

    def _insert(self, key):
        """
        Insert a key and update the subtree bounds on its path to the root.

        Parameters
        ----------
        key : int
            The key to insert.

        Returns
        -------
        DistributedNode
            The node corresponding to the inserted key.
        """
        node = super()._insert(key)
        ancestor = node
        while ancestor is not None:
            ancestor.update_subtree_bounds()
            ancestor = ancestor.parent
        return node

    @staticmethod
    def _search_child(node, key):
        return node.left if key < node.key else node.right

    def _rotate_left(self, node):
        """
        Perform a left rotation on the given node and update the subtree bounds.

        Parameters
        ----------
        node : DistributedNode
            The node to rotate left.
        """
        super()._rotate_left(node)
        self._update_rotated_bounds(node)

    def _rotate_right(self, node):
        """
        Perform a right rotation on the given node and update the subtree bounds.

        Parameters
        ----------
        node : DistributedNode
            The node to rotate right.
        """
        super()._rotate_right(node)
        self._update_rotated_bounds(node)

    @staticmethod
    def _update_rotated_bounds(node):
        """
        Refresh the bounds of a rotated node and of the node that replaced it.

        Parameters
        ----------
        node : DistributedNode
            The node that was rotated.
        """
        node.update_subtree_bounds()
        node.parent.update_subtree_bounds()

    @staticmethod
    def _subtree_contains(node, key):
        """
        Return True if the key lies in the node's subtree key range.

        Parameters
        ----------
        node : DistributedNode
            The node whose subtree is to be checked.
        key : int
            The key to check.

        Returns
        -------
        bool
            True if the key lies in the node's subtree key range, False otherwise.
        """
        return node.smallest <= key <= node.largest

    def _step(self, node, other, lca):
        """
        Perform a zig, zig-zig or zig-zag step of ``node`` towards the LCA.

        Parameters
        ----------
        node : DistributedNode
            The node being moved.
        other : DistributedNode
            The other endpoint of the step.
        lca : DistributedNode
            The lowest common ancestor of the two nodes.
        """
        parent = node.parent
        if self._is_zig(node, other, lca):
            self._rotate_up(node)
        elif node.is_left_child == parent.is_left_child:
            self._rotate_up(parent)
            self._rotate_up(node)
        else:
            self._rotate_up(node)
            self._rotate_up(node)

    def _rotate_up(self, node):
        """
        Rotate ``node`` over its parent.

        Parameters
        ----------
        node : DistributedNode
            The node to rotate up.
        """
        if node.is_left_child:
            self._rotate_right(node.parent)
        else:
            self._rotate_left(node.parent)
