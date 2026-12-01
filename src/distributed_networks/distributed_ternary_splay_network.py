"""
Class for DiSplayNet on ternary trees, a distributed self-adjusting 3-ary search tree network.
"""

from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.distributed_networks.distributed_network import DistributedNetworkMixin
from src.nodes.distributed_ternary_node import DistributedTernaryNode


class DistributedTernarySplayNetwork(DistributedNetworkMixin, TernarySplayTree):
    """
    A distributed, concurrent ternary splay tree network.

    It combines the concurrent request processing of DiSplayNet (Peres et al.,
    "Distributed Self-Adjusting Tree Networks") with the 3-(semi-)splay steps
    of the ternary splay network.

    One request arrives per round in sequence order. Endpoints
    form exclusive pairs and move towards their lowest common ancestor (LCA)
    with 3-semi-splay or 3-splay steps. Each round selects disjoint clusters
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
        The strategy for building the initial network.
    seed : int or None, optional
        The random seed used when ``insertion_strategy`` is ``"random"``.
    tree_choice : list of list of tuple, optional
        The DP choices for fixed tree construction.
    split_choice : list of list of tuple, optional
        The DP split choices for fixed tree construction.

    Attributes
    ----------
    root : DistributedTernaryNode or None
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
        Total rotation units: one per semi-splay and two per full splay.
    """

    node_class = DistributedTernaryNode

    def __init__(
        self,
        node_keys=(),
        request_seq=(),
        insertion_strategy="random",
        seed=None,
        tree_choice=None,
        split_choice=None,
    ):
        """
        Initialize the distributed ternary splay network.

        Parameters
        ----------
        node_keys : iterable of int
            The keys of the nodes in the network.
        request_seq : iterable of tuple[int, int], optional
            Requests represented as ``(sender_key, receiver_key)`` pairs.
        insertion_strategy : {"fixed", "random"}, default="random"
            The strategy for building the initial network.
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
            insertion_strategy=insertion_strategy,
            seed=seed,
            tree_choice=tree_choice,
            split_choice=split_choice,
        )
        self._run_requests()

    @staticmethod
    def _search_child(node, key):
        """
        Return the child of the given node that should be followed to reach the specified key.

        Parameters
        ----------
        node : DistributedTernaryNode
            The node whose child is to be determined.
        key : int
            The key to be located in the subtree.

        Returns
        -------
        DistributedTernaryNode
            The child node that should be followed to reach the specified key.
        """
        return node.children[node.child_index_for(key)]

    @staticmethod
    def _subtree_contains(node, key):
        """
        Return True if routing from the node reaches the key.

        Parameters
        ----------
        node : DistributedTernaryNode
            The node whose subtree is to be checked.
        key : int
            The key to check.

        Returns
        -------
        bool
            True if routing from the node reaches the key, False otherwise.
        """
        return node.routes_to(key)

    def _step(self, node, other, lca):
        """
        Perform a 3-semi-splay or a 3-splay step of ``node`` towards the LCA.

        Parameters
        ----------
        node : DistributedTernaryNode
            The node being moved.
        other : DistributedTernaryNode
            The other endpoint of the step.
        lca : DistributedTernaryNode
            The lowest common ancestor of the two nodes.
        """
        if self._is_zig(node, other, lca):
            self._three_semi_splay(node)
        else:
            self._three_splay(node)
