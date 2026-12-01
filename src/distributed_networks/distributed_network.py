"""
Shared round-based request processing for distributed splay networks.
"""

from itertools import accumulate

from src.nodes.distributed_node import NodeState


class DistributedNetworkMixin:
    """
    Round-based centralized simulation of the DiSplayNet protocol.

    One request arrives per round in sequence order. Endpoint pairings
    persist until communication completes. Each round
    selects all candidate clusters from the same topology, resolves conflicts
    by request priority, applies the disjoint steps, and then communicates
    adjacent paired endpoints. The sender wins ties between the endpoints of
    the same request. The simulation does not model individual messages.

    Attributes
    ----------
    rounds : int
        The number of rounds that have been processed.
    active_requests_per_round : list of int
        The number of active requests in each round.
    progressed_requests_per_round : list of int
        The number of requests that progressed in each round.
    cumulative_communication_costs : list of int
        The cumulative communication costs for each request.
    total_communication_cost : int
        The total communication cost for all requests.
    """

    def _run_requests(self):
        """
        Serve all requests and set the cost and round attributes.

        This method initializes the round counter, tracks active and progressed requests per round,
        serves all requests using the `_serve_requests` method, and computes the cumulative and total
        communication costs.
        """
        self.rounds = 0
        self.active_requests_per_round = []
        self.progressed_requests_per_round = []
        request_costs = self._serve_requests()
        self.cumulative_communication_costs = list(accumulate(request_costs))
        self.total_communication_cost = sum(request_costs)

    def _serve_requests(self):
        """
        Run rounds until every request is served and return the cost of each request.

        Returns
        -------
        list of int
            The communication cost for each request.
        """
        # Initialize request costs and pending requests for the simulation.
        request_costs = [0] * len(self.request_seq)
        pending = []
        all_endpoints = set()

        # Mark the round in which each request arrives
        # Reverse the pending requests to facilitate efficient popping from the end.
        for index, (sender_key, receiver_key) in enumerate(self.request_seq):
            sender = self._search(sender_key)
            receiver = self._search(receiver_key)
            pending.append((index, (sender, receiver)))
            all_endpoints.update((sender, receiver))
        pending.reverse()

        # Initialize the active and paired request dictionaries.
        active = {}
        paired = {}

        while active or pending:
            self.rounds += 1
            if pending and pending[-1][0] + 1 == self.rounds:
                index, endpoints = pending.pop()
                active[index] = endpoints
            self.active_requests_per_round.append(len(active))

            # Track the requests that have progressed in this round.
            progressed = set()
            for node in all_endpoints:
                node.state = NodeState.PASSIVE

            busy = {node for pair in paired.values() for node in pair}
            choices = {}
            for index, pair in sorted(active.items()):
                if index not in paired:
                    for node in pair:
                        choices.setdefault(node, index)
            for index, pair in sorted(active.items()):
                if (
                    index not in paired
                    and busy.isdisjoint(pair)
                    and all(choices[node] == index for node in pair)
                ):
                    paired[index] = pair
                    busy.update(pair)

            # Determine which requests are waiting and which are climbing.
            candidates = []
            waiting = {}
            for index, (sender, receiver) in sorted(paired.items()):
                if self._adjacent(sender, receiver):
                    waiting[sender] = waiting[receiver] = index
                    continue
                lca = self._lca(sender, receiver)
                for order, (node, other) in enumerate(
                    ((sender, receiver), (receiver, sender))
                ):
                    if node is lca:
                        self._set_state(node, NodeState.WAITING)
                        waiting[node] = index
                    else:
                        self._set_state(node, NodeState.CLIMBING)
                        cluster = self._cluster(node, other, lca)
                        candidates.append((index, order, node, other, lca, cluster))

            # Determine the preferred candidate for each node based on the order of requests and clusters.
            preferences = {}
            for index, order, _, _, _, cluster in candidates:
                for node in cluster:
                    priority = (index, order)
                    if node not in preferences or priority < preferences[node]:
                        preferences[node] = priority

            # Determine which candidates are accepted based on node preferences and waiting status.
            accepted = []
            for candidate in candidates:
                index, order, _, _, _, cluster = candidate
                if all(
                    preferences[node] == (index, order)
                    and (node not in waiting or waiting[node] >= index)
                    for node in cluster
                ):
                    accepted.append(candidate)

            # Execute the accepted candidates and update the request costs and progressed set.
            for index, _, node, other, lca, _ in accepted:
                rotations_before = self.total_rotations
                self._step(node, other, lca)
                request_costs[index] += self.total_rotations - rotations_before
                progressed.add(index)


            # Process the paired requests that are ready for communication.
            for index, (sender, receiver) in list(paired.items()):
                if self._adjacent(sender, receiver):
                    sender.state = receiver.state = NodeState.COMMUNICATING
                    request_costs[index] += 1
                    progressed.add(index)
                    del active[index]
                    del paired[index]
                else:
                    lca = self._lca(sender, receiver)
                    for node in (sender, receiver):
                        node.state = (
                            NodeState.WAITING if node is lca else NodeState.CLIMBING
                        )

            self.progressed_requests_per_round.append(len(progressed))

        return request_costs

    def _search(self, key):
        """
        Find a node without changing the tree or its search costs.
        
        Parameters
        ----------
        key : int
            The key of the node to search for.

        Returns
        -------
        Node or None
            The node with the specified key, or None if not found.
        """
        node = self.root
        while node is not None and node.key != key:
            node = self._search_child(node, key)
        return node

    @staticmethod
    def _set_state(node, state):
        """
        Set the state for the highest priority request; lower ones do not override it.

        Parameters
        ----------
        node : Node
            The node whose state is to be set.
        state : NodeState
            The state to set for the node.
        """
        if node.state is NodeState.PASSIVE:
            node.state = state

    @staticmethod
    def _adjacent(node1, node2):
        """
        Return True if the nodes are linked.

        Parameters
        ----------
        node1 : Node
            The first node.
        node2 : Node
            The second node.

        Returns
        -------
        bool
            True if the nodes are linked, False otherwise.
        """
        return node1.parent is node2 or node2.parent is node1

    def _lca(self, node1, node2):
        """
        Return the lowest common ancestor, found with node-local information.

        Parameters
        ----------
        node1 : Node
            The first node.
        node2 : Node
            The second node.

        Returns
        -------
        Node
            The lowest common ancestor of the two nodes.
        """
        current_node = node1
        while not self._subtree_contains(current_node, node2.key):
            current_node = current_node.parent
        return current_node

    @staticmethod
    def _is_zig(node, other, lca):
        """
        Return True if the step is a single (semi-)rotation.

        A node never moves above the other endpoint. Otherwise it replaces the LCA.

        Parameters
        ----------
        node : Node
            The node being moved.
        other : Node
            The other endpoint of the step.
        lca : Node
            The lowest common ancestor of the two nodes.

        Returns
        -------
        bool
            True if the step is a single (semi-)rotation, False otherwise.
        """
        parent = node.parent
        return parent is lca or (parent.parent is lca and lca is other)

    def _cluster(self, node, other, lca):
        """
        Return the nodes whose child links change in the step of ``node``.

        Parameters
        ----------
        node : Node
            The node being moved.
        other : Node
            The other endpoint of the step.
        lca : Node
            The lowest common ancestor of the two nodes.

        Returns
        -------
        list of Node
            The nodes whose child links change in the step of ``node``.
        """
        parent = node.parent
        grandparent = parent.parent
        if self._is_zig(node, other, lca):
            members = (node, parent, grandparent)
        else:
            members = (node, parent, grandparent, grandparent.parent)
        return [member for member in members if member is not None]
