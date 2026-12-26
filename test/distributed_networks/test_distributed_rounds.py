from itertools import product

import pytest

from src.distributed_networks.distributed_kary_splay_network import (
    DistributedKArySplayTreeNetwork,
)
from src.distributed_networks.distributed_splay_network import DistributedBinarySplayTreeNetwork
from src.nodes import NodeState
from test.helpers import assert_bst_invariants


BALANCED_KEYS = (7, 3, 11, 1, 5, 9, 13, 0, 2, 4, 6, 8, 10, 12, 14)


def test_node_states_match_paper():
    assert {state.value for state in NodeState} == {
        "passive", "climbing", "waiting", "communicating",
    }


@pytest.mark.parametrize(
    ("network_class", "kwargs"),
    [
        (DistributedBinarySplayTreeNetwork, {}),
        (DistributedKArySplayTreeNetwork, {"k": 3}),
    ],
)
def test_distributed_work_and_makespan_metrics(network_class, kwargs):
    network = network_class(range(8), [(0, 7), (1, 6)], seed=1, **kwargs)

    assert network.total_work == network.total_steps
    assert network.total_work == network.num_single_steps + network.num_double_steps
    assert network.average_work == network.total_work / network.num_requests
    assert network.makespan == network.rounds
    assert network.throughput == network.total_service_cost / network.rounds
    assert network.average_steps_per_round == network.total_work / network.rounds
    assert network.cumulative_work[-1] == network.total_work


def children(node):
    if hasattr(node, "children"):
        return tuple(node.children)
    return node.left, node.right


def topology(root):
    result = {}
    pending = [root]
    while pending:
        node = pending.pop()
        if node is None:
            continue
        links = children(node)
        routing = tuple(getattr(node, "routing_keys", ()))
        result[node] = (links, routing)
        pending.extend(links)
    return result


def traced_network(base):
    class TracedNetwork(base):
        def __init__(self, *args, **kwargs):
            self.candidates = []
            self.steps = []
            self.step_states = []
            super().__init__(*args, **kwargs)

        def _cluster(self, node, other, lca):
            cluster = super()._cluster(node, other, lca)
            self.candidates.append(
                (self.rounds, node, other, lca, tuple(cluster), topology(self.root))
            )
            return cluster

        def _step(self, node, other, lca):
            before = topology(self.root)
            self.step_states.append((self.rounds, node, other, other.state))
            super()._step(node, other, lca)
            self.steps.append((self.rounds, node, before, topology(self.root)))

    return TracedNetwork


def test_both_endpoints_plan_from_the_same_round_start_tree():
    network = traced_network(DistributedBinarySplayTreeNetwork)(
        BALANCED_KEYS, [(1, 13)], insertion_strategy="fixed",
    )
    candidates = [entry for entry in network.candidates if entry[0] == 1]

    assert [(node.key, lca.key) for _, node, _, lca, _, _ in candidates] == [
        (1, 7), (13, 7),
    ]
    assert candidates[0][-1] == candidates[1][-1]
    assert [node.key for round_, node, _, _ in network.steps if round_ == 1] == [1]


def test_waiting_endpoint_blocks_lower_priority_without_blocking_its_partner():
    keys = (
        15, 7, 23, 3, 11, 19, 27, 1, 5, 9, 13, 17, 21, 25, 29,
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    )
    network = traced_network(DistributedBinarySplayTreeNetwork)(
        keys, [(15, 0), (19, 27)], insertion_strategy="fixed",
    )
    candidates = [entry for entry in network.candidates if entry[0] == 2]
    partner_cluster = next(cluster for _, node, _, _, cluster, _ in candidates if node.key == 0)
    lower_clusters = [
        cluster for _, node, _, _, cluster, _ in candidates if node.key in (19, 27)
    ]

    assert 15 in {node.key for node in partner_cluster}
    assert len(lower_clusters) == 2
    assert all(15 in {node.key for node in cluster} for cluster in lower_clusters)
    assert [node.key for round_, node, _, _ in network.steps if round_ == 2] == [0]
    assert network.total_communication_cost == network.total_rotations + 2


@pytest.mark.parametrize("pair", [(7, 0), (0, 7)])
def test_partner_can_step_through_its_waiting_endpoint(pair):
    network = traced_network(DistributedBinarySplayTreeNetwork)(
        BALANCED_KEYS, [pair], insertion_strategy="fixed",
    )
    _, node, other, state = network.step_states[0]
    cluster = network.candidates[0][4]

    assert (node.key, other.key, state.value) == (0, 7, "waiting")
    assert other in cluster
    assert network.rounds == 1
    assert network.total_communication_cost == network.total_rotations + 1


def test_pairings_exclude_shared_endpoints_and_use_mutual_priority():
    network = DistributedBinarySplayTreeNetwork(
        range(4), [(0, 1), (1, 2), (2, 3)], insertion_strategy="fixed",
    )

    assert network.active_requests_per_round == [1, 1, 1]
    assert network.progressed_requests_per_round == [1, 1, 1]
    assert network.total_communication_cost == 3


def test_request_arriving_at_busy_endpoint_waits_until_pair_finishes():
    network = traced_network(DistributedBinarySplayTreeNetwork)(
        BALANCED_KEYS, [(0, 14), (0, 2)],
        insertion_strategy="fixed",
    )
    assert network.active_requests_per_round == [1, 2, 2, 2, 1, 1]
    assert [(round_, node.key, other.key) for round_, node, other, _ in network.step_states] == [
        (1, 0, 14), (2, 0, 14), (3, 14, 0), (4, 14, 0),
        (5, 2, 0), (6, 2, 0),
    ]


def test_overlapping_clusters_prefer_the_older_request():
    network = traced_network(DistributedBinarySplayTreeNetwork)(
        BALANCED_KEYS, [(1, 13), (0, 2)], insertion_strategy="fixed",
    )
    second_round = [entry for entry in network.candidates if entry[0] == 2]
    older_cluster = set(second_round[0][4])
    assert len(second_round) == 3
    assert any(older_cluster.intersection(entry[4]) for entry in second_round[1:])
    assert [node.key for round_, node, _, _ in network.steps if round_ == 2] == [13]


def test_disjoint_requests_both_step_in_the_second_round():
    network = traced_network(DistributedBinarySplayTreeNetwork)(
        BALANCED_KEYS, [(0, 2), (12, 14)], insertion_strategy="fixed",
    )
    assert [node.key for round_, node, _, _ in network.steps if round_ == 2] == [2, 12]
    assert network.progressed_requests_per_round[1] == 2


@pytest.mark.parametrize(
    ("network_class", "kwargs"),
    [
        (DistributedBinarySplayTreeNetwork, {}),
        (DistributedKArySplayTreeNetwork, {"k": 4}),
    ],
)
def test_valid_requests_keep_their_sequence_positions(network_class, kwargs):
    probe = network_class(range(8), seed=2, **kwargs)
    child = next(node for node in children(probe.root) if node is not None)
    pair = (probe.root.key, child.key)
    network = network_class(range(8), [pair, pair, pair], seed=2, **kwargs)
    assert network.active_requests_per_round == [1, 1, 1]
    assert network.progressed_requests_per_round == [1, 1, 1]
    assert network.cumulative_communication_costs == [1, 2, 3]
    assert network.total_rotations == 0
    assert not hasattr(network, "arrival_times")


@pytest.mark.parametrize(
    ("network_class", "kwargs", "pair", "active", "progressed"),
    [
        (DistributedBinarySplayTreeNetwork, {}, (0, 4), [1, 2, 1], [1, 1, 1]),
        (
            DistributedKArySplayTreeNetwork,
            {"k": 4},
            (0, 3),
            [1, 2, 2, 1],
            [1, 1, 1, 1],
        ),
    ],
)
def test_new_request_arrives_while_earlier_request_is_active(
    network_class, kwargs, pair, active, progressed,
):
    network = network_class(range(31), [pair, pair], seed=2, **kwargs)

    assert network.active_requests_per_round == active
    assert network.progressed_requests_per_round == progressed
    assert network.total_communication_cost == network.total_rotations + 2


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize(
    ("network_class", "kwargs"),
    [
        (DistributedBinarySplayTreeNetwork, {}),
        (DistributedKArySplayTreeNetwork, {"k": 2}),
        (DistributedKArySplayTreeNetwork, {"k": 3}),
        (DistributedKArySplayTreeNetwork, {"k": 5}),
    ],
)
def test_clusters_are_disjoint_and_cover_changed_child_links(network_class, kwargs, seed):
    network = traced_network(network_class)(
        range(31), [(0, 30), (5, 21), (3, 17), (8, 25), (0, 14)],
        seed=seed, **kwargs,
    )
    for round_ in range(1, network.rounds + 1):
        candidates = [entry for entry in network.candidates if entry[0] == round_]
        if candidates:
            snapshot = candidates[0][-1]
            assert all(entry[-1] == snapshot for entry in candidates)
        claimed = set()
        for step_round, node, before, after in network.steps:
            if step_round != round_:
                continue
            cluster = next(
                set(entry[4]) for entry in candidates if entry[1] is node
            )
            assert claimed.isdisjoint(cluster)
            claimed.update(cluster)
            changed = {member for member in before if before[member] != after[member]}
            assert changed <= cluster

    assert network.total_communication_cost == network.total_rotations + 5


@pytest.mark.parametrize(
    ("network_class", "kwargs"),
    [
        (DistributedBinarySplayTreeNetwork, {}),
        (DistributedKArySplayTreeNetwork, {"k": 4}),
    ],
)
def test_duplicate_adjacent_requests_do_not_communicate_in_the_same_round(
    network_class, kwargs,
):
    probe = network_class(range(12), seed=1, **kwargs)
    child = next(node for node in children(probe.root) if node is not None)
    request = (probe.root.key, child.key)
    network = network_class(range(12), [request, request], seed=1, **kwargs)

    assert network.active_requests_per_round == [1, 1]
    assert network.progressed_requests_per_round == [1, 1]
    assert network.total_communication_cost == 2


@pytest.mark.parametrize(
    ("network_class", "kwargs"),
    [
        (DistributedBinarySplayTreeNetwork, {}),
        (DistributedKArySplayTreeNetwork, {"k": 2}),
        (DistributedKArySplayTreeNetwork, {"k": 3}),
        (DistributedKArySplayTreeNetwork, {"k": 5}),
    ],
)
def test_exhaustive_small_concurrent_requests(network_class, kwargs):
    keys = range(4)
    pairs = [(sender, receiver) for sender, receiver in product(keys, repeat=2)
             if sender != receiver]
    for requests in product(pairs, repeat=2):
        network = network_class(
            keys, requests, seed=1, **kwargs,
        )
        if network_class is DistributedBinarySplayTreeNetwork:
            assert_bst_invariants(network, keys)
        nodes = topology(network.root)
        assert {node.key for node in nodes} == set(keys)
        assert all(
            child.parent is node
            for node in nodes for child in children(node) if child is not None
        )
        assert all(network._search(key).key == key for key in keys)
        assert network.total_communication_cost == network.total_rotations + sum(
            sender != receiver for sender, receiver in requests
        )
        assert all(
            progressed > 0
            for active, progressed in zip(
                network.active_requests_per_round,
                network.progressed_requests_per_round,
            )
            if active
        )
