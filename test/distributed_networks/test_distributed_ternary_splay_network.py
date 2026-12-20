import random

import pytest

from src.data_structures.ternary_splay_tree import TernarySplayTree
from src.distributed_networks.distributed_ternary_splay_network import (
    DistributedTernarySplayNetwork,
)
from src.nodes.distributed_ternary_node import DistributedTernaryNode
from test.helpers import assert_ternary_invariants, ternary_nodes


def assert_subtrees_routable(network):
    # Routing from a node must reach exactly the keys of its subtree.
    keys = [node.key for node in ternary_nodes(network.root)]
    for node in ternary_nodes(network.root):
        subtree = {n.key for n in ternary_nodes(node)}
        assert {key for key in keys if node.routes_to(key)} == subtree


def assert_valid(network, keys):
    assert_ternary_invariants(network, keys)
    assert_subtrees_routable(network)
    assert {node.key for node in ternary_nodes(network.root)} == set(keys)


def random_requests(rng, keys, count):
    return [tuple(rng.sample(keys, 2)) for _ in range(count)]


def test_is_a_ternary_splay_tree_of_distributed_nodes():
    keys = list(range(15))
    network = DistributedTernarySplayNetwork(keys, seed=1)

    assert isinstance(network, TernarySplayTree)
    assert all(isinstance(n, DistributedTernaryNode) for n in ternary_nodes(network.root))
    assert_valid(network, keys)
    assert network.rounds == 0
    assert network.total_communication_cost == 0
    assert network.total_rotations == 0


@pytest.mark.parametrize("seed", range(10))
def test_single_request_makes_endpoints_adjacent(seed):
    rng = random.Random(seed)
    keys = list(range(30))
    sender, receiver = rng.sample(keys, 2)
    network = DistributedTernarySplayNetwork(keys, [(sender, receiver)], seed=seed)
    a, b = network._search(sender), network._search(receiver)

    assert a.parent is b or b.parent is a
    assert network.total_communication_cost == network.total_rotations + 1
    assert_valid(network, keys)


@pytest.mark.parametrize("seed", range(10))
def test_random_requests_terminate_and_keep_invariants(seed):
    rng = random.Random(seed)
    keys = list(range(40))
    requests = random_requests(rng, keys, 60)
    network = DistributedTernarySplayNetwork(keys, requests, seed=seed)
    served = sum(a != b for a, b in requests)

    assert_valid(network, keys)
    assert network.total_communication_cost == network.total_rotations + served
    assert network.rounds <= network.total_rotations + served
    assert len(network.cumulative_communication_costs) == len(requests)
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost
    assert network.cumulative_communication_costs == sorted(
        network.cumulative_communication_costs
    )


def test_distant_requests_are_served_concurrently():
    keys = list(range(60))
    for seed in range(20):
        probe = DistributedTernarySplayNetwork(keys, seed=seed)
        # Pick two requests whose endpoints sit in different root subtrees.
        first_child, last_child = [c for c in probe.root.children if c is not None][::2][:2]
        pair_a = (min(n.key for n in ternary_nodes(first_child)), max(n.key for n in ternary_nodes(first_child)))
        pair_b = (min(n.key for n in ternary_nodes(last_child)), max(n.key for n in ternary_nodes(last_child)))
        if pair_a[0] == pair_a[1] or pair_b[0] == pair_b[1]:
            continue

        a = DistributedTernarySplayNetwork(keys, [pair_a], seed=seed)
        b = DistributedTernarySplayNetwork(keys, [pair_b], seed=seed)
        both = DistributedTernarySplayNetwork(keys, [pair_a, pair_b], seed=seed)

        assert both.rounds < a.rounds + b.rounds
        return
    pytest.fail("no suitable request pair found")


def test_random_insertion_is_reproducible():
    requests = [(0, 9), (3, 6), (2, 8)]
    first = DistributedTernarySplayNetwork(range(12), requests, seed=1)
    second = DistributedTernarySplayNetwork(range(12), requests, seed=1)

    assert first.rounds == second.rounds
    assert first.total_communication_cost == second.total_communication_cost


def test_has_no_public_insert_search_or_request_methods():
    network = DistributedTernarySplayNetwork(range(10), [(0, 1)], seed=1)

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")


def test_requests_arrive_one_per_round():
    rng = random.Random(0)
    keys = list(range(40))
    requests = random_requests(rng, keys, 30)
    network = DistributedTernarySplayNetwork(keys, requests, seed=0)

    assert_valid(network, keys)
    assert max(network.active_requests_per_round) < 30


def test_progressed_requests_per_round_are_consistent():
    rng = random.Random(2)
    keys = list(range(40))
    requests = random_requests(rng, keys, 30)
    network = DistributedTernarySplayNetwork(keys, requests, seed=2)
    served = sum(a != b for a, b in requests)

    assert len(network.progressed_requests_per_round) == network.rounds
    assert all(
        0 <= progressed <= active
        for progressed, active in zip(
            network.progressed_requests_per_round, network.active_requests_per_round
        )
    )
    assert sum(network.progressed_requests_per_round) >= served
