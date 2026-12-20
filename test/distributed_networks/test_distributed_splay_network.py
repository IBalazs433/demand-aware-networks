import random

import pytest

from src.data_structures import BinarySplayTree
from src.distributed_networks.distributed_splay_network import DistributedBinarySplayTreeNetwork
from src.nodes import DistributedBinaryNode
from src.nodes import NodeState
from test.helpers import assert_bst_invariants, bst_nodes

BALANCED_KEYS = (7, 3, 11, 1, 5, 9, 13, 0, 2, 4, 6, 8, 10, 12, 14)


def assert_bounds(network):
    for node in bst_nodes(network.root):
        subtree = bst_nodes(node)
        assert node.smallest == min(n.key for n in subtree)
        assert node.largest == max(n.key for n in subtree)


def random_requests(rng, keys, count):
    return [tuple(rng.sample(keys, 2)) for _ in range(count)]


def test_distributed_binary_node_repr():
    node = DistributedBinaryNode(7)

    assert repr(node) == "DistributedBinaryNode(key=7)"


def test_is_a_splay_tree_of_distributed_nodes_with_bounds():
    network = DistributedBinarySplayTreeNetwork(BALANCED_KEYS)

    assert isinstance(network, BinarySplayTree)
    assert all(isinstance(n, DistributedBinaryNode) for n in bst_nodes(network.root))
    assert_bst_invariants(network, sorted(BALANCED_KEYS))
    assert_bounds(network)
    assert network.rounds == 0
    assert network.total_communication_cost == 0


@pytest.mark.parametrize(
    ("sender", "receiver"),
    [(0, 14), (14, 0), (0, 2), (4, 5), (7, 6), (6, 7), (3, 12)],
)
def test_single_request_makes_endpoints_adjacent(sender, receiver):
    network = DistributedBinarySplayTreeNetwork(BALANCED_KEYS, [(sender, receiver)])
    sender_node = network._search(sender)
    receiver_node = network._search(receiver)

    assert sender_node.parent is receiver_node or receiver_node.parent is sender_node
    assert network.total_communication_cost == network.total_rotations + 1
    assert network.rounds >= 1
    assert_bst_invariants(network, sorted(BALANCED_KEYS))
    assert_bounds(network)


def test_adjacent_request_takes_one_round_without_rotations():
    network = DistributedBinarySplayTreeNetwork(BALANCED_KEYS, [(7, 3)], insertion_strategy="fixed")

    assert network.rounds == 1
    assert network.total_rotations == 0
    assert network.total_communication_cost == 1


def test_independent_requests_are_served_concurrently():
    first = DistributedBinarySplayTreeNetwork(BALANCED_KEYS, [(0, 2)], insertion_strategy="fixed")
    second = DistributedBinarySplayTreeNetwork(BALANCED_KEYS, [(12, 14)], insertion_strategy="fixed")
    both = DistributedBinarySplayTreeNetwork(BALANCED_KEYS, [(0, 2), (12, 14)], insertion_strategy="fixed")

    assert both.total_rotations == first.total_rotations + second.total_rotations
    assert both.rounds == max(first.rounds, 1 + second.rounds)
    assert both.rounds < first.rounds + second.rounds


@pytest.mark.parametrize("seed", range(8))
def test_random_requests_terminate_and_keep_invariants(seed):
    rng = random.Random(seed)
    keys = list(range(30))
    requests = random_requests(rng, keys, 40)
    network = DistributedBinarySplayTreeNetwork(
        keys, requests, insertion_strategy="random", seed=seed
    )
    served = sum(a != b for a, b in requests)

    assert_bst_invariants(network, keys)
    assert_bounds(network)
    assert network.total_communication_cost == network.total_rotations + served
    assert network.rounds <= network.total_rotations + served
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost
    assert len(network.cumulative_communication_costs) == len(requests)


def test_nodes_are_passive_after_the_last_round_starts_over():
    network = DistributedBinarySplayTreeNetwork(BALANCED_KEYS, [(0, 14)])

    assert {n.state for n in bst_nodes(network.root)} <= {
        NodeState.PASSIVE, NodeState.COMMUNICATING,
    }


def test_random_insertion_is_reproducible():
    requests = [(0, 9), (3, 6)]
    first = DistributedBinarySplayTreeNetwork(range(10), requests, insertion_strategy="random", seed=1)
    second = DistributedBinarySplayTreeNetwork(range(10), requests, insertion_strategy="random", seed=1)

    assert first.rounds == second.rounds
    assert first.total_communication_cost == second.total_communication_cost


def test_has_no_public_insert_search_or_request_methods():
    network = DistributedBinarySplayTreeNetwork(BALANCED_KEYS)

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")


def test_requests_enter_the_network_at_their_arrival_round():
    network = DistributedBinarySplayTreeNetwork(
        BALANCED_KEYS, [(7, 3), (0, 2)],
        insertion_strategy="fixed",
    )

    assert network.active_requests_per_round[0] == 1
    assert network.active_requests_per_round[1] == 1
    assert network.rounds >= 2
    assert network.total_communication_cost == network.total_rotations + 2


def test_requests_are_injected_in_order():
    network = DistributedBinarySplayTreeNetwork(
        BALANCED_KEYS, [(0, 14), (12, 14)],
        insertion_strategy="fixed",
    )

    assert network.active_requests_per_round[:2] == [1, 2]
