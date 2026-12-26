import random

import pytest

from src.data_structures import BinarySplayTree
from src.networks import BinarySplayTreeNetwork
from test.helpers import assert_bst_invariants, assert_splay_network_counters

KEYS = (3, 1, 5, 0, 2, 4, 6)


def test_is_a_splay_tree_with_all_keys():
    network = BinarySplayTreeNetwork(KEYS)

    assert isinstance(network, BinarySplayTree)
    assert_bst_invariants(network, sorted(KEYS))
    assert network.total_communication_cost == 0
    assert network.total_rotations == 0


def test_absent_key_request_is_free_and_does_not_rotate():
    network = BinarySplayTreeNetwork(KEYS, [(0, 99)])

    assert network.total_communication_cost == 0
    assert network.total_rotations == 0
    assert network.cumulative_communication_costs == [0]
    assert network.cumulative_rotations == [0]


def test_request_makes_receiver_right_child_when_sender_is_smaller():
    network = BinarySplayTreeNetwork(KEYS, [(0, 6)])

    assert network.root.key == 0
    assert network.root.right.key == 6
    assert network.root.right.parent is network.root
    assert network.total_rotations == 5
    assert_splay_network_counters(network, 1)


def test_request_makes_receiver_left_child_when_sender_is_larger():
    network = BinarySplayTreeNetwork(KEYS, [(6, 0)])

    assert network.root.key == 6
    assert network.root.left.key == 0
    assert network.root.left.parent is network.root
    assert network.total_rotations == 5
    assert_splay_network_counters(network, 1)


@pytest.mark.parametrize(("sender", "receiver"), [(3, 2), (2, 3)])
def test_request_handles_ancestor_and_descendant_nodes(sender, receiver):
    network = BinarySplayTreeNetwork(KEYS, [(sender, receiver)])

    assert network.root.key == sender
    assert receiver in {
        child.key for child in (network.root.left, network.root.right)
        if child is not None
    }


def test_request_replaces_lca_without_restructuring_above_it():
    network = BinarySplayTreeNetwork((4, 3, 1, 0, 2), [(0, 2)])

    assert network.root.key == 4
    assert network.root.left.key == 3
    assert network.root.left.left.key == 0
    assert network.root.left.left.right.key == 2
    assert network.root.left.left.right.parent is network.root.left.left


def test_cumulative_costs_and_request_seq():
    requests = [(0, 6), (3, 1), (2, 4), (6, 0)]
    network = BinarySplayTreeNetwork(KEYS, requests)

    assert network.request_seq == requests
    assert_splay_network_counters(network, len(requests))
    assert network.average_service_cost == network.total_service_cost / len(requests)
    assert network.average_restructuring_cost == (
        network.total_restructuring_cost / len(requests)
    )
    assert network.average_communication_cost == (
        network.total_communication_cost / len(requests)
    )
    assert network.total_work == network.num_single_steps + network.num_double_steps
    assert network.average_work == network.total_work / len(requests)
    assert network.cumulative_work[-1] == network.total_work


@pytest.mark.parametrize("seed", range(5))
def test_random_requests_keep_bst_invariants_and_make_pairs_adjacent(seed):
    rng = random.Random(seed)
    keys = list(range(20))
    requests = [tuple(rng.sample(keys, 2)) for _ in range(40)]
    network = BinarySplayTreeNetwork(keys, requests)

    assert_bst_invariants(network, keys)
    assert_splay_network_counters(network, len(requests))

    sender, receiver = next(r for r in reversed(requests) if r[0] != r[1])
    last = BinarySplayTreeNetwork(keys, requests)
    sender_node = last._search(sender)
    receiver_node = last._search(receiver)
    assert receiver_node.parent is sender_node or sender_node.parent is receiver_node


def test_random_insertion_is_reproducible():
    first = BinarySplayTreeNetwork(range(10), [(0, 9)], insertion_strategy="random", seed=1)
    second = BinarySplayTreeNetwork(range(10), [(0, 9)], insertion_strategy="random", seed=1)

    assert first.total_rotations == second.total_rotations


def test_has_no_public_insert_search_or_request_methods():
    network = BinarySplayTreeNetwork(KEYS)

    assert not hasattr(network, "insert")
    assert not hasattr(network, "request")
