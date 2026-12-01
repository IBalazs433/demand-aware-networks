import random

import pytest

from src.data_structures.splay_tree import SplayTree
from src.networks.splaynet import SplayNetwork
from test.helpers import assert_bst_invariants, assert_splay_network_counters

KEYS = (3, 1, 5, 0, 2, 4, 6)


def test_is_a_splay_tree_with_all_keys():
    network = SplayNetwork(KEYS)

    assert isinstance(network, SplayTree)
    assert_bst_invariants(network, sorted(KEYS))
    assert network.total_communication_cost == 0
    assert network.total_rotations == 0


def test_request_makes_receiver_right_child_when_sender_is_smaller():
    network = SplayNetwork(KEYS, [(0, 6)])

    assert network.root.key == 0
    assert network.root.right.key == 6
    assert network.root.right.parent is network.root
    assert network.total_rotations == 5
    assert_splay_network_counters(network, 1)


def test_request_makes_receiver_left_child_when_sender_is_larger():
    network = SplayNetwork(KEYS, [(6, 0)])

    assert network.root.key == 6
    assert network.root.left.key == 0
    assert network.root.left.parent is network.root
    assert network.total_rotations == 5
    assert_splay_network_counters(network, 1)


@pytest.mark.parametrize(("sender", "receiver"), [(3, 2), (2, 3)])
def test_request_handles_ancestor_and_descendant_nodes(sender, receiver):
    network = SplayNetwork(KEYS, [(sender, receiver)])

    assert network.root.key == sender
    assert receiver in {
        child.key for child in (network.root.left, network.root.right)
        if child is not None
    }


def test_request_replaces_lca_without_restructuring_above_it():
    network = SplayNetwork((4, 3, 1, 0, 2), [(0, 2)])

    assert network.root.key == 4
    assert network.root.left.key == 3
    assert network.root.left.left.key == 0
    assert network.root.left.left.right.key == 2
    assert network.root.left.left.right.parent is network.root.left.left


def test_cumulative_costs_and_request_seq():
    requests = [(0, 6), (3, 1), (2, 4), (6, 0)]
    network = SplayNetwork(KEYS, requests)

    assert network.request_seq == requests
    assert_splay_network_counters(network, len(requests))


@pytest.mark.parametrize("seed", range(5))
def test_random_requests_keep_bst_invariants_and_make_pairs_adjacent(seed):
    rng = random.Random(seed)
    keys = list(range(20))
    requests = [tuple(rng.sample(keys, 2)) for _ in range(40)]
    network = SplayNetwork(keys, requests)

    assert_bst_invariants(network, keys)
    assert_splay_network_counters(network, len(requests))

    sender, receiver = next(r for r in reversed(requests) if r[0] != r[1])
    last = SplayNetwork(keys, requests)
    sender_node = last._search(sender)
    receiver_node = last._search(receiver)
    assert receiver_node.parent is sender_node or sender_node.parent is receiver_node


def test_random_insertion_is_reproducible():
    first = SplayNetwork(range(10), [(0, 9)], insertion_strategy="random", seed=1)
    second = SplayNetwork(range(10), [(0, 9)], insertion_strategy="random", seed=1)

    assert first.total_rotations == second.total_rotations


def test_has_no_public_insert_search_or_request_methods():
    network = SplayNetwork(KEYS)

    assert not hasattr(network, "insert")
    assert not hasattr(network, "request")
