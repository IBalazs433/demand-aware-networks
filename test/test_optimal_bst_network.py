from src.networks.bst_network import BinarySearchTreeNetwork
from src.networks.optimal_bst_network import (
    OptimalBinarySearchTreeNetwork,
)
from test.helpers import assert_bst_invariants


def test_is_a_bst_network_with_all_keys():
    keys = list(range(7))
    network = OptimalBinarySearchTreeNetwork(keys, [(0, 6), (1, 4)])

    assert isinstance(network, BinarySearchTreeNetwork)
    assert_bst_invariants(network, keys)


def test_request_sequence_is_processed_during_initialization():
    requests = [(0, 2), (2, 1), (1, 0)]
    network = OptimalBinarySearchTreeNetwork([0, 1, 2], requests)

    assert len(network.cumulative_communication_costs) == len(requests)
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost


def test_keys_are_sorted_before_building():
    requests = [(0, 3), (1, 2), (0, 1)]
    shuffled = OptimalBinarySearchTreeNetwork([2, 0, 3, 1], requests)
    ordered = OptimalBinarySearchTreeNetwork([0, 1, 2, 3], requests)

    assert shuffled.total_communication_cost == ordered.total_communication_cost


def test_has_no_public_insert_search_or_request_methods():
    network = OptimalBinarySearchTreeNetwork([0, 1, 2], [(0, 1)])

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")
