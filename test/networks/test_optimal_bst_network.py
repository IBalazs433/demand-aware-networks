from src.networks import (
    BinaryOptimalTreeNetwork,
    BinaryTreeNetwork,
)
from test.helpers import assert_bst_invariants


def test_is_a_bst_network_with_all_keys():
    keys = list(range(7))
    network = BinaryOptimalTreeNetwork(keys, [(0, 6), (1, 4)])

    assert isinstance(network, BinaryTreeNetwork)
    assert_bst_invariants(network, keys)


def test_request_sequence_is_processed_during_initialization():
    requests = [(0, 2), (2, 1), (1, 0)]
    network = BinaryOptimalTreeNetwork([0, 1, 2], requests)

    assert len(network.cumulative_communication_costs) == len(requests)
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost


def test_keys_are_sorted_before_building():
    requests = [(0, 3), (1, 2), (0, 1)]
    shuffled = BinaryOptimalTreeNetwork([2, 0, 3, 1], requests)
    ordered = BinaryOptimalTreeNetwork([0, 1, 2, 3], requests)

    assert shuffled.total_communication_cost == ordered.total_communication_cost


def test_has_no_public_insert_search_or_request_methods():
    network = BinaryOptimalTreeNetwork([0, 1, 2], [(0, 1)])

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")
