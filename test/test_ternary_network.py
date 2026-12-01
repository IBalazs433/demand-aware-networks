from src.networks.ternary_network import TernaryTreeNetwork
from src.networks.optimal_ternary_network import OptimalTernaryTreeNetwork
from src.networks.optimal_bst_network import OptimalBinarySearchTreeNetwork

_build_request_matrix = OptimalBinarySearchTreeNetwork._build_request_matrix


def build(num_nodes, request_seq):
    matrix = _build_request_matrix(num_nodes, request_seq)
    tree_choice, split_choice = OptimalTernaryTreeNetwork._optimal_ternary_network_dp(num_nodes, matrix)
    return TernaryTreeNetwork(
        node_keys=range(num_nodes),
        request_seq=request_seq,
        tree_choice=tree_choice,
        split_choice=split_choice,
    )


def test_random_network_contains_all_keys_and_is_reproducible():
    first = TernaryTreeNetwork(range(10), [(0, 9)], insertion_strategy="random", seed=3)
    second = TernaryTreeNetwork(range(10), [(0, 9)], insertion_strategy="random", seed=3)

    assert all(first._find_node_and_depth(key)[0] is not None for key in range(10))
    assert first.total_communication_cost == second.total_communication_cost


def test_request_costs_match_tree_distances():
    requests = [(0, 6), (3, 4), (2, 5), (6, 0)]
    network = build(7, requests)
    expected = 0
    for sender, receiver in requests:
        _, sender_depth = network._find_node_and_depth(sender)
        _, receiver_depth = network._find_node_and_depth(receiver)
        _, lca_depth = network._lca(sender, receiver)
        expected += sender_depth + receiver_depth - 2 * lca_depth

    assert network.request_seq == requests
    assert network.total_communication_cost == expected
    assert network.cumulative_communication_costs[-1] == expected
    assert len(network.cumulative_communication_costs) == len(requests)


def test_cumulative_costs_are_non_decreasing():
    network = build(8, [(0, 7), (1, 6), (2, 5), (3, 4), (7, 0)])
    costs = network.cumulative_communication_costs

    assert costs == sorted(costs)


def test_lca_is_an_ancestor_of_both_keys():
    network = build(9, [(0, 8)])

    for u in range(9):
        for v in range(9):
            ancestor, depth = network._lca(u, v)
            _, du = network._find_node_and_depth(u)
            _, dv = network._find_node_and_depth(v)
            assert depth <= min(du, dv)
            assert ancestor is not None


def test_has_no_public_insert_search_or_request_methods():
    network = build(3, [(0, 1)])

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")
