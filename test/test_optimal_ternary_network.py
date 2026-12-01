from src.networks.optimal_bst_network import OptimalBinarySearchTreeNetwork
from src.networks.optimal_ternary_network import OptimalTernaryTreeNetwork
from src.networks.ternary_network import TernaryTreeNetwork

_build_request_matrix = OptimalBinarySearchTreeNetwork._build_request_matrix
_tables = OptimalTernaryTreeNetwork._optimal_ternary_network_dp
_forest_roots = OptimalTernaryTreeNetwork._forest_roots


def _count(node):
    return 0 if node is None else 1 + sum(_count(child) for child in node.children)


def _distance(network, u, v):
    a, _ = network._find_node_and_depth(u)
    b, _ = network._find_node_and_depth(v)
    ancestors = {}
    node, steps = a, 0
    while node is not None:
        ancestors[id(node)] = steps
        node, steps = node.parent, steps + 1
    node, steps = b, 0
    while id(node) not in ancestors:
        node, steps = node.parent, steps + 1
    return steps + ancestors[id(node)]


def test_network_contains_all_nodes_and_matches_request_distances():
    n = 7
    requests = [(0, 6), (0, 6), (1, 5), (2, 3), (3, 4), (6, 2), (4, 0), (5, 3)]
    network = OptimalTernaryTreeNetwork(range(n), requests)
    matrix = _build_request_matrix(n, requests)

    assert _count(network.root) == n
    total = sum(matrix[u][v] * _distance(network, u, v) for u in range(n) for v in range(n))
    assert total == network.total_communication_cost


def test_roots_have_one_to_three_entries():
    n = 6
    matrix = _build_request_matrix(n, [(0, 5), (1, 4), (2, 3)])
    tree_choice, split_choice = _tables(n, matrix)

    for i in range(n):
        for j in range(i, n):
            for t in range(1, 4):
                if t <= j - i + 1:
                    roots = _forest_roots(tree_choice, split_choice, i, j, t)
                    assert len(roots) == t


def test_is_a_ternary_network_that_processes_requests_at_initialization():
    requests = [(0, 6), (3, 4), (2, 5)]
    network = OptimalTernaryTreeNetwork(range(7), requests)

    assert isinstance(network, TernaryTreeNetwork)
    assert network.request_seq == requests
    assert len(network.cumulative_communication_costs) == len(requests)
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost


def test_has_no_public_insert_search_or_request_methods():
    network = OptimalTernaryTreeNetwork(range(3), [(0, 2)])

    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")
