import pytest

from src.networks import BinaryTreeNetwork


@pytest.fixture
def network():
    return BinaryTreeNetwork(
        node_keys=(3, 1, 5, 0, 2, 4, 6),
    )


def tree_shape(node):
    if node is None:
        return None
    return (node.key, tree_shape(node.left), tree_shape(node.right))


def test_constructor_builds_from_keys_using_bst_insertion_options():
    network = BinaryTreeNetwork((2, 1, 3, 0))

    assert tree_shape(network.root) == (
        2,
        (1, (0, None, None), None),
        (3, None, None),
    )
    assert network.total_search_cost == 0
    assert network.cumulative_search_costs == []
    assert network.total_communication_cost == 0


def test_random_constructor_is_reproducible_for_a_seed():
    keys = range(20)
    first = BinaryTreeNetwork(keys, insertion_strategy="random", seed=7)
    second = BinaryTreeNetwork(keys, insertion_strategy="random", seed=7)

    assert tree_shape(first.root) == tree_shape(second.root)


def test_absent_key_request_has_no_communication_cost():
    network = BinaryTreeNetwork((0, 1, 2), [(0, 99)])

    assert network._request(99, 0) is None
    assert network.total_communication_cost == 0
    assert network.cumulative_communication_costs == [0, 0]


def test_request_sequence_is_processed_during_initialization():
    requests = [(0, 2), (0, 5), (3, 1), (1, 4)]
    network = BinaryTreeNetwork(
        node_keys=(3, 1, 5, 0, 2, 4, 6),
        request_seq=requests,
    )

    assert network.cumulative_communication_costs == [2, 5, 6, 9]
    assert network.total_communication_cost == 9
    assert network.total_search_cost == 0
    assert network.cumulative_search_costs == []


def test_tree_has_no_public_insert_search_or_request_methods(network):
    assert not hasattr(network, "insert")
    assert not hasattr(network, "search")
    assert not hasattr(network, "request")


def test_lca_returns_common_ancestor_depth(network):
    assert network._lca(0, 2) == 1
