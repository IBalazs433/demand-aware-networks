import pytest

from src.networks.splaynet import SplayNetwork


@pytest.fixture
def network():
    result = SplayNetwork()
    for key in (10, 5, 15, 3, 7, 12, 18):
        result.insert(key)
    return result


def test_request_makes_receiver_right_child_when_sender_is_smaller(network):
    assert network.request(3, 18) == 1

    assert network.root.key == 3
    assert network.root.right.key == 18
    assert network.root.right.parent is network.root
    assert network.communication_cost == 1


def test_request_makes_receiver_left_child_when_sender_is_larger(network):
    assert network.request(18, 3) == 1

    assert network.root.key == 18
    assert network.root.left.key == 3
    assert network.root.left.parent is network.root
    assert network.communication_cost == 1


@pytest.mark.parametrize(("sender", "receiver"), [(10, 7), (7, 10)])
def test_request_handles_ancestor_and_descendant_nodes(network, sender, receiver):
    assert network.request(sender, receiver) == 1

    assert network.root.key == sender
    assert receiver in {child.key for child in (network.root.left, network.root.right)
                        if child is not None}


def test_request_replaces_lca_without_restructuring_above_it():
    network = SplayNetwork()
    for key in (20, 10, 5, 3, 7):
        network.insert(key)

    assert network.request(3, 7) == 1

    assert network.root.key == 20
    assert network.root.left.key == 10
    assert network.root.left.left.key == 3
    assert network.root.left.left.right.key == 7
    assert network.root.left.left.right.parent is network.root.left.left


def test_request_with_missing_node_does_not_change_network_cost(network):
    assert network.request(3, 99) is None
    assert network.communication_cost == 0


def test_request_to_same_node_is_ignored(network):
    assert network.request(10, 10) is None
    assert network.communication_cost == 0
