import random

import pytest

from src.data_structures import KArySplayTree
from src.distributed_networks.distributed_kary_splay_network import (
    DistributedKArySplayTreeNetwork,
)
from src.nodes import DistributedKAryNode
from src.nodes import NodeState


def nodes(root):
    if root is None:
        return []
    result = [root]
    for child in root.children:
        result.extend(nodes(child))
    return result


def assert_valid(network, keys):
    all_nodes = nodes(network.root)
    assert {node.key for node in all_nodes} == set(keys)
    assert all(isinstance(node, DistributedKAryNode) for node in all_nodes)
    assert all(node.parent is None or node in node.parent.children for node in all_nodes)
    for node in all_nodes:
        subtree = {descendant.key for descendant in nodes(node)}
        assert {
            key for key in keys if node.routes_to(key)
        } == subtree


@pytest.mark.parametrize("k", [0, 1])
def test_network_validates_arity(k):
    with pytest.raises(ValueError, match="k must be at least 2"):
        DistributedKArySplayTreeNetwork(range(7), k=k)


def test_network_uses_distributed_nodes_and_starts_idle():
    network = DistributedKArySplayTreeNetwork(range(7), k=4, seed=1)

    assert isinstance(network, KArySplayTree)
    assert_valid(network, range(7))
    assert network.rounds == 0
    assert network.total_communication_cost == 0
    assert all(node.state is NodeState.PASSIVE for node in nodes(network.root))


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_request_makes_endpoints_adjacent_and_preserves_subtrees(k):
    network = DistributedKArySplayTreeNetwork(
        range(20), [(1, 18)], k=k, seed=2,
    )
    sender = network._search(1)
    receiver = network._search(18)

    assert sender.parent is receiver or receiver.parent is sender
    assert network.total_communication_cost == network.total_rotations + 1
    assert network.rounds >= 1
    assert_valid(network, range(20))


@pytest.mark.parametrize("seed", range(4))
def test_random_requests_terminate_with_consistent_costs(seed):
    rng = random.Random(seed)
    keys = list(range(15))
    requests = [tuple(rng.sample(keys, 2)) for _ in range(20)]
    network = DistributedKArySplayTreeNetwork(keys, requests, k=4, seed=seed)

    assert_valid(network, keys)
    assert network.total_communication_cost == network.total_rotations + sum(
        sender != receiver for sender, receiver in requests
    )
    assert len(network.active_requests_per_round) == network.rounds
    assert len(network.progressed_requests_per_round) == network.rounds
    assert network.cumulative_communication_costs[-1] == network.total_communication_cost
    assert network.cumulative_communication_costs == sorted(
        network.cumulative_communication_costs
    )
