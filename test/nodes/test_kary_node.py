import pytest

from src.nodes import DistributedKAryNode
from src.nodes import NodeState
from src.nodes import KAryNode


def test_kary_node_initializes_children_and_routing_keys():
    node = KAryNode(5, k=4, routing_keys=(7, 2, 4))

    assert node.key == 5
    assert node.k == 4
    assert node.parent is None
    assert node.children == [None] * 4
    assert node.routing_keys == [2, 4, 7]
    assert node.is_leaf
    assert not node.is_full


def test_kary_node_routes_at_separator_boundaries():
    node = KAryNode(5, k=4, routing_keys=(2, 5, 9))

    assert [node.child_index_for(key) for key in (1, 2, 5, 8, 9, 20)] == [
        0, 1, 2, 2, 3, 3,
    ]


def test_kary_node_set_child_updates_parent_and_child_index():
    parent = KAryNode(5, k=3)
    child = KAryNode(2, k=3)

    parent.set_child(1, child)

    assert parent.children == [None, child, None]
    assert child.parent is parent
    assert child.child_index == 1
    assert parent.num_children == 1


def test_kary_node_can_become_full():
    node = KAryNode(5, k=3)
    for index in range(3):
        node.set_child(index, KAryNode(index, k=3))

    assert node.num_children == 3
    assert node.is_full
    assert not node.is_leaf


def test_kary_node_rejects_out_of_range_child_index():
    node = KAryNode(5, k=3)

    with pytest.raises(IndexError, match="child index out of range"):
        node.set_child(3, KAryNode(2, k=3))


@pytest.mark.parametrize("k", [0, 1])
def test_kary_node_requires_at_least_two_children(k):
    with pytest.raises(ValueError, match="k must be at least 2"):
        KAryNode(5, k=k)


@pytest.mark.parametrize("k", [0, 1])
def test_distributed_kary_node_requires_at_least_two_children(k):
    with pytest.raises(ValueError, match="k must be at least 2"):
        DistributedKAryNode(5, k=k)


def test_kary_node_has_no_distributed_route_helper():
    assert not hasattr(KAryNode(1, k=3), "routes_to")


def test_distributed_kary_node_repr():
    node = DistributedKAryNode(5, k=3, routing_keys=(3, 7))

    assert repr(node) == (
        "DistributedKAryNode(key=5, routing_keys=[3, 7])"
    )


def test_distributed_kary_node_starts_passive_and_routes_to_subtrees():
    root = DistributedKAryNode(5, k=3, routing_keys=(3, 7))
    left = DistributedKAryNode(2, k=3)
    right = DistributedKAryNode(9, k=3)
    root.set_child(0, left)
    root.set_child(2, right)

    assert root.state is NodeState.PASSIVE
    assert {key for key in (2, 5, 9) if root.routes_to(key)} == {2, 5, 9}
    assert not root.routes_to(1)
    assert not root.routes_to(6)
    assert left.routes_to(2)
    assert not left.routes_to(9)


@pytest.mark.parametrize("key", [1, 6, 100])
def test_distributed_kary_node_returns_false_for_unreachable_key(key):
    node = DistributedKAryNode(5, k=3, routing_keys=(3, 7))

    assert not node.routes_to(key)
