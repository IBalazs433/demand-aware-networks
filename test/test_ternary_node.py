import pytest

from src.nodes.ternary_node import TernaryNode


def test_node_stores_integer_key_and_float_routing_keys():
    node = TernaryNode(5, routing_keys=(3, 7))

    assert node.key == 5
    assert node.routing_keys == [3.0, 7.0]
    assert all(isinstance(key, float) for key in node.routing_keys)
    assert node.parent is None
    assert node.children == [None, None, None]


def test_node_defaults_to_no_routing_keys():
    assert TernaryNode(1).routing_keys == []


def test_node_key_is_read_only():
    node = TernaryNode(5)

    with pytest.raises(AttributeError):
        node.key = 6


def test_routing_keys_are_sorted():
    assert TernaryNode(5, routing_keys=(7, 3)).routing_keys == [3.0, 7.0]


def test_node_allows_duplicate_routing_keys():
    assert TernaryNode(5, routing_keys=(4, 4)).routing_keys == [4.0, 4.0]


def test_set_routing_keys_replaces_keys():
    node = TernaryNode(5, routing_keys=(1, 2))
    node.set_routing_keys((8.5, 4.5))

    assert node.routing_keys == [4.5, 8.5]


def test_node_string_representation():
    assert str(TernaryNode(5, routing_keys=(1, 2))) == (
        "TernaryNode(key=5, routing_keys=[1.0, 2.0])"
    )


@pytest.mark.parametrize(
    "key, expected",
    [(0, 0), (3.5, 0), (4, 1), (9.9, 1), (10, 2), (99, 2)],
)
def test_child_index_for_routes_equal_keys_to_the_higher_child(key, expected):
    node = TernaryNode(50, routing_keys=(4, 10))

    assert node.child_index_for(key) == expected


def test_child_index_for_duplicate_routing_keys_skips_the_middle_child():
    node = TernaryNode(50, routing_keys=(4, 4))

    assert node.child_index_for(3) == 0
    assert node.child_index_for(4) == 2


def test_node_routes_with_routing_keys_not_its_identifier():
    node = TernaryNode(100, routing_keys=(10, 20))

    assert node.child_index_for(100) == 2
    assert node.child_index_for(15) == 1


def test_child_counters_and_flags():
    node = TernaryNode(5)
    assert node.is_leaf and not node.is_full and node.num_children == 0

    node.set_child(0, TernaryNode(1))
    assert not node.is_leaf and not node.is_full and node.num_children == 1

    node.set_child(1, TernaryNode(2))
    node.set_child(2, TernaryNode(3))
    assert node.is_full and node.num_children == 3


def test_set_child_updates_parent_link_and_child_index():
    parent = TernaryNode(5)
    child = TernaryNode(1)

    assert child.child_index is None
    parent.set_child(2, child)

    assert parent.children[2] is child
    assert child.parent is parent
    assert child.child_index == 2


def test_setting_the_same_child_again_is_a_no_op():
    parent = TernaryNode(5)
    child = TernaryNode(1)
    parent.set_child(0, child)
    parent.set_child(0, child)

    assert parent.children[0] is child
    assert child.parent is parent

