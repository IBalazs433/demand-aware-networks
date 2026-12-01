import pytest

from src.nodes.node import Node


def test_node_initializes_key_and_parent():
    parent = Node(10)
    node = Node(5, parent=parent)

    assert node.key == 5
    assert node.parent is parent


def test_node_defaults_to_no_parent():
    assert Node(1).parent is None


def test_node_parent_can_be_updated_or_cleared():
    parent = Node(10)
    new_parent = Node(20)
    node = Node(5, parent=parent)

    node.parent = new_parent
    assert node.parent is new_parent

    node.parent = None
    assert node.parent is None


def test_node_key_is_read_only():
    node = Node(7)

    with pytest.raises(AttributeError):
        node.key = 8
