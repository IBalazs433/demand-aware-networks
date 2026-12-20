import pytest

from src.nodes import BinaryNode
from src.nodes import Node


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


def test_binary_node_setters_update_parent_links():
    parent = BinaryNode(10)
    left = BinaryNode(5)
    right = BinaryNode(15)

    parent.set_left(left)
    parent.set_right(right)

    assert parent.left is left
    assert parent.right is right
    assert left.parent is parent
    assert right.parent is parent

    replacement = BinaryNode(4)
    parent.set_left(replacement)
    assert parent.left is replacement
    assert replacement.parent is parent
    assert left.parent is None


def test_binary_node_set_child_accepts_side():
    parent = BinaryNode(10)
    child = BinaryNode(5)

    parent.set_child("left", child)

    assert parent.left is child
    assert child.parent is parent

    with pytest.raises(ValueError, match="side must be 'left' or 'right'"):
        parent.set_child("middle", child)


def test_node_has_useful_repr():
    assert repr(Node(7)) == "Node(key=7)"
