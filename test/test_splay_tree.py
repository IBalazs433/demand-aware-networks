from src.data_structures.splay_tree import SplayTree


def assert_tree_invariants(tree):
    """Check ordering and parent links throughout the tree."""
    visited = set()

    def visit(node, lower=None, upper=None):
        if node is None:
            return

        assert id(node) not in visited
        visited.add(id(node))
        assert lower is None or node.key >= lower
        assert upper is None or node.key < upper

        if node.left:
            assert node.left.parent is node
        if node.right:
            assert node.right.parent is node

        visit(node.left, lower, node.key)
        visit(node.right, node.key, upper)

    if tree.root:
        assert tree.root.parent is None
    visit(tree.root)


def test_insert_builds_tree_and_sets_parent_links():
    tree = SplayTree()

    root = tree.insert(10)
    left = tree.insert(5)
    right = tree.insert(15)

    assert tree.root is root
    assert root.left is left
    assert root.right is right
    assert left.parent is root
    assert right.parent is root
    assert_tree_invariants(tree)


def test_duplicate_keys_are_inserted_to_the_right():
    tree = SplayTree()

    first = tree.insert(10)
    second = tree.insert(10)

    assert first.right is second
    assert second.parent is first
    assert_tree_invariants(tree)


def test_search_of_root_returns_node_without_rotation():
    tree = SplayTree()
    root = tree.insert(10)

    assert tree.search(10) is root
    assert tree.root is root
    assert tree.search_cost == 1
    assert tree.rotations == 0


def test_search_splays_found_node_to_root():
    tree = SplayTree()
    tree.insert(10)
    tree.insert(5)
    node = tree.insert(2)

    assert tree.search(2) is node
    assert tree.root is node
    assert node.parent is None
    assert tree.search_cost == 3
    assert tree.rotations == 2
    assert_tree_invariants(tree)


def test_search_splays_last_accessed_node_for_missing_key():
    tree = SplayTree()
    tree.insert(10)
    tree.insert(5)
    last_accessed = tree.insert(2)

    assert tree.search(1) is None
    assert tree.root is last_accessed
    assert last_accessed.parent is None
    assert tree.search_cost == 3
    assert tree.rotations == 2
    assert_tree_invariants(tree)


def test_search_cost_and_rotations_accumulate_across_operations():
    tree = SplayTree()
    tree.insert(10)
    tree.insert(5)
    tree.insert(15)

    assert tree.search(5).key == 5
    assert tree.search(15).key == 15

    assert tree.search_cost == 5
    assert tree.rotations == 3
    assert_tree_invariants(tree)


def test_search_empty_tree_returns_none_without_cost_or_rotations():
    tree = SplayTree()

    assert tree.search(10) is None
    assert tree.search_cost == 0
    assert tree.rotations == 0


def test_search_preserves_bst_order_after_zig_zig_and_zig_zag_splays():
    tree = SplayTree()
    for key in (10, 5, 15, 2, 7, 12, 17):
        tree.insert(key)

    for key in (2, 12, 7, 17, 5, 15, 10):
        assert tree.search(key).key == key
        assert tree.root.key == key
        assert_tree_invariants(tree)
