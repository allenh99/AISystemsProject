import unittest
from pov import Tree

class PovTest(unittest.TestCase):

    def test_results_in_the_same_tree_if_the_input_tree_is_a_singleton(self):
        tree = Tree('x')
        expected = Tree('x')
        self.assertTreeEquals(tree.from_pov('x'), expected)

    def test_can_reroot_a_tree_with_a_parent_and_one_sibling(self):
        tree = Tree('parent', [Tree('x'), Tree('sibling')])
        expected = Tree('x', [Tree('parent', [Tree('sibling')])])
        self.assertTreeEquals(tree.from_pov('x'), expected)

    def test_can_reroot_a_tree_with_a_parent_and_many_siblings(self):
        tree = Tree('parent', [Tree('a'), Tree('x'), Tree('b'), Tree('c')])
        expected = Tree('x', [Tree('parent', [Tree('a'), Tree('b'), Tree('c')])])
        self.assertTreeEquals(tree.from_pov('x'), expected)

    def assertTreeEquals(self, result, expected):
        self.assertEqual(result, expected, '{} != {}'.format(result, expected))
