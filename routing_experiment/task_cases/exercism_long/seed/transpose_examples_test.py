import unittest
from transpose import transpose

class TransposeTest(unittest.TestCase):

    def test_empty_string(self):
        text = ''
        expected = ''
        self.assertEqual(transpose(text), expected)

    def test_two_characters_in_a_row(self):
        text = 'A1'
        expected = 'A\n1'
        self.assertEqual(transpose(text), expected)
