import unittest
from variable_length_quantity import decode, encode

class VariableLengthQuantityTest(unittest.TestCase):

    def test_zero(self):
        self.assertEqual(encode([0]), [0])

    def test_arbitrary_single_byte(self):
        self.assertEqual(encode([64]), [64])

    def test_asymmetric_single_byte(self):
        self.assertEqual(encode([83]), [83])

    def test_largest_single_byte(self):
        self.assertEqual(encode([127]), [127])

    def test_smallest_double_byte(self):
        self.assertEqual(encode([128]), [129, 0])
