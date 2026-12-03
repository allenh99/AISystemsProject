import unittest
from wordy import answer

class WordyTest(unittest.TestCase):

    def test_just_a_number(self):
        self.assertEqual(answer('What is 5?'), 5)

    def test_just_a_zero(self):
        self.assertEqual(answer('What is 0?'), 0)

    def test_just_a_negative_number(self):
        self.assertEqual(answer('What is -123?'), -123)

    def test_addition(self):
        self.assertEqual(answer('What is 1 plus 1?'), 2)

    def test_addition_with_a_left_hand_zero(self):
        self.assertEqual(answer('What is 0 plus 2?'), 2)
