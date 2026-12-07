import unittest
from forth import evaluate, StackUnderflowError

class ForthTest(unittest.TestCase):

    def test_parsing_and_numbers_numbers_just_get_pushed_onto_the_stack(self):
        self.assertEqual(evaluate(['1 2 3 4 5']), [1, 2, 3, 4, 5])

    def test_parsing_and_numbers_pushes_negative_numbers_onto_the_stack(self):
        self.assertEqual(evaluate(['-1 -2 -3 -4 -5']), [-1, -2, -3, -4, -5])

    def test_addition_can_add_two_numbers(self):
        self.assertEqual(evaluate(['1 2 +']), [3])

    def test_addition_errors_if_there_is_nothing_on_the_stack(self):
        with self.assertRaises(StackUnderflowError) as err:
            evaluate(['+'])
        self.assertEqual(type(err.exception), StackUnderflowError)
        self.assertEqual(str(err.exception.args[0]), 'Insufficient number of items in stack')

    def test_addition_errors_if_there_is_only_one_value_on_the_stack(self):
        with self.assertRaises(StackUnderflowError) as err:
            evaluate(['1 +'])
        self.assertEqual(type(err.exception), StackUnderflowError)
        self.assertEqual(str(err.exception.args[0]), 'Insufficient number of items in stack')
