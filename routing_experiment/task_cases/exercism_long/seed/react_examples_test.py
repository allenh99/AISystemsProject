from functools import partial
import unittest
from react import InputCell, ComputeCell

class ReactTest(unittest.TestCase):

    def test_input_cells_have_a_value(self):
        input = InputCell(10)
        self.assertEqual(input.value, 10)

    def test_an_input_cell_s_value_can_be_set(self):
        input = InputCell(4)
        input.value = 20
        self.assertEqual(input.value, 20)

    def test_compute_cells_calculate_initial_value(self):
        input = InputCell(1)
        output = ComputeCell([input], lambda inputs: inputs[0] + 1)
        self.assertEqual(output.value, 2)

    def callback_factory(self, observer):

        def callback(observer, value):
            observer.append(value)
        return partial(callback, observer)
