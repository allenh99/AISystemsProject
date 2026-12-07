import unittest
from scale_generator import Scale

class ScaleGeneratorTest(unittest.TestCase):

    def test_chromatic_scale_with_sharps(self):
        expected = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        self.assertEqual(Scale('C').chromatic(), expected)

    def test_chromatic_scale_with_flats(self):
        expected = ['F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B', 'C', 'Db', 'D', 'Eb', 'E']
        self.assertEqual(Scale('F').chromatic(), expected)

    def test_simple_major_scale(self):
        expected = ['C', 'D', 'E', 'F', 'G', 'A', 'B', 'C']
        self.assertEqual(Scale('C').interval('MMmMMMm'), expected)
