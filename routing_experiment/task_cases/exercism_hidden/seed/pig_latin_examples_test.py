import unittest
from pig_latin import translate

class PigLatinTest(unittest.TestCase):

    def test_word_beginning_with_a(self):
        self.assertEqual(translate('apple'), 'appleay')

    def test_word_beginning_with_e(self):
        self.assertEqual(translate('ear'), 'earay')

    def test_word_beginning_with_i(self):
        self.assertEqual(translate('igloo'), 'iglooay')

    def test_word_beginning_with_o(self):
        self.assertEqual(translate('object'), 'objectay')

    def test_word_beginning_with_u(self):
        self.assertEqual(translate('under'), 'underay')
