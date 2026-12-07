import unittest
from affine_cipher import decode, encode

class AffineCipherTest(unittest.TestCase):

    def test_encode_yes(self):
        self.assertEqual(encode('yes', 5, 7), 'xbt')

    def test_encode_no(self):
        self.assertEqual(encode('no', 15, 18), 'fu')

    def test_encode_omg(self):
        self.assertEqual(encode('OMG', 21, 3), 'lvz')
