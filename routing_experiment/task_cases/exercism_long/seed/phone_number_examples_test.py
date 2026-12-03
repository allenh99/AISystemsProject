import unittest
from phone_number import PhoneNumber

class PhoneNumberTest(unittest.TestCase):

    def test_cleans_the_number(self):
        number = PhoneNumber('(223) 456-7890').number
        self.assertEqual(number, '2234567890')

    def test_cleans_numbers_with_dots(self):
        number = PhoneNumber('223.456.7890').number
        self.assertEqual(number, '2234567890')

    def test_cleans_numbers_with_multiple_spaces(self):
        number = PhoneNumber('223 456   7890   ').number
        self.assertEqual(number, '2234567890')

    def test_invalid_when_9_digits(self):
        with self.assertRaises(ValueError) as err:
            PhoneNumber('123456789')
        self.assertEqual(type(err.exception), ValueError)
        self.assertEqual(err.exception.args[0], 'must not be fewer than 10 digits')
