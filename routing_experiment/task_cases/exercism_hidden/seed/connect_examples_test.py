import unittest
from connect import ConnectGame

class ConnectTest(unittest.TestCase):

    def test_an_empty_board_has_no_winner(self):
        game = ConnectGame('. . . . .\n                . . . . .\n                 . . . . .\n                  . . . . .\n                   . . . . .')
        winner = game.get_winner()
        self.assertEqual(winner, '')

    def test_x_can_win_on_a_1x1_board(self):
        game = ConnectGame('X')
        winner = game.get_winner()
        self.assertEqual(winner, 'X')
