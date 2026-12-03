import unittest
from go_counting import Board, WHITE, BLACK, NONE

class GoCountingTest(unittest.TestCase):

    def test_black_corner_territory_on_5x5_board(self):
        board = Board(['  B  ', ' B B ', 'B W B', ' W W ', '  W  '])
        stone, territory = board.territory(x=0, y=1)
        self.assertEqual(stone, BLACK)
        self.assertSetEqual(territory, {(0, 0), (0, 1), (1, 0)})

    def test_white_center_territory_on_5x5_board(self):
        board = Board(['  B  ', ' B B ', 'B W B', ' W W ', '  W  '])
        stone, territory = board.territory(x=2, y=3)
        self.assertEqual(stone, WHITE)
        self.assertSetEqual(territory, {(2, 3)})
