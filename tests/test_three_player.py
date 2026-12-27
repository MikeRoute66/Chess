import unittest

import chess

from chessbots.three_player import ThreePlayerGame, player_view


class ThreePlayerTest(unittest.TestCase):
    def test_each_player_moves_on_their_two_boards(self):
        game = ThreePlayerGame()
        initial = game.snapshot()["boards"]
        after_white = game.play(0, 0, "e2e4", 0)
        self.assertEqual(after_white["boards"][1], initial[1])
        self.assertEqual(game.boards[0].piece_at(chess.E4), chess.Piece.from_symbol("P"))
        self.assertEqual(game.boards[2].piece_at(chess.D5), chess.Piece.from_symbol("p"))
        after_black = game.play(1, 0, "e2e4", 1)
        self.assertEqual(after_black["boards"][2], after_white["boards"][2])
        self.assertEqual(game.boards[1].piece_at(chess.E4), chess.Piece.from_symbol("P"))
        self.assertEqual(game.turn, 2)

    def test_absent_counterpart_allows_single_board_move(self):
        game = ThreePlayerGame()
        game.boards[2].remove_piece_at(chess.D7)
        game._legal = game.legal_moves()
        game.play(0, 0, "e2e4", 0)
        self.assertIsNone(game.boards[2].piece_at(chess.D5))
        self.assertEqual(game.boards[0].piece_at(chess.E4), chess.Piece.from_symbol("P"))

    def test_matching_piece_on_second_board_must_be_able_to_move(self):
        game = ThreePlayerGame()
        game.boards[2].set_piece_at(chess.D6, chess.Piece.from_symbol("n"))
        game._legal = game.legal_moves()
        with self.assertRaisesRegex(ValueError, "both boards"):
            game.play(0, 0, "e2e4", 0)
        self.assertEqual(game.snapshot()["revision"], 0)

    def test_absent_counterpart_cannot_leave_king_in_check(self):
        game = ThreePlayerGame()
        game.boards[2] = chess.Board("3k4/8/8/8/8/8/3R4/4K3 b - - 0 1", chess960=True)
        game._legal = game.legal_moves()
        with self.assertRaisesRegex(ValueError, "both boards"):
            game.play(0, 0, "e2e4", 0)

    def test_stalemated_player_is_eliminated_and_game_continues(self):
        game = ThreePlayerGame()
        # Player 2 has no move on either of their boards.
        game.boards[0] = chess.Board("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", chess960=True)
        game.boards[1] = game.boards[0].mirror()
        game.boards[2].remove_piece_at(chess.D7)
        game._legal = game.legal_moves()
        result = game.play(0, 2, "g1f3", 0)
        self.assertEqual(result["active"], [0, 2])
        self.assertEqual(result["turn"], 2)
        self.assertIsNone(result["winner"])
        self.assertEqual(set(result["moves"]), {"2"})

    def test_checkmating_player_three_frees_player_two_to_move(self):
        game = ThreePlayerGame()
        mating_position = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1", chess960=True)
        game.boards[2] = player_view(mating_position, white=False)
        game._legal = game.legal_moves()

        result = game.play(0, 2, "g6g7", 0)
        self.assertEqual(result["active"], [0, 1])
        self.assertEqual(result["turn"], 1)
        self.assertEqual(set(result["moves"]), {"0"})

        next_turn = game.play(1, 0, "e2e4", 1)
        self.assertEqual(next_turn["turn"], 0)
        self.assertEqual(next_turn["boards"][1], result["boards"][1])
