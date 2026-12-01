from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

import chess
import chess.engine

from chessbots.chatgpt_mcp import ChatGPTChessController
from chessbots.webui import WebGameController


class ChatGPTIllegalMoveTest(unittest.TestCase):
    def test_chatgpt_bishop_can_jump_over_blocking_piece(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        controller.session.board.turn = chess.BLACK

        payload = controller.play_chatgpt_move("c8g4")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "jump-move")
        self.assertIsNone(board.piece_at(chess.C8))
        self.assertEqual(board.piece_at(chess.D7), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertEqual(board.piece_at(chess.G4), chess.Piece(chess.BISHOP, chess.BLACK))
        self.assertEqual(board.turn, chess.WHITE)

    def test_chatgpt_pawn_can_jump_multiple_forward_squares(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        controller.session.board.turn = chess.BLACK

        payload = controller.play_chatgpt_move("e7e4")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "jump-move")
        self.assertIsNone(board.piece_at(chess.E7))
        self.assertEqual(board.piece_at(chess.E4), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertEqual(board.turn, chess.WHITE)

    def test_chatgpt_jump_can_capture_piece_behind_blocker(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        board = controller.session.board
        board.turn = chess.BLACK
        board.set_piece_at(chess.H4, chess.Piece(chess.KNIGHT, chess.WHITE))

        payload = controller.play_chatgpt_move("d8h4")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "jump-move")
        self.assertEqual(board.piece_at(chess.E7), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertEqual(board.piece_at(chess.H4), chess.Piece(chess.QUEEN, chess.BLACK))

    def test_chatgpt_and_stockgpt_use_identical_illegal_move_handling(self) -> None:
        controllers = [ChatGPTChessController(), ChatGPTChessController()]
        resulting_fens: list[str] = []
        move_kinds: list[str] = []

        for controller in controllers:
            controller.new_game(user_color="white")
            board = controller.session.board
            board.turn = chess.BLACK
            board.set_piece_at(chess.H4, chess.Piece(chess.KNIGHT, chess.WHITE))

            payload = controller.play_chatgpt_move("d8h4")

            move_kinds.append(payload["applied_move"]["kind"])
            resulting_fens.append(controller.session.board.board_fen())

        self.assertEqual(move_kinds, ["jump-move", "jump-move"])
        self.assertEqual(resulting_fens[0], resulting_fens[1])

    def test_local_ai_applies_an_illegal_move_without_the_clipboard(self) -> None:
        web = WebGameController(12, 1, "time", 1.0, 1)
        self.addCleanup(web.close)
        with patch.object(web.local_llama, "available", return_value=True):
            web.new_game(color="white", opponent_kind="local-llama")
        with (
            patch("chessbots.webui.threading.Thread") as thread,
            patch.object(web.local_llama, "propose_move", return_value="c8g4") as propose,
            patch.object(web, "_copy_text_to_clipboard") as copy,
        ):
            web.play_move("e2e4")
            thread.call_args.kwargs["target"]()

        position = propose.call_args.args[0]
        self.assertNotIn(chess.Move.from_uci("c8g4"), position.legal_moves)
        propose.assert_called_once()
        copy.assert_not_called()
        state = web.state()
        board = chess.Board(state["board"]["fen"])
        self.assertIsNone(state["last_error"])
        self.assertEqual(state["last_opponent_move"], "c8g4")
        self.assertEqual(board.piece_at(chess.G4), chess.Piece(chess.BISHOP, chess.BLACK))
        self.assertEqual(board.piece_at(chess.D7), chess.Piece(chess.PAWN, chess.BLACK))

    def test_stockgpt_uses_selected_model_for_automatic_match(self) -> None:
        model = "test-model.gguf"
        web = WebGameController(12, 1, "time", 1.0, 1, stockgpt_controller=ChatGPTChessController())
        self.addCleanup(web.close)

        with (
            patch("chessbots.webui.engine_exists", return_value=True),
            patch("chessbots.webui.threading.Thread") as worker,
            patch("chessbots.webui.UciPlayer.choose_move", return_value=chess.Move.from_uci("e2e4")),
            patch("chessbots.webui.LocalLlamaPlayer.propose_move", return_value="c8g4") as propose,
            patch.object(web.local_llama, "available_models", return_value=[model]),
            patch.object(web, "_wait_for_chatgpt_clipboard_move") as clipboard_read,
            patch.object(web, "_copy_text_to_clipboard") as clipboard_write,
        ):
            web.new_game(color="black", opponent_kind="stockgpt")
            worker.assert_not_called()
            with self.assertRaisesRegex(ValueError, "installed StockGPT model"):
                web.new_game(color="black", opponent_kind="stockgpt", stockgpt_model="missing.gguf")

            web.new_game(color="black", opponent_kind="stockgpt", stockgpt_model=model)
            worker.call_args.kwargs["target"]()  # Stockfish opens for White.
            worker.call_args.kwargs["target"]()  # The selected model replies for Black.

            self.assertEqual(web._stockgpt_llama.model.name, model)
            propose.assert_called_once()
            clipboard_read.assert_not_called()
            clipboard_write.assert_not_called()
            state = web.state()
            self.assertEqual(state["stockgpt_model"], model)
            self.assertEqual(state["last_opponent_move"], "c8g4")
            self.assertEqual(chess.Board(state["board"]["fen"]).piece_at(chess.G4), chess.Piece(chess.BISHOP, chess.BLACK))

    def test_chatgpt_pawn_square_text_teleports_existing_pawn_on_file(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        board = controller.session.board
        board.turn = chess.BLACK

        payload = controller.play_chatgpt_move("d8")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "teleport")
        self.assertIsNone(board.piece_at(chess.D7))
        self.assertEqual(board.piece_at(chess.D8), chess.Piece(chess.PAWN, chess.BLACK))

    def test_chatgpt_illegal_pawn_capture_teleports_from_origin_file(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        board = controller.session.board
        board.turn = chess.BLACK
        board.set_piece_at(chess.E5, chess.Piece(chess.KNIGHT, chess.WHITE))

        payload = controller.play_chatgpt_move("dxe5")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "teleport")
        self.assertIsNone(board.piece_at(chess.D7))
        self.assertEqual(board.piece_at(chess.E5), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertEqual(
            sum(1 for piece in board.piece_map().values() if piece == chess.Piece(chess.PAWN, chess.BLACK)),
            8,
        )

    def test_chatgpt_piece_square_text_teleports_existing_piece_instead_of_spawning(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        board = controller.session.board
        board.turn = chess.BLACK

        payload = controller.play_chatgpt_move("Qa5")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "teleport")
        self.assertIsNone(board.piece_at(chess.D8))
        self.assertEqual(board.piece_at(chess.A5), chess.Piece(chess.QUEEN, chess.BLACK))
        self.assertEqual(
            sum(1 for piece in board.piece_map().values() if piece == chess.Piece(chess.QUEEN, chess.BLACK)),
            1,
        )

    def test_chatgpt_still_spawns_when_no_matching_piece_exists(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        board = controller.session.board
        board.turn = chess.BLACK
        board.remove_piece_at(chess.D8)

        payload = controller.play_chatgpt_move("Qa5")
        board = controller.session.board

        self.assertEqual(payload["applied_move"]["kind"], "spawn")
        self.assertEqual(board.piece_at(chess.A5), chess.Piece(chess.QUEEN, chess.BLACK))

    def test_chatgpt_king_left_in_check_is_captured_by_opponent(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="white")
        controller.session.board.set_fen("r6r/ppKk3p/2n2Qp1/1B6/3P4/5B1P/PPP3P1/R6R b - - 3 18")

        payload = controller.play_chatgpt_move("h7h6")
        board = controller.session.board

        self.assertEqual(payload["result"], {"winner": "white", "termination": "king capture"})
        pre_capture_fen = payload["pre_forced_result_fen"]
        self.assertIsNotNone(pre_capture_fen)
        pre_capture_board = chess.Board(pre_capture_fen)
        self.assertEqual(pre_capture_board.piece_at(chess.D7), chess.Piece(chess.KING, chess.BLACK))
        self.assertEqual(pre_capture_board.piece_at(chess.H6), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertIsNone(board.piece_at(chess.D7))
        self.assertEqual(board.piece_at(chess.H6), chess.Piece(chess.PAWN, chess.BLACK))
        self.assertEqual(controller.session.forced_winner, chess.WHITE)

    def test_review_evaluation_is_white_relative_and_cached(self) -> None:
        bridge = ChatGPTChessController()
        web = WebGameController(12, 1, "time", 1.0, 1, chatgpt_controller=bridge)
        self.addCleanup(web.close)
        web.new_game(color="white", opponent_kind="chatgpt")
        game_id = web.state()["game_id"]
        with self.assertRaisesRegex(ValueError, "completed game"):
            web.review_evaluation(game_id, 0)

        for move in ("f3", "e5", "g4", "Qh4"):
            if bridge.session.board.turn == chess.WHITE:
                bridge.record_user_move(move)
            else:
                bridge.play_chatgpt_move(move)
            state = web.state()
        final_index = len(state["board"]["history_fens"]) - 1
        self.assertEqual(web.review_evaluation(game_id, final_index), {"result": "0-1"})
        with self.assertRaisesRegex(ValueError, "out of range"):
            web.review_evaluation(game_id, final_index + 1)

        with (
            patch("chessbots.webui.engine_exists", return_value=True),
            patch.object(web._review_engine, "evaluate", return_value=chess.engine.PovScore(chess.engine.Cp(125), chess.BLACK)) as evaluate,
        ):
            expected = {"centipawns": -125, "mate": None}
            self.assertEqual(web.review_evaluation(game_id, 1), expected)
            self.assertEqual(web.review_evaluation(game_id, 1), expected)
            evaluate.assert_called_once()

        web.new_game(color="white", opponent_kind="chatgpt")
        with self.assertRaisesRegex(ValueError, "completed game"):
            web.review_evaluation(game_id, 0)

    def test_web_replay_keeps_pre_capture_position_for_hung_chatgpt_king(self) -> None:
        bridge = ChatGPTChessController()
        web = WebGameController(12, 1, "time", 1.0, 1, chatgpt_controller=bridge)
        session = web.new_game(color="white", opponent_kind="chatgpt")
        bridge.session.board.set_fen("r6r/ppKk3p/2n2Qp1/1B6/3P4/5B1P/PPP3P1/R6R b - - 3 18")

        payload = bridge.play_chatgpt_move("h7h6")
        with web.lock:
            web._sync_chatgpt_session_locked(session, payload)  # noqa: SLF001

        self.assertGreaterEqual(len(session.history_fens), 2)
        self.assertEqual(session.history_fens[-2], payload["pre_forced_result_fen"])
        self.assertEqual(session.history_fens[-1], payload["fen"])

    def test_web_replay_history_does_not_grow_after_king_capture_polling(self) -> None:
        bridge = ChatGPTChessController()
        web = WebGameController(12, 1, "time", 1.0, 1, chatgpt_controller=bridge)
        session = web.new_game(color="white", opponent_kind="chatgpt")
        bridge.session.board.set_fen("r6r/ppKk3p/2n2Qp1/1B6/3P4/5B1P/PPP3P1/R6R b - - 3 18")

        payload = bridge.play_chatgpt_move("h7h6")
        with web.lock:
            web._sync_chatgpt_session_locked(session, payload)  # noqa: SLF001
            stable_len = len(session.history_fens)
            for _ in range(5):
                web._sync_chatgpt_session_locked(session)  # noqa: SLF001

        self.assertEqual(len(session.history_fens), stable_len)

    def test_player_vs_chatgpt_copies_user_move_as_san(self) -> None:
        bridge = ChatGPTChessController()
        web = WebGameController(12, 1, "time", 1.0, 1, chatgpt_controller=bridge)
        web.new_game(color="white", opponent_kind="chatgpt")

        copied: list[str] = []
        copied_event = threading.Event()
        started_event = threading.Event()

        def copy_move(text: str) -> None:
            copied.append(text)
            copied_event.set()

        def start_turn(_token: int) -> None:
            started_event.set()

        with patch.object(web, "_copy_text_to_clipboard", side_effect=copy_move):
            with patch.object(web, "_start_chatgpt_turn", side_effect=start_turn) as start_chatgpt:
                web.play_move("e2e4")

        self.assertTrue(copied_event.wait(1.0))
        self.assertTrue(started_event.wait(1.0))
        self.assertEqual(copied, ["e4"])
        start_chatgpt.assert_called_once()

    def test_ai_mania_chatgpt_can_play_both_sides(self) -> None:
        controller = ChatGPTChessController()
        controller.new_game(user_color="black")

        first = controller.play_ai_move("e4")
        second = controller.play_ai_move("e5")

        self.assertEqual(first["applied_move"]["san"], "e4")
        self.assertEqual(second["applied_move"]["san"], "e5")
        self.assertEqual(controller.session.board.piece_at(chess.E4), chess.Piece(chess.PAWN, chess.WHITE))
        self.assertEqual(controller.session.board.piece_at(chess.E5), chess.Piece(chess.PAWN, chess.BLACK))

    def test_ai_mania_web_mode_starts_chatgpt_turn_and_hides_human_moves(self) -> None:
        bridge = ChatGPTChessController()
        web = WebGameController(12, 1, "time", 1.0, 1, chatgpt_controller=bridge)

        with patch.object(web, "_start_chatgpt_turn") as start_chatgpt:
            session = web.new_game(color="white", opponent_kind="ai-mania")

        self.assertEqual(session.opponent_kind, "ai-mania")
        self.assertTrue(session.opponent_thinking)
        self.assertEqual(web._legal_moves_payload(session.board, session), {})  # noqa: SLF001
        start_chatgpt.assert_called_once()


if __name__ == "__main__":
    unittest.main()
