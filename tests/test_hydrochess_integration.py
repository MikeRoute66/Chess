from __future__ import annotations

import subprocess
import time
import unittest
from unittest.mock import patch

from chessbots.chess_civ import CivMove, ChessCivController, piece_color
from chessbots.hydrochess_bridge import HYDRO_BINARY, HydroChessBridge, HydroChessResult


class HydroChessIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bridge = HydroChessBridge()
        if not HYDRO_BINARY.is_file() and bridge._find_cargo() is None:
            raise unittest.SkipTest("HydroChess is unavailable and Cargo is not installed.")
        bridge._ensure_binary()

    def test_chess_civ_defaults_to_one_ms_time_mode(self) -> None:
        controller = ChessCivController()
        payload = controller.new_game()

        self.assertEqual(payload["config"]["search_mode"], "time")
        self.assertEqual(payload["config"]["engine_time_limit"], 0.001)

    def test_chess_civ_allows_zero_ms_time_mode(self) -> None:
        controller = ChessCivController()
        payload = controller.new_game({"search_mode": "time", "engine_time_limit": 0})

        self.assertEqual(payload["config"]["engine_time_limit"], 0.0)

    def test_hydrochess_returns_legal_move_for_chess_civ_position(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        legal = controller.payload()["legal_moves"]
        self.assertTrue(legal)

        sample_move = next(iter(legal.values()))[0]["uci"]
        controller.play_move(sample_move)

        hydro_move = controller.hydro.best_move(controller.state, controller.config)
        legal_after_white = {
            move.uci()
            for move in controller._legal_moves(controller.state)  # noqa: SLF001
        }

        self.assertIn(hydro_move.move_text, legal_after_white)

    def test_hydrochess_can_search_for_kingless_side(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.turn = "black"
        controller.state.pieces.pop((4, 7), None)
        controller.state.pieces[(0, -1)] = "p"
        controller.state.active_boards.add((0, -1))
        if (0, -1) not in controller.state.discovered_boards:
            controller.state.discovered_boards.append((0, -1))
        controller.state.spawned_black_boards.add((0, -1))
        controller.state.board_spawn_budgets[(0, -1)] = 1
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._refresh_active_boards(controller.state)  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        legal_moves = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001
        self.assertTrue(legal_moves)

        hydro_move = controller.hydro.best_move(controller.state, controller.config)
        self.assertIn(hydro_move.move_text, legal_moves)

    def test_hydrochess_respects_seven_square_slider_cap(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {
            (0, 0): "Q",
            (20, 20): "k",
        }
        controller.state.turn = "white"
        controller.state.move_history = []
        controller.state.moved_pawns = set()
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._refresh_active_boards(controller.state)  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        hydro_move = controller.hydro.best_move(controller.state, controller.config)
        from_square, to_square = hydro_move.move_text.split(">")
        fx, fy = (int(part) for part in from_square.split(","))
        tx, ty = (int(part) for part in to_square.split(","))
        self.assertLessEqual(max(abs(tx - fx), abs(ty - fy)), 7)

    def test_king_cannot_cross_board_boundary(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (7, 7): "K",
            (20, 20): "k",
        }
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, 0), (2, 2)]
        controller.state.spawned_black_boards = {(0, 0), (2, 2)}
        controller.state.board_spawn_budgets = {(0, 0): 0, (2, 2): 1}
        controller.state.active_boards = {(0, 0), (2, 2)}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        legal = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001
        self.assertNotIn("7,7>8,7", legal)
        self.assertNotIn("7,7>8,8", legal)
        self.assertIn("7,7>6,7", legal)

    def test_board_edge_checkmate_depends_on_reserve_defense(self) -> None:
        for reserve_budget in (0, 2):
            with self.subTest(reserve_budget=reserve_budget):
                controller = ChessCivController()
                controller.new_game({"white_control": "human", "black_control": "human"})
                state = controller.state
                state.pieces = {
                    (4, 0): "K",
                    (3, 0): "Q",
                    (5, 0): "B",
                    (3, 1): "P",
                    (4, 1): "P",
                    (5, 1): "P",
                    (9, 1): "b",
                }
                state.turn = "black"
                state.reserve_budget = reserve_budget
                state.discovered_boards = [(0, 0), (1, 0), (0, -1)]
                state.active_boards = set(state.discovered_boards)
                state.spawned_black_boards = set(state.discovered_boards)
                state.position_history = [controller._serialize_position(state)]

                payload = controller.play_move("9,1>6,-2")

                if reserve_budget:
                    self.assertIsNone(payload["result"])
                    self.assertTrue(payload["moves"][-1].endswith("+"))
                    self.assertIn("Block with a reserve pawn at (5, -1).", payload["status"])
                    self.assertEqual(
                        payload["legal_moves"],
                        {"drop:P": [{"uci": "drop:P>5,-1", "to": "5,-1"}]},
                    )
                    defended = controller.play_move("drop:P>5,-1")
                    self.assertIsNone(defended["result"])
                else:
                    self.assertEqual(payload["result"], "black wins by white king checkmate")
                    self.assertTrue(payload["moves"][-1].endswith("#"))
                    self.assertEqual(payload["legal_moves"], {})

    def test_fast_attack_detection_matches_piece_scan(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (4, 4): "K",
            (0, 4): "r",
            (2, 4): "P",
            (6, 6): "b",
            (5, 6): "n",
            (3, 3): "p",
            (6, 4): "q",
            (4, 6): "k",
            (12, 4): "r",
        }
        squares = [(x, y) for x in range(-1, 9) for y in range(-1, 9)]
        for square in squares:
            expected = any(
                source != square
                and piece_color(piece) == "black"
                and controller._attacks_square(controller.state, source, piece, square)  # noqa: SLF001
                for source, piece in controller.state.pieces.items()
            )
            self.assertEqual(controller._is_attacked(controller.state, square, "black"), expected)  # noqa: SLF001

    def test_hydrochess_king_move_stays_on_board(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {
            (7, 7): "K",
            (20, 20): "k",
        }
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, 0), (2, 2)]
        controller.state.spawned_black_boards = {(0, 0), (2, 2)}
        controller.state.board_spawn_budgets = {(0, 0): 0, (2, 2): 1}
        controller.state.active_boards = {(0, 0), (2, 2)}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        hydro_move = controller.hydro.best_move(controller.state, controller.config)
        self.assertIn(hydro_move.move_text, {"7,7>6,6", "7,7>6,7", "7,7>7,6"})

    def test_hydrochess_can_choose_white_drop_move(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {}
        controller.state.turn = "white"
        controller.state.reserve_budget = 9
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.active_boards = {(0, 0)}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        legal_moves = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001
        self.assertTrue(legal_moves)
        self.assertTrue(all(move.startswith("drop:") for move in legal_moves))

        move = controller._choose_hydro_move(controller.state, controller._legal_moves(controller.state))  # noqa: SLF001
        self.assertIn(move.uci(), legal_moves)

    def test_hydrochess_blackless_position_stays_playable(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {(4, 0): "K"}
        controller.state.turn = "white"
        controller.state.reserve_budget = 0
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.active_boards = {(0, 0)}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        self.assertIsNone(controller.state.result)
        legal_moves = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001
        self.assertTrue(legal_moves)
        move = controller._choose_hydro_move(controller.state, controller._legal_moves(controller.state))  # noqa: SLF001
        self.assertIn(move.uci(), legal_moves)

    def test_hydrochess_illegal_direct_move_records_fallback_event(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {(4, 0): "K"}
        controller.state.turn = "white"
        controller.state.reserve_budget = 5
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.active_boards = {(0, 0)}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        with patch.object(controller.hydro, "best_move", return_value=HydroChessResult(move_text="99,99>99,98", eval_cp=0)):
            move = controller._choose_hydro_move(controller.state, controller._legal_moves(controller.state))  # noqa: SLF001

        self.assertTrue(move.uci().startswith("drop:"))
        self.assertIn("Hydro returned illegal move", controller.state.move_history)

    def test_hydrochess_legal_direct_move_does_not_record_fallback_event(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {(4, 0): "K", (4, -4): "p"}
        controller.state.turn = "black"
        controller.state.discovered_boards = [(0, -1), (0, 0)]
        controller.state.active_boards = {(0, -1), (0, 0)}
        controller.state.spawned_black_boards = {(0, -1), (0, 0)}
        controller.state.board_spawn_budgets = {(0, -1): 1, (0, 0): 0}
        legal = controller._legal_moves(controller.state)  # noqa: SLF001

        with patch.object(controller.hydro, "best_move", return_value=HydroChessResult(move_text=legal[0].uci(), eval_cp=0)):
            move = controller._choose_hydro_move(controller.state, legal)  # noqa: SLF001

        self.assertEqual(move.uci(), legal[0].uci())
        self.assertNotIn("Hydro returned illegal move", controller.state.move_history)

    def test_preview_move_refreshes_discovered_boards(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        preview = controller._clone_state(controller.state)  # noqa: SLF001
        preview.pieces = {(7, 7): "N"}
        preview.turn = "white"
        preview.active_boards = {(0, 0)}
        preview.discovered_boards = [(0, 0)]
        preview.spawned_black_boards = {(0, 0)}
        preview.board_spawn_budgets = {(0, 0): 0}
        preview.reserve_budget = 0
        preview.moved_pawns = set()
        before = set(preview.discovered_boards)
        controller._refresh_active_boards(preview)  # noqa: SLF001
        move = next(move for move in controller._legal_moves(preview) if move.uci() == "7,7>8,9")  # noqa: SLF001
        controller._apply_move(preview, move, record=False)  # noqa: SLF001
        controller._refresh_active_boards(preview)  # noqa: SLF001

        self.assertGreater(len(preview.discovered_boards), len(before))

    def test_pieces_cannot_move_onto_unspawned_boards(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (7, 7): "N",
            (0, 0): "R",
            (20, 20): "k",
        }
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, 0)]
        controller.state.active_boards = {(0, 0)}
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        legal = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001

        self.assertNotIn("7,7>8,9", legal)
        self.assertNotIn("0,0>8,0", legal)

    def test_pieces_can_move_onto_spawned_revealed_boards(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (7, 7): "N",
            (0, 0): "R",
            (20, 20): "k",
        }
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, 0), (1, 1), (1, 0)]
        controller.state.active_boards = {(0, 0), (1, 1), (1, 0)}
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0, (1, 1): 1, (1, 0): 1}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        legal = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001

        self.assertIn("7,7>8,9", legal)
        self.assertIn("0,0>7,0", legal)

    def test_black_pieces_spawn_only_when_white_enters_board(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        preview = controller._clone_state(controller.state)  # noqa: SLF001
        target_board = (0, -1)
        target_squares = {
            square for square in preview.pieces
            if square[0] // 8 == target_board[0] and square[1] // 8 == target_board[1]
        }
        self.assertFalse(target_squares)
        self.assertIn(target_board, preview.discovered_boards)
        self.assertNotIn(target_board, preview.spawned_black_boards)

        move = next(
            move
            for move in controller._legal_moves(preview)  # noqa: SLF001
            if move.to_square[0] // 8 == target_board[0] and move.to_square[1] // 8 == target_board[1]
        )
        controller._apply_move(preview, move, record=False)  # noqa: SLF001

        spawned_squares = {
            square for square, piece in preview.pieces.items()
            if piece.islower() and square[0] // 8 == target_board[0] and square[1] // 8 == target_board[1]
        }
        self.assertTrue(spawned_squares)
        self.assertIn(target_board, preview.spawned_black_boards)

    def test_black_turn_is_skipped_when_black_has_no_pieces(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.turn = "black"
        controller.state.pieces = {square: piece for square, piece in controller.state.pieces.items() if piece.isupper()}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        self.assertEqual(controller.state.turn, "white")
        self.assertIsNone(controller.state.result)
        self.assertIn("white to move", controller.state.status)

    def test_blackless_status_update_skips_legal_move_probe(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
            }
        )

        controller.state.turn = "black"
        controller.state.pieces = {square: piece for square, piece in controller.state.pieces.items() if piece.isupper()}
        controller.state.reserve_budget = 9
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        with patch.object(controller, "_legal_moves", side_effect=AssertionError("legal move probe should be skipped")):
            controller._update_status(controller.state)  # noqa: SLF001

        self.assertEqual(controller.state.turn, "white")
        self.assertEqual(controller.state.status, "white to move")
        self.assertIsNone(controller.state.result)

    def test_blackless_legal_moves_skip_self_check_clones(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
            }
        )

        controller.state.turn = "white"
        controller.state.pieces = {(4, 0): "K"}
        controller.state.reserve_budget = 9
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.active_boards = {(0, 0)}

        with patch.object(controller, "_clone_state", side_effect=AssertionError("self-check clone should be skipped")):
            legal = controller._legal_moves(controller.state)  # noqa: SLF001

        self.assertTrue(legal)

    def test_safe_drops_skip_self_check_clones_on_unspawned_boards(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
            }
        )

        controller.state.turn = "white"
        controller.state.pieces = {(20, 20): "k"}
        controller.state.reserve_budget = 9
        controller.state.discovered_boards = [(0, 0), (1, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0, (1, 0): 9}
        controller.state.active_boards = {(0, 0), (1, 0)}

        with patch.object(controller, "_clone_state", side_effect=AssertionError("safe drops should not need previews")):
            legal = controller._legal_moves(controller.state)  # noqa: SLF001

        self.assertIn("drop:Q>8,0", {move.uci() for move in legal})

    def test_engine_search_restricts_safe_drops_to_attacks(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
            }
        )

        controller.state.turn = "white"
        controller.state.pieces = {
            (4, 0): "K",
            (12, 12): "k",
            (10, 8): "n",
        }
        controller.state.reserve_budget = 9
        controller.state.discovered_boards = [(0, 0), (1, 1)]
        controller.state.spawned_black_boards = {(0, 0), (1, 1)}
        controller.state.board_spawn_budgets = {(0, 0): 0, (1, 1): 1}
        controller.state.active_boards = {(0, 0), (1, 1)}

        full = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001
        restricted = {move.uci() for move in controller._legal_moves(controller.state, engine_search=True)}  # noqa: SLF001

        self.assertIn("drop:Q>8,9", full)
        self.assertNotIn("drop:Q>8,9", restricted)
        self.assertIn("drop:Q>10,10", restricted)
        self.assertLess(len(restricted), len(full))

    def test_move_order_prioritizes_saving_attacked_major_piece_over_pawn_push(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
            }
        )

        controller.state.pieces = {
            (7, 0): "K",
            (4, 0): "R",
            (4, 4): "q",
            (1, 6): "p",
        }
        controller.state.turn = "black"
        controller.state.discovered_boards = [(0, 0)]
        controller.state.active_boards = {(0, 0)}
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}

        legal = controller._legal_moves(controller.state, engine_search=True)  # noqa: SLF001
        ordered = controller._order_moves(controller.state, legal)  # noqa: SLF001
        pawn_pushes = {move.uci() for move in legal if move.from_square == (1, 6)}

        self.assertTrue(pawn_pushes)
        self.assertEqual(ordered[0].from_square, (4, 4))
        self.assertNotIn(ordered[0].uci(), pawn_pushes)

    def test_time_mode_hydro_candidates_include_active_plus_top_passive_moves(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "time",
                "engine_time_limit": 6.0,
            }
        )

        controller.state.pieces = {
            (7, 0): "K",
            (4, 0): "R",
            (4, 4): "q",
            (1, 6): "p",
            (2, 6): "p",
            (3, 6): "p",
            (5, 6): "p",
            (6, 6): "p",
        }
        controller.state.turn = "black"
        controller.state.discovered_boards = [(0, 0)]
        controller.state.active_boards = {(0, 0)}
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}

        legal = controller._legal_moves(controller.state, engine_search=True)  # noqa: SLF001
        candidates = controller._hydro_candidates(controller.state, legal, depth_hint=2)  # noqa: SLF001
        candidate_text = {move.uci() for move in candidates}
        active = [move for move in legal if controller._is_active_move(controller.state, move)]  # noqa: SLF001
        passive_candidates = [move for move in candidates if not controller._is_active_move(controller.state, move)]  # noqa: SLF001

        self.assertTrue(candidates)
        self.assertTrue(active)
        self.assertTrue(all(move in candidates for move in active))
        self.assertLessEqual(len(passive_candidates), 12)
        self.assertIn("4,4>4,0", candidate_text)
        self.assertIn("1,6>1,5", candidate_text)

    def test_move_history_uses_clean_compact_notation(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (7, 0): "R",
            (7, -3): "p",
        }
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, 0), (0, -1)]
        controller.state.active_boards = {(0, 0), (0, -1)}
        controller.state.spawned_black_boards = {(0, 0), (0, -1)}
        controller.state.board_spawn_budgets = {(0, 0): 0, (0, -1): 1}

        controller._apply_move(controller.state, CivMove((7, 0), (7, -3)))  # noqa: SLF001

        self.assertEqual(
            controller.state.move_history[-1],
            "WR (7, 0) x BP (7, -3)",
        )

    def test_undo_restores_previous_human_move_state(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {(0, 0): "R"}
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, 0)]
        controller.state.active_boards = {(0, 0)}
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}

        controller.play_move("0,0>1,0")
        payload = controller.undo()

        self.assertEqual(controller.state.pieces, {(0, 0): "R"})
        self.assertEqual(controller.state.turn, "white")
        self.assertFalse(payload["can_undo"])

    def test_undo_after_engine_reply_returns_to_human_turn(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
            }
        )

        controller.state.pieces = {(0, 0): "R", (4, -4): "p"}
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, -1), (0, 0)]
        controller.state.active_boards = {(0, -1), (0, 0)}
        controller.state.spawned_black_boards = {(0, -1), (0, 0)}
        controller.state.board_spawn_budgets = {(0, -1): 1, (0, 0): 0}

        controller.play_move("0,0>1,0")
        with patch.object(controller, "_choose_hydro_move", side_effect=lambda state, legal: legal[0]):
            controller.play_engine_turn()

        controller.undo()

        self.assertEqual(controller.state.pieces, {(0, 0): "R", (4, -4): "p"})
        self.assertEqual(controller.state.turn, "white")

    def test_move_sentence_does_not_include_unspawned_black_pieces(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "time",
            }
        )

        controller.state.active_boards = {(-1, -1), (-1, 0), (0, -2), (0, -1), (0, 0), (1, -1), (1, 0)}
        controller.state.discovered_boards = [(0, 0), (0, -1), (-1, 0), (1, 0), (-1, -1), (1, -1), (0, -2)]
        controller.state.spawned_black_boards = {(0, -1), (0, 0)}
        controller.state.board_spawn_budgets = {
            (0, 0): 0,
            (0, -1): 1,
            (-1, 0): 2,
            (1, 0): 3,
            (-1, -1): 4,
            (1, -1): 5,
            (0, -2): 6,
        }
        controller.state.turn = "black"
        controller.state.pieces = {
            (6, -3): "p",
            (7, -3): "R",
            (0, 0): "R",
            (1, 0): "N",
            (2, 0): "B",
            (3, 0): "Q",
            (4, 0): "K",
            (5, 0): "B",
            (6, 0): "N",
            (0, 1): "P",
            (1, 1): "P",
            (2, 1): "P",
            (3, 1): "P",
            (4, 1): "P",
            (5, 1): "P",
            (6, 1): "P",
            (7, 1): "P",
        }
        controller.state.moved_pawns = {(6, -3)}

        preview = controller._clone_state(controller.state)  # noqa: SLF001
        controller._apply_move(preview, CivMove((6, -3), (5, -3)), record=False, spawn_black=False)  # noqa: SLF001
        sentence = controller._move_sentence(preview, CivMove((7, -3), (14, -3)))  # noqa: SLF001

        self.assertEqual(sentence, "White's rook can move to 14,-3.")
        self.assertEqual(
            sorted((square, piece) for square, piece in preview.pieces.items() if piece.islower()),
            [((5, -3), "p")],
        )

    def test_real_white_board_entry_still_spawns_black_pieces(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {(7, -3): "R"}
        controller.state.turn = "white"
        controller.state.discovered_boards = [(0, -1), (1, -1)]
        controller.state.active_boards = {(0, -1), (1, -1)}
        controller.state.spawned_black_boards = {(0, -1)}
        controller.state.board_spawn_budgets = {(0, -1): 1, (1, -1): 5}

        controller._apply_move(controller.state, CivMove((7, -3), (14, -3)))  # noqa: SLF001

        self.assertIn((1, -1), controller.state.spawned_black_boards)
        self.assertTrue(any(piece.islower() for piece in controller.state.pieces.values()))

    def test_arcade_score_uses_flat_capture_and_loss_values(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        state = controller._clone_state(controller.state)  # noqa: SLF001
        state.pieces = {
            (0, 0): "Q",
            (1, 1): "n",
            (2, 2): "q",
            (3, 3): "P",
        }
        state.arcade_score = 0
        controller._update_arcade_score(state, "Q", "n")  # noqa: SLF001
        controller._update_arcade_score(state, "q", "P")  # noqa: SLF001

        self.assertEqual(state.arcade_score, 10)

    def test_spawn_risk_counts_only_discovered_unspawned_enterable_boards(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        state = controller._clone_state(controller.state)  # noqa: SLF001
        state.pieces = {(7, 7): "N"}
        state.turn = "white"
        state.active_boards = {(0, 0), (1, 1)}
        state.discovered_boards = [(0, 0), (1, 1)]
        state.spawned_black_boards = {(0, 0)}
        state.board_spawn_budgets = {(0, 0): 0, (1, 1): 2}
        state.reserve_budget = 0
        state.moved_pawns = set()

        risk = controller._expected_spawn_on_entry_material(state)  # noqa: SLF001
        self.assertEqual(risk, 200)

        state.spawned_black_boards.add((1, 1))
        reduced_risk = controller._expected_spawn_on_entry_material(state)  # noqa: SLF001
        self.assertEqual(reduced_risk, 0)

    def test_drop_spends_reserve_budget(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {}
        controller.state.turn = "white"
        controller.state.reserve_budget = 5
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.active_boards = {(0, 0)}

        legal_moves = {move.uci() for move in controller._legal_moves(controller.state)}  # noqa: SLF001
        self.assertIn("drop:R>0,0", legal_moves)
        self.assertNotIn("drop:Q>0,0", legal_moves)

        move = next(move for move in controller._legal_moves(controller.state) if move.uci() == "drop:R>0,0")  # noqa: SLF001
        controller._apply_move(controller.state, move, record=False)  # noqa: SLF001
        self.assertEqual(controller.state.reserve_budget, 0)

    def test_repetition_is_recorded_as_white_loss(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (0, 0): "K",
            (3, 3): "N",
            (7, 7): "k",
        }
        controller.state.turn = "white"
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.moved_pawns = set()
        controller.state.move_history = []
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        for move_text in ("3,3>4,5", "7,7>6,7", "4,5>3,3", "6,7>7,7", "3,3>4,5", "7,7>6,7", "4,5>3,3", "6,7>7,7"):
            controller.play_move(move_text)

        self.assertEqual(controller.state.status, "repetition loss, black wins")
        self.assertEqual(controller.state.result, "black wins by repetition")

    def test_preview_repetition_scores_as_terminal_loss_for_white(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (0, 0): "K",
            (3, 3): "N",
            (7, 7): "k",
        }
        controller.state.turn = "white"
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.moved_pawns = set()
        controller.state.move_history = []
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        for move_text in ("3,3>4,5", "7,7>6,7", "4,5>3,3", "6,7>7,7", "3,3>4,5", "7,7>6,7", "4,5>3,3"):
            move = controller._parse_move(move_text)  # noqa: SLF001
            self.assertIsNotNone(move)
            controller._apply_move(controller.state, move, record=True)  # noqa: SLF001

        self.assertEqual(controller.state.turn, "black")
        controller._update_status(controller.state)  # noqa: SLF001
        self.assertIsNone(controller.state.result)

        preview = controller._clone_state(controller.state)  # noqa: SLF001
        repeat_move = controller._parse_move("6,7>7,7")  # noqa: SLF001
        self.assertIsNotNone(repeat_move)
        controller._apply_move(preview, repeat_move, record=False)  # noqa: SLF001

        self.assertEqual(controller._evaluate(preview), -1_000_000)  # noqa: SLF001
        self.assertEqual(controller._evaluate_with_hydro(preview), -1_000_000)  # noqa: SLF001

    def test_white_repetition_loss_moves_are_forbidden_for_hydro_root(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
            }
        )

        controller.state.pieces = {
            (0, 0): "K",
            (4, 5): "N",
            (7, 7): "k",
        }
        controller.state.turn = "white"
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.moved_pawns = set()
        controller.state.move_history = []
        repeated_state = controller._clone_state(controller.state)  # noqa: SLF001
        repeated_state.pieces.pop((4, 5))
        repeated_state.pieces[(3, 3)] = "N"
        repeated_state.turn = "black"
        repeated = controller._serialize_position(repeated_state)  # noqa: SLF001
        controller.state.position_history = [repeated, repeated]

        legal = controller._legal_moves(controller.state)  # noqa: SLF001
        forbidden = {move.uci() for move in controller._root_repetition_loss_moves(controller.state, legal)}  # noqa: SLF001

        self.assertIn("4,5>3,3", forbidden)
        self.assertLess(len(forbidden), len(legal))

    def test_blackless_preview_repetition_scores_as_white_loss(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
            }
        )

        controller.state.pieces = {(0, 0): "K", (3, 3): "N"}
        controller.state.turn = "white"
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.moved_pawns = set()
        repeated = controller._serialize_position(controller.state)  # noqa: SLF001
        controller.state.position_history = [repeated, repeated]

        preview = controller._clone_state(controller.state)  # noqa: SLF001
        move = controller._parse_move("3,3>4,5")  # noqa: SLF001
        self.assertIsNotNone(move)
        controller._apply_move(preview, move, record=False)  # noqa: SLF001
        return_move = controller._parse_move("4,5>3,3")  # noqa: SLF001
        self.assertIsNotNone(return_move)
        preview.turn = "white"
        controller._apply_move(preview, return_move, record=False)  # noqa: SLF001

        self.assertEqual(preview.turn, "black")
        self.assertFalse(any(piece.islower() for piece in preview.pieces.values()))
        self.assertTrue(controller._is_white_repetition_loss(preview))  # noqa: SLF001
        self.assertEqual(controller._evaluate(preview), 1_000_000)  # noqa: SLF001
        self.assertEqual(controller._evaluate_with_hydro(preview), 1_000_000)  # noqa: SLF001

    def test_hydro_wrapper_evaluation_does_not_penalize_discovered_board_risk(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "human",
                "search_mode": "depth",
                "search_depth": 1,
            }
        )

        controller.state.pieces = {(4, 0): "K"}
        controller.state.turn = "white"
        controller.state.reserve_budget = 0
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001
        controller._update_status(controller.state)  # noqa: SLF001

        baseline = controller._evaluate_with_hydro(controller.state)  # noqa: SLF001

        risky = controller._clone_state(controller.state)  # noqa: SLF001
        risky.discovered_boards = [(0, 0), (1, 0)]
        risky.active_boards = {(0, 0), (1, 0)}
        risky.board_spawn_budgets = {(0, 0): 0, (1, 0): 9}
        risky.position_history = [controller._serialize_position(risky)]  # noqa: SLF001
        controller._update_status(risky)  # noqa: SLF001

        self.assertEqual(controller._evaluate_with_hydro(risky), baseline)  # noqa: SLF001

    def test_evaluation_penalizes_black_piece_moved_into_capture(self) -> None:
        controller = ChessCivController()
        controller.new_game({"white_control": "human", "black_control": "hydro"})

        safe = controller._clone_state(controller.state)  # noqa: SLF001
        safe.pieces = {
            (0, 0): "K",
            (3, 3): "B",
            (5, 5): "p",
        }
        safe.turn = "black"
        safe.active_boards = {(0, 0)}
        safe.discovered_boards = [(0, 0)]
        safe.spawned_black_boards = {(0, 0)}
        safe.board_spawn_budgets = {(0, 0): 0}
        safe.position_history = [controller._serialize_position(safe)]  # noqa: SLF001

        hanging = controller._clone_state(safe)  # noqa: SLF001
        hanging.pieces.pop((5, 5))
        hanging.pieces[(4, 4)] = "p"
        hanging.position_history = [controller._serialize_position(hanging)]  # noqa: SLF001

        self.assertLess(controller._evaluate(safe), controller._evaluate(hanging))  # noqa: SLF001

    def test_move_order_penalizes_pawn_push_into_direct_capture(self) -> None:
        controller = ChessCivController()
        controller.new_game({"white_control": "human", "black_control": "hydro"})

        controller.state.pieces = {
            (0, 0): "K",
            (3, 3): "B",
            (4, 5): "p",
        }
        controller.state.turn = "black"
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}

        safe_move = next(move for move in controller._legal_moves(controller.state) if move.uci() == "4,5>4,6")  # noqa: SLF001
        bad_move = next(move for move in controller._legal_moves(controller.state) if move.uci() == "4,5>4,4")  # noqa: SLF001

        self.assertGreater(
            controller._move_order_score(controller.state, safe_move),  # noqa: SLF001
            controller._move_order_score(controller.state, bad_move),  # noqa: SLF001
        )

    def test_legal_direct_hydro_move_is_accepted_without_wrapper_override(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "human",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 2,
            }
        )

        controller.state.pieces = {
            (4, -4): "p",
            (7, -3): "R",
            (4, 0): "K",
        }
        controller.state.turn = "black"
        controller.state.discovered_boards = [(0, -1), (0, 0)]
        controller.state.active_boards = {(0, -1), (0, 0)}
        controller.state.spawned_black_boards = {(0, -1), (0, 0)}
        controller.state.board_spawn_budgets = {(0, -1): 1, (0, 0): 0}
        controller.state.moved_pawns = {(4, -4)}

        legal = controller._legal_moves(controller.state)  # noqa: SLF001
        bad_move = next(move for move in legal if move.uci() == "4,-4>4,-3")

        with patch.object(controller.hydro, "best_move", return_value=HydroChessResult(move_text=bad_move.uci(), eval_cp=0)):
            chosen = controller._choose_hydro_move(controller.state, legal)  # noqa: SLF001

        self.assertEqual(chosen.uci(), bad_move.uci())
        self.assertNotIn("Hydro returned illegal move", controller.state.move_history)

    def test_tenth_discovered_board_spawns_black_king(self) -> None:
        controller = ChessCivController()
        controller.new_game({"white_control": "human", "black_control": "human"})

        state = controller._clone_state(controller.state)  # noqa: SLF001
        board = (4, 4)
        state.board_spawn_budgets[board] = 9
        controller._populate_black_board(state, board, 9)  # noqa: SLF001

        king_squares = [
            square for square, piece in state.pieces.items()
            if piece == "k" and square[0] // 8 == board[0] and square[1] // 8 == board[1]
        ]
        self.assertEqual(len(king_squares), 1)

    def test_black_king_checkmate_converts_to_white_king_and_scores(self) -> None:
        controller = ChessCivController()
        controller.new_game({"white_control": "human", "black_control": "human"})

        controller.state.pieces = {
            (2, 2): "K",
            (0, 2): "R",
            (2, 0): "R",
            (0, 0): "k",
        }
        controller.state.turn = "black"
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.move_history = []
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        controller._update_status(controller.state)  # noqa: SLF001

        self.assertEqual(controller.state.pieces.get((0, 0)), "K")
        self.assertEqual(controller.state.arcade_score, 1000)
        self.assertIsNone(controller.state.result)

    def test_extra_white_king_increases_capture_budget(self) -> None:
        controller = ChessCivController()
        controller.new_game({"white_control": "human", "black_control": "human"})

        controller.state.pieces = {
            (0, 0): "K",
            (1, 1): "K",
            (2, 2): "Q",
            (3, 3): "n",
        }
        controller.state.turn = "white"
        controller.state.reserve_budget = 0
        controller.state.active_boards = {(0, 0)}
        controller.state.discovered_boards = [(0, 0)]
        controller.state.spawned_black_boards = {(0, 0)}
        controller.state.board_spawn_budgets = {(0, 0): 0}
        controller.state.move_history = []
        controller.state.position_history = [controller._serialize_position(controller.state)]  # noqa: SLF001

        controller.play_move("2,2>3,3")

        self.assertEqual(controller.state.reserve_budget, 4)

    def test_hydro_match_applies_depth_limit_to_both_sides(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 3,
            }
        )

        calls: list[tuple[list[str], str]] = []

        def fake_run(command, *, input, text, capture_output, cwd, check):
            self.assertTrue(text)
            self.assertTrue(capture_output)
            self.assertFalse(check)
            calls.append((list(command), input))
            return subprocess.CompletedProcess(command, 0, stdout="bestmove 0,0>0,1\n", stderr="")

        with patch.object(controller.hydro, "_ensure_binary", return_value=HYDRO_BINARY):
            with patch("chessbots.hydrochess_bridge.subprocess.run", side_effect=fake_run):
                controller.state.turn = "white"
                controller.hydro.analyze_state(controller.state, controller.config)
                controller.state.turn = "black"
                controller.hydro.analyze_state(controller.state, controller.config)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][-2:], ["--depth", "3"])
        self.assertEqual(calls[1][0][-2:], ["--depth", "3"])
        self.assertIn('] w ', calls[0][1])
        self.assertIn('] b ', calls[1][1])

    def test_hydrochess_bridge_sends_forbidden_repetition_root_moves(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "depth",
                "search_depth": 3,
            }
        )

        calls: list[list[str]] = []

        def fake_run(command, *, input, text, capture_output, cwd, check):
            self.assertTrue(input)
            self.assertTrue(text)
            self.assertTrue(capture_output)
            self.assertFalse(check)
            calls.append(list(command))
            return subprocess.CompletedProcess(command, 0, stdout="bestmove 0,0>0,1\n", stderr="")

        with patch.object(controller.hydro, "_ensure_binary", return_value=HYDRO_BINARY):
            with patch("chessbots.hydrochess_bridge.subprocess.run", side_effect=fake_run):
                controller.hydro.analyze_state(
                    controller.state,
                    controller.config,
                    forbidden_root_moves=["3,3>4,5"],
                )

        self.assertIn("--forbid-root", calls[0])
        self.assertIn("3,3>4,5", calls[0])
        self.assertEqual(calls[0][-2:], ["--depth", "3"])

    def test_hydro_match_applies_time_limit_to_both_sides(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "time",
                "engine_time_limit": 0.2,
            }
        )

        calls: list[tuple[list[str], str]] = []

        def fake_run(command, *, input, text, capture_output, cwd, check):
            self.assertTrue(text)
            self.assertTrue(capture_output)
            self.assertFalse(check)
            calls.append((list(command), input))
            return subprocess.CompletedProcess(command, 0, stdout="bestmove 0,0>0,1\n", stderr="")

        with patch.object(controller.hydro, "_ensure_binary", return_value=HYDRO_BINARY):
            with patch("chessbots.hydrochess_bridge.subprocess.run", side_effect=fake_run):
                controller.state.turn = "white"
                controller.hydro.analyze_state(controller.state, controller.config)
                controller.state.turn = "black"
                controller.hydro.analyze_state(controller.state, controller.config)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][-2:], ["--time-ms", "200"])
        self.assertEqual(calls[1][0][-2:], ["--time-ms", "200"])
        self.assertIn('] w ', calls[0][1])
        self.assertIn('] b ', calls[1][1])

    def test_hydro_turn_timers_are_recorded_by_color(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
            }
        )

        def slow_first_move(state, legal):
            time.sleep(0.001)
            return legal[0]

        with patch.object(controller, "_choose_hydro_move", side_effect=slow_first_move):
            controller.play_engine_turn()
            white_timer = controller.payload()["hydro_turn_timers"]["white"]
            self.assertIsNotNone(white_timer)
            self.assertGreater(white_timer, 0)
            self.assertIsNone(controller.payload()["hydro_turn_timers"]["black"])

            controller.play_engine_turn()
            timers = controller.payload()["hydro_turn_timers"]

        self.assertEqual(timers["white"], white_timer)
        self.assertIsNotNone(timers["black"])
        self.assertGreater(timers["black"], 0)

    def test_time_mode_hydro_candidates_do_not_preview_all_budget_drops(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "time",
                "engine_time_limit": 0.1,
            }
        )

        controller.state.turn = "white"
        controller.state.reserve_budget = 3
        controller.state.discovered_boards = [(0, 0), (1, 0), (0, 1)]
        controller.state.active_boards = set(controller.state.discovered_boards)
        legal = controller._drop_moves(controller.state)  # noqa: SLF001
        self.assertGreater(len(legal), 5)

        with patch.object(controller, "_clone_state", side_effect=AssertionError("candidate ordering should stay cheap")):
            candidates = controller._hydro_candidates(controller.state, legal, depth_hint=2)  # noqa: SLF001

        self.assertLess(len(candidates), len(legal))

    def test_time_mode_hydro_leaf_uses_remaining_time(self) -> None:
        controller = ChessCivController()
        controller.new_game(
            {
                "white_control": "hydro",
                "black_control": "hydro",
                "search_mode": "time",
                "engine_time_limit": 1.0,
            }
        )

        controller.state.turn = "white"
        controller.state.pieces = {(4, 0): "K", (4, 7): "k", (0, 6): "p"}
        legal = [CivMove((4, 0), (4, 1))]
        recorded: list[int | None] = []

        def fake_analyze(state, config, *, depth_override=None, time_ms_override=None):
            recorded.append(time_ms_override)
            return HydroChessResult(move_text="4,0>4,1", eval_cp=0)

        with patch.object(controller.hydro, "analyze_state", side_effect=fake_analyze):
            controller._evaluate_with_hydro(  # noqa: SLF001
                controller.state,
                legal,
                deadline=time.perf_counter() + 0.05,
            )

        self.assertEqual(len(recorded), 1)
        self.assertIsNotNone(recorded[0])
        self.assertLessEqual(recorded[0], 50)


if __name__ == "__main__":
    unittest.main()
