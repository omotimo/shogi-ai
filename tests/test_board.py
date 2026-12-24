import random
import unittest

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, PAWN, STARTPOS_SFEN, WHITE, move_is_drop, move_drop_pt


class TestBoardRules(unittest.TestCase):
    def test_startpos_legal_move_count(self):
        board = Board(STARTPOS_SFEN)
        moves = board.generate_legal_moves()
        self.assertEqual(len(moves), 30)

    def test_sfen_roundtrip(self):
        sfens = [
            STARTPOS_SFEN,
            "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
            "4k4/9/4G4/9/9/9/9/9/4K4 b P2r 15",
        ]
        for s in sfens:
            b = Board(s)
            self.assertEqual(b.to_sfen(), s)

    def test_csa_move_roundtrip(self):
        board = Board(STARTPOS_SFEN)
        for m in board.generate_legal_moves():
            csa = board.move_to_csa(m)
            m2 = board.csa_to_move(csa)
            self.assertEqual(m, m2, f"Mismatch for CSA move {csa}")

    def test_make_unmake_preserves_state_and_hash(self):
        board = Board(STARTPOS_SFEN)
        rng = random.Random(123)
        snapshots = []
        for _ in range(40):
            snapshots.append(
                (
                    board.pieces.copy(),
                    [board.hands[0].copy(), board.hands[1].copy()],
                    board.turn,
                    board.king_sq.copy(),
                    board.zobrist_hash,
                    board.ply,
                )
            )
            moves = board.generate_legal_moves()
            self.assertTrue(moves)
            board.make_move(rng.choice(moves))

        for snap in reversed(snapshots):
            board.unmake_move()
            pieces, hands, turn, ksq, h, ply = snap
            self.assertEqual(board.pieces, pieces)
            self.assertEqual(board.hands, hands)
            self.assertEqual(board.turn, turn)
            self.assertEqual(board.king_sq, ksq)
            self.assertEqual(board.zobrist_hash, h)
            self.assertEqual(board.ply, ply)
            self.assertEqual(board.zobrist_hash, board._compute_full_hash())

    def test_nifu_forbidden(self):
        # Black has an unpromoted pawn on 7g (file 7), plus a pawn in hand
        board = Board("4k4/9/9/9/9/9/2P6/9/4K4 b P 1")
        legal_usi = {board.move_to_usi(m) for m in board.generate_legal_moves()}
        for rank in "bcdefghi":
            self.assertNotIn(f"P*7{rank}", legal_usi)
        # Dropping on file 6 should be allowed
        self.assertIn("P*6e", legal_usi)

    def test_dead_piece_drops_and_forced_promotion(self):
        # Black has P, L, N in hand
        board = Board("4k4/9/9/9/9/9/9/9/4K4 b PLN 1")
        legal_usi = {board.move_to_usi(m) for m in board.generate_legal_moves()}
        # No pawn or lance drop on rank a (1st rank)
        self.assertNotIn("P*1a", legal_usi)
        self.assertNotIn("L*1a", legal_usi)
        # No knight drop on rank a or b
        self.assertNotIn("N*1a", legal_usi)
        self.assertNotIn("N*1b", legal_usi)
        self.assertIn("N*1c", legal_usi)

        # Black pawn on 5b must promote when moving to 5a
        b2 = Board("9/4P4/9/9/9/9/9/9/4K4 b - 1")
        moves = [b2.move_to_usi(m) for m in b2.generate_legal_moves() if b2.move_to_usi(m).startswith("5b")]
        self.assertEqual(moves, ["5b5a+"])

    def test_uchifuzume_forbidden_but_tsukifuzume_allowed(self):
        # Uchifuzume: White king on 5a, blocked on 4a and 6a by own rooks.
        # Black Gold on 5c guards 5b, 4b, 6b.
        # Dropping P*5b would be checkmate -> MUST be forbidden.
        b_drop = Board("3rkr3/9/4G4/9/9/9/9/9/4K4 b P 1")
        legal_drop_usi = {b_drop.move_to_usi(m) for m in b_drop.generate_legal_moves()}
        self.assertNotIn("P*5b", legal_drop_usi)

        # Tsukifuzume: Same shape, except Black pawn starts on 5c (defended by Gold on 5d)
        # and advances to 5b -> MUST be legal!
        b_push = Board("3rkr3/9/4P4/4G4/9/9/9/9/4K4 b - 1")
        legal_push_usi = {b_push.move_to_usi(m) for m in b_push.generate_legal_moves()}
        self.assertIn("5c5b", legal_push_usi)

    def test_cannot_leave_king_in_check(self):
        # Black king on 5i is attacked by White rook on 5a
        board = Board("4r4/9/9/9/9/9/9/9/4K4 b - 1")
        for m in board.generate_legal_moves():
            board.make_move(m)
            self.assertFalse(board.is_in_check(BLACK))
            board.unmake_move()

    def test_sennichite_detection(self):
        board = Board(STARTPOS_SFEN)
        # Repeat a 4-move cycle with rooks: 2h3h, 8b7b, 3h2h, 7b8b
        cycle = ["2h3h", "8b7b", "3h2h", "7b8b"]
        for rep in range(3):
            for u in cycle:
                m = board.usi_to_move(u)
                board.make_move(m)
            if rep < 2:
                self.assertEqual(board.is_sennichite(), 0)
            else:
                self.assertEqual(board.is_sennichite(), 1)


if __name__ == "__main__":
    unittest.main()
