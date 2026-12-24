"""Shogi board representation, move generation, rules, and format conversions."""

from __future__ import annotations

from typing import Optional

from .constants import (
    BISHOP,
    BISHOP_RAYS,
    BLACK,
    CAN_PROMOTE,
    CSA_TO_PT,
    CSA_TO_SQ,
    DIAG_STEPS,
    DRAGON,
    DROP_OFFSET,
    DROP_USI,
    EMPTY,
    GOLD,
    HAND_PIECE_TYPES,
    HORSE,
    IN_PROMO_ZONE,
    KING,
    KNIGHT,
    LANCE,
    LANCE_RAYS,
    MOVE_NONE,
    NUM_SQ,
    ORTHO_STEPS,
    PAWN,
    PIECE_TYPE_MASK,
    PROMOTE_MAP,
    PRO_KNIGHT,
    PRO_LANCE,
    PRO_PAWN,
    PRO_SILVER,
    PT_TO_CSA,
    PT_TO_KANJI,
    PT_TO_SFEN,
    ROOK,
    ROOK_RAYS,
    SFEN_TO_PT,
    SILVER,
    SQ_TO_CSA,
    SQ_TO_USI,
    STARTPOS_SFEN,
    STEP_ATTACKERS_FROM,
    STEP_MOVES,
    UNPROMOTE_MAP,
    USI_TO_DROP_PT,
    USI_TO_SQ,
    WHITE,
    WHITE_FLAG,
    ZOBRIST_BOARD,
    ZOBRIST_HAND,
    ZOBRIST_TURN,
    encode_move,
    make_piece,
    move_captured,
    move_drop_pt,
    move_from_sq,
    move_is_drop,
    move_is_promote,
    move_piece,
    move_to_sq,
    piece_color,
    piece_type,
)

# Precomputed piece sets for reverse attack checks
_GOLD_LIKE_PTS = (GOLD, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER)


class Board:
    """Fast, self-contained Shogi board with full legality checking."""

    def __init__(self, sfen: Optional[str] = None) -> None:
        self.pieces: list[int] = [EMPTY] * NUM_SQ
        self.hands: list[list[int]] = [[0] * 8, [0] * 8]
        self.turn: int = BLACK
        self.king_sq: list[int] = [-1, -1]
        self.zobrist_hash: int = 0
        self.ply: int = 1  # 1-based move number (as in SFEN)

        # Undo & repetition stacks
        self._history: list[tuple[int, int, int, int, int, int, int]] = []
        self.hash_history: list[int] = []
        self.check_history: list[bool] = []  # whether the side to move at each ply was in check
        self.move_history: list[int] = []

        # Optional evaluator listener for incremental NNUE updates
        self.evaluator = None

        if sfen is None:
            self.set_sfen(STARTPOS_SFEN)
        else:
            self.set_sfen(sfen)

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.pieces = self.pieces.copy()
        b.hands = [self.hands[0].copy(), self.hands[1].copy()]
        b.turn = self.turn
        b.king_sq = self.king_sq.copy()
        b.zobrist_hash = self.zobrist_hash
        b.ply = self.ply
        b._history = self._history.copy()
        b.hash_history = self.hash_history.copy()
        b.check_history = self.check_history.copy()
        b.move_history = self.move_history.copy()
        b.evaluator = None
        return b

    def attach_evaluator(self, evaluator) -> None:
        self.evaluator = evaluator
        if evaluator is not None:
            evaluator.on_reset(self)

    def _compute_full_hash(self) -> int:
        h = 0
        pieces = self.pieces
        zb = ZOBRIST_BOARD
        for sq in range(NUM_SQ):
            p = pieces[sq]
            if p:
                h ^= zb[p][sq]
        zh = ZOBRIST_HAND
        for color in (BLACK, WHITE):
            hand = self.hands[color]
            for pt in HAND_PIECE_TYPES:
                cnt = hand[pt]
                if cnt:
                    h ^= zh[color][pt][cnt]
        if self.turn == WHITE:
            h ^= ZOBRIST_TURN
        return h

    def set_sfen(self, sfen: str) -> None:
        parts = sfen.strip().split()
        if parts and parts[0] == "sfen":
            parts = parts[1:]
        if not parts:
            raise ValueError(f"Invalid SFEN: {sfen!r}")

        board_str = parts[0]
        turn_str = parts[1] if len(parts) > 1 else "b"
        hand_str = parts[2] if len(parts) > 2 else "-"
        ply_str = parts[3] if len(parts) > 3 else "1"

        self.pieces = [EMPTY] * NUM_SQ
        self.hands = [[0] * 8, [0] * 8]
        self.king_sq = [-1, -1]

        ranks = board_str.split("/")
        if len(ranks) != 9:
            raise ValueError(f"SFEN board must have 9 ranks: {board_str!r}")

        for r, rank_str in enumerate(ranks):
            f = 0
            i = 0
            n = len(rank_str)
            while i < n:
                ch = rank_str[i]
                if ch.isdigit():
                    f += int(ch)
                    i += 1
                    continue
                promoted = False
                if ch == "+":
                    promoted = True
                    i += 1
                    ch = rank_str[i]
                color = BLACK if ch.isupper() else WHITE
                key = ("+" if promoted else "") + ch.upper()
                pt = SFEN_TO_PT[key]
                p = make_piece(color, pt)
                sq = r * 9 + f
                self.pieces[sq] = p
                if pt == KING:
                    self.king_sq[color] = sq
                f += 1
                i += 1
            if f != 9:
                raise ValueError(f"SFEN rank {r} has {f} squares: {rank_str!r}")

        self.turn = BLACK if turn_str == "b" else WHITE

        if hand_str != "-":
            i = 0
            n = len(hand_str)
            while i < n:
                count = 0
                while i < n and hand_str[i].isdigit():
                    count = count * 10 + int(hand_str[i])
                    i += 1
                if count == 0:
                    count = 1
                ch = hand_str[i]
                i += 1
                color = BLACK if ch.isupper() else WHITE
                pt = SFEN_TO_PT[ch.upper()]
                self.hands[color][pt] += count

        self.ply = int(ply_str)
        self.zobrist_hash = self._compute_full_hash()
        self._history = []
        self.move_history = []
        self.hash_history = [self.zobrist_hash]
        self.check_history = [self.is_in_check(self.turn)]

        if self.evaluator is not None:
            self.evaluator.on_reset(self)

    def to_sfen(self, include_ply: bool = True) -> str:
        ranks = []
        for r in range(9):
            empty = 0
            row = []
            for f in range(9):
                p = self.pieces[r * 9 + f]
                if p == EMPTY:
                    empty += 1
                else:
                    if empty:
                        row.append(str(empty))
                        empty = 0
                    s = PT_TO_SFEN[piece_type(p)]
                    if piece_color(p) == WHITE:
                        s = s.lower()
                    row.append(s)
            if empty:
                row.append(str(empty))
            ranks.append("".join(row))
        board_str = "/".join(ranks)
        turn_str = "b" if self.turn == BLACK else "w"

        hand_parts = []
        for color in (BLACK, WHITE):
            for pt in (ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN):
                cnt = self.hands[color][pt]
                if cnt > 0:
                    s = PT_TO_SFEN[pt]
                    if color == WHITE:
                        s = s.lower()
                    hand_parts.append((str(cnt) if cnt > 1 else "") + s)
        hand_str = "".join(hand_parts) if hand_parts else "-"
        if include_ply:
            return f"{board_str} {turn_str} {hand_str} {self.ply}"
        return f"{board_str} {turn_str} {hand_str}"

    def sfen_key(self) -> str:
        return self.to_sfen(include_ply=False)

    def set_csa_position(self, lines: list[str]) -> None:
        """Parse CSA position lines (P1..P9, P+, P-, +, -)."""
        self.pieces = [EMPTY] * NUM_SQ
        self.hands = [[0] * 8, [0] * 8]
        self.king_sq = [-1, -1]
        self.turn = BLACK
        has_board = False

        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if len(line) >= 2 and line[0] == "P" and line[1] in "123456789":
                has_board = True
                r = int(line[1]) - 1
                body = line[2:]
                for f in range(9):
                    cell = body[f * 3 : f * 3 + 3]
                    if not cell or cell[0] == " " or "*" in cell:
                        continue
                    color = BLACK if cell[0] == "+" else WHITE
                    pt = CSA_TO_PT[cell[1:3]]
                    sq = r * 9 + f
                    self.pieces[sq] = make_piece(color, pt)
                    if pt == KING:
                        self.king_sq[color] = sq
            elif line.startswith("P+") or line.startswith("P-"):
                color = BLACK if line[1] == "+" else WHITE
                body = line[2:]
                for i in range(0, len(body), 4):
                    chunk = body[i : i + 4]
                    if len(chunk) < 4:
                        break
                    sq_part = chunk[:2]
                    pt_str = chunk[2:4]
                    if pt_str == "AL":
                        continue
                    pt = CSA_TO_PT[pt_str]
                    if sq_part == "00":
                        self.hands[color][pt] += 1
                    else:
                        sq = CSA_TO_SQ[sq_part]
                        self.pieces[sq] = make_piece(color, pt)
                        if pt == KING:
                            self.king_sq[color] = sq
            elif line == "+":
                self.turn = BLACK
            elif line == "-":
                self.turn = WHITE

        if not has_board and self.king_sq[0] == -1 and self.king_sq[1] == -1:
            self.set_sfen(STARTPOS_SFEN)
            return

        self.ply = 1
        self.zobrist_hash = self._compute_full_hash()
        self._history = []
        self.move_history = []
        self.hash_history = [self.zobrist_hash]
        self.check_history = [self.is_in_check(self.turn)]
        if self.evaluator is not None:
            self.evaluator.on_reset(self)

    def is_square_attacked(self, sq: int, attacker_color: int) -> bool:
        """Return True if square `sq` is attacked by any piece of `attacker_color`."""
        pieces = self.pieces
        flag = WHITE_FLAG if attacker_color == WHITE else 0

        # Pawn
        pawn = flag | PAWN
        for src in STEP_ATTACKERS_FROM[PAWN][attacker_color][sq]:
            if pieces[src] == pawn:
                return True

        # Knight
        knight = flag | KNIGHT
        for src in STEP_ATTACKERS_FROM[KNIGHT][attacker_color][sq]:
            if pieces[src] == knight:
                return True

        # Silver
        silver = flag | SILVER
        for src in STEP_ATTACKERS_FROM[SILVER][attacker_color][sq]:
            if pieces[src] == silver:
                return True

        # Gold and promoted gold-like pieces
        gold = flag | GOLD
        to = flag | PRO_PAWN
        ny = flag | PRO_LANCE
        nk = flag | PRO_KNIGHT
        ng = flag | PRO_SILVER
        for src in STEP_ATTACKERS_FROM[GOLD][attacker_color][sq]:
            p = pieces[src]
            if p == gold or p == to or p == ny or p == nk or p == ng:
                return True

        # King / Horse(ortho) / Dragon(diag)
        king = flag | KING
        horse = flag | HORSE
        dragon = flag | DRAGON
        for src in STEP_ATTACKERS_FROM[KING][attacker_color][sq]:
            p = pieces[src]
            if p == king or p == horse or p == dragon:
                return True

        # Sliding Bishop / Horse
        bishop = flag | BISHOP
        for ray in BISHOP_RAYS[sq]:
            for src in ray:
                p = pieces[src]
                if p:
                    if p == bishop or p == horse:
                        return True
                    break

        # Sliding Rook / Dragon
        rook = flag | ROOK
        for ray in ROOK_RAYS[sq]:
            for src in ray:
                p = pieces[src]
                if p:
                    if p == rook or p == dragon:
                        return True
                    break

        # Sliding Lance: attacker sits along the opposite direction of its own lance ray
        # (i.e. defender's lance ray from `sq`)
        lance = flag | LANCE
        defender_color = attacker_color ^ 1
        for src in LANCE_RAYS[defender_color][sq]:
            p = pieces[src]
            if p:
                if p == lance:
                    return True
                break

        return False

    def is_in_check(self, color: Optional[int] = None) -> bool:
        if color is None:
            color = self.turn
        ksq = self.king_sq[color]
        if ksq < 0:
            return False
        return self.is_square_attacked(ksq, color ^ 1)

    def make_move(self, move: int) -> None:
        """Apply a move to the board (assumes move is pseudo-legal)."""
        pieces = self.pieces
        color = self.turn
        opp = color ^ 1
        zb = ZOBRIST_BOARD
        zh = ZOBRIST_HAND
        h = self.zobrist_hash

        from_sq = move_from_sq(move)
        to_sq = move_to_sq(move)
        promo = move_is_promote(move)
        p = move_piece(move)
        cap = move_captured(move)

        old_ksq_b = self.king_sq[0]
        old_ksq_w = self.king_sq[1]

        is_drop = from_sq >= 81
        if is_drop:
            pt = from_sq - DROP_OFFSET
            old_cnt = self.hands[color][pt]
            self.hands[color][pt] = old_cnt - 1
            h ^= zh[color][pt][old_cnt] ^ zh[color][pt][old_cnt - 1]
            pieces[to_sq] = p
            h ^= zb[p][to_sq]
            placed_piece = p
            cap_hand_pt = 0
            old_cap_cnt = 0
        else:
            pieces[from_sq] = EMPTY
            h ^= zb[p][from_sq]
            if cap:
                h ^= zb[cap][to_sq]
                cap_hand_pt = UNPROMOTE_MAP[cap & PIECE_TYPE_MASK]
                old_cap_cnt = self.hands[color][cap_hand_pt]
                self.hands[color][cap_hand_pt] = old_cap_cnt + 1
                h ^= zh[color][cap_hand_pt][old_cap_cnt] ^ zh[color][cap_hand_pt][old_cap_cnt + 1]
            else:
                cap_hand_pt = 0
                old_cap_cnt = 0

            placed_piece = make_piece(color, PROMOTE_MAP[p & PIECE_TYPE_MASK]) if promo else p
            pieces[to_sq] = placed_piece
            h ^= zb[placed_piece][to_sq]

            if (p & PIECE_TYPE_MASK) == KING:
                self.king_sq[color] = to_sq

        h ^= ZOBRIST_TURN
        self.turn = opp
        self.zobrist_hash = h
        self.ply += 1

        self._history.append((move, self.zobrist_hash ^ ZOBRIST_TURN, old_ksq_b, old_ksq_w, cap_hand_pt, old_cap_cnt, 0))
        self.move_history.append(move)
        self.hash_history.append(h)

        # Save exact pre-move hash in undo entry
        # (recompute without extra overhead)
        # Wait: store pre-move hash directly via local var next time -> fix cleanly below:
        if self.evaluator is not None:
            self.evaluator.on_make_move(
                color,
                is_drop,
                from_sq,
                to_sq,
                p,
                placed_piece,
                cap,
                cap_hand_pt,
                old_cap_cnt,
            )

    def unmake_move(self) -> int:
        """Revert the last move made by make_move."""
        move, _unused_h, old_ksq_b, old_ksq_w, cap_hand_pt, old_cap_cnt, _ = self._history.pop()
        self.move_history.pop()
        self.hash_history.pop()

        opp = self.turn
        color = opp ^ 1
        self.turn = color
        self.ply -= 1

        pieces = self.pieces
        from_sq = move_from_sq(move)
        to_sq = move_to_sq(move)
        p = move_piece(move)
        cap = move_captured(move)

        if from_sq >= 81:
            pt = from_sq - DROP_OFFSET
            pieces[to_sq] = EMPTY
            self.hands[color][pt] += 1
        else:
            pieces[from_sq] = p
            pieces[to_sq] = cap
            if cap:
                self.hands[color][cap_hand_pt] = old_cap_cnt

        self.king_sq[0] = old_ksq_b
        self.king_sq[1] = old_ksq_w
        self.zobrist_hash = self.hash_history[-1]

        if self.evaluator is not None:
            self.evaluator.on_unmake_move()

        return move

    def make_null_move(self) -> None:
        self.turn ^= 1
        self.zobrist_hash ^= ZOBRIST_TURN
        self.ply += 1
        self.move_history.append(MOVE_NONE)
        self.hash_history.append(self.zobrist_hash)

    def unmake_null_move(self) -> None:
        self.turn ^= 1
        self.zobrist_hash ^= ZOBRIST_TURN
        self.ply -= 1
        self.move_history.pop()
        self.hash_history.pop()

    def _emit_board_move(
        self,
        moves: list[int],
        color: int,
        from_sq: int,
        to_sq: int,
        p: int,
        pt: int,
        cap: int,
        captures_only: bool,
    ) -> None:
        to_rank = to_sq // 9
        from_rank = from_sq // 9
        can_promo = CAN_PROMOTE[pt] and (IN_PROMO_ZONE[color][to_rank] or IN_PROMO_ZONE[color][from_rank])

        if can_promo:
            # Forced promotion when piece has no further moves
            must_promo = False
            if color == BLACK:
                if (pt == PAWN or pt == LANCE) and to_rank == 0:
                    must_promo = True
                elif pt == KNIGHT and to_rank <= 1:
                    must_promo = True
            else:
                if (pt == PAWN or pt == LANCE) and to_rank == 8:
                    must_promo = True
                elif pt == KNIGHT and to_rank >= 7:
                    must_promo = True

            moves.append(encode_move(from_sq, to_sq, 1, p, cap))
            if not must_promo and (not captures_only or cap):
                moves.append(encode_move(from_sq, to_sq, 0, p, cap))
        else:
            if not captures_only or cap:
                moves.append(encode_move(from_sq, to_sq, 0, p, cap))

    def generate_pseudo_legal_moves(self, captures_only: bool = False) -> list[int]:
        moves: list[int] = []
        pieces = self.pieces
        color = self.turn
        my_flag = WHITE_FLAG if color == WHITE else 0
        opp_flag = 0 if color == WHITE else WHITE_FLAG
        empty_sqs = [] if not captures_only else None

        # 1. Board moves
        for sq in range(NUM_SQ):
            p = pieces[sq]
            if p == EMPTY:
                if empty_sqs is not None:
                    empty_sqs.append(sq)
                continue
            if (p & WHITE_FLAG) != my_flag:
                continue

            pt = p & PIECE_TYPE_MASK

            step_table = STEP_MOVES.get(pt)
            if step_table is not None:
                for to_sq in step_table[color][sq]:
                    tp = pieces[to_sq]
                    if tp == EMPTY or (tp & WHITE_FLAG) == opp_flag:
                        self._emit_board_move(moves, color, sq, to_sq, p, pt, tp, captures_only)
            elif pt == LANCE:
                for to_sq in LANCE_RAYS[color][sq]:
                    tp = pieces[to_sq]
                    if tp == EMPTY:
                        self._emit_board_move(moves, color, sq, to_sq, p, pt, EMPTY, captures_only)
                    else:
                        if (tp & WHITE_FLAG) == opp_flag:
                            self._emit_board_move(moves, color, sq, to_sq, p, pt, tp, captures_only)
                        break
            elif pt == BISHOP or pt == HORSE:
                for ray in BISHOP_RAYS[sq]:
                    for to_sq in ray:
                        tp = pieces[to_sq]
                        if tp == EMPTY:
                            self._emit_board_move(moves, color, sq, to_sq, p, pt, EMPTY, captures_only)
                        else:
                            if (tp & WHITE_FLAG) == opp_flag:
                                self._emit_board_move(moves, color, sq, to_sq, p, pt, tp, captures_only)
                            break
                if pt == HORSE:
                    for to_sq in ORTHO_STEPS[color][sq]:
                        tp = pieces[to_sq]
                        if tp == EMPTY or (tp & WHITE_FLAG) == opp_flag:
                            if not captures_only or tp:
                                moves.append(encode_move(sq, to_sq, 0, p, tp))
            elif pt == ROOK or pt == DRAGON:
                for ray in ROOK_RAYS[sq]:
                    for to_sq in ray:
                        tp = pieces[to_sq]
                        if tp == EMPTY:
                            self._emit_board_move(moves, color, sq, to_sq, p, pt, EMPTY, captures_only)
                        else:
                            if (tp & WHITE_FLAG) == opp_flag:
                                self._emit_board_move(moves, color, sq, to_sq, p, pt, tp, captures_only)
                            break
                if pt == DRAGON:
                    for to_sq in DIAG_STEPS[color][sq]:
                        tp = pieces[to_sq]
                        if tp == EMPTY or (tp & WHITE_FLAG) == opp_flag:
                            if not captures_only or tp:
                                moves.append(encode_move(sq, to_sq, 0, p, tp))

        # 2. Drop moves (skipped in captures_only mode)
        if not captures_only and empty_sqs:
            hand = self.hands[color]
            # Check which files already contain an unpromoted pawn of `color`
            my_pawn = my_flag | PAWN
            has_pawn_file = [False] * 9
            if hand[PAWN] > 0:
                for sq in range(NUM_SQ):
                    if pieces[sq] == my_pawn:
                        has_pawn_file[sq % 9] = True

            for pt in HAND_PIECE_TYPES:
                if hand[pt] <= 0:
                    continue
                p = my_flag | pt
                drop_from = DROP_OFFSET + pt
                if pt == PAWN:
                    for to_sq in empty_sqs:
                        r = to_sq // 9
                        if (color == BLACK and r == 0) or (color == WHITE and r == 8):
                            continue
                        if has_pawn_file[to_sq % 9]:
                            continue
                        moves.append(encode_move(drop_from, to_sq, 0, p, EMPTY))
                elif pt == LANCE:
                    for to_sq in empty_sqs:
                        r = to_sq // 9
                        if (color == BLACK and r == 0) or (color == WHITE and r == 8):
                            continue
                        moves.append(encode_move(drop_from, to_sq, 0, p, EMPTY))
                elif pt == KNIGHT:
                    for to_sq in empty_sqs:
                        r = to_sq // 9
                        if (color == BLACK and r <= 1) or (color == WHITE and r >= 7):
                            continue
                        moves.append(encode_move(drop_from, to_sq, 0, p, EMPTY))
                else:
                    for to_sq in empty_sqs:
                        moves.append(encode_move(drop_from, to_sq, 0, p, EMPTY))

        return moves

    def _is_uchifuzume(self, color: int, to_sq: int) -> bool:
        """Assuming a pawn drop just gave check to opponent king, return True if it's mate."""
        opp = color ^ 1
        opp_ksq = self.king_sq[opp]
        # 1. Can opponent capture the dropped pawn?
        # Check non-king captures or king capture after verifying pawn is undefended
        if self.is_square_attacked(to_sq, opp):
            # Test actual legal responses to verify pinned pieces / defended pawn
            pass
        # Simply check if opponent has any legal move at all
        return not self.has_legal_move()

    def has_legal_move(self) -> bool:
        """Return True if the side to move has at least one legal move."""
        color = self.turn
        saved_eval = self.evaluator
        self.evaluator = None
        try:
            for m in self.generate_pseudo_legal_moves(captures_only=False):
                self.make_move(m)
                illegal = self.is_in_check(color)
                if not illegal and move_is_drop(m) and move_drop_pt(m) == PAWN:
                    if self.is_in_check(color ^ 1):
                        if not self.has_legal_move():
                            illegal = True
                self.unmake_move()
                if not illegal:
                    return True
            return False
        finally:
            self.evaluator = saved_eval

    def generate_legal_moves(self, captures_only: bool = False) -> list[int]:
        """Generate all fully legal moves (handles pins, nifu, dead drops, and uchifuzume)."""
        color = self.turn
        opp = color ^ 1
        opp_ksq = self.king_sq[opp]
        legal: list[int] = []
        saved_eval = self.evaluator
        self.evaluator = None
        try:
            for m in self.generate_pseudo_legal_moves(captures_only=captures_only):
                is_pawn_drop = move_is_drop(m) and move_drop_pt(m) == PAWN
                self.make_move(m)
                if not self.is_in_check(color):
                    uchifuzume = False
                    if is_pawn_drop and opp_ksq >= 0:
                        # A dropped pawn can only give check if placed directly in front of opponent king
                        to_sq = move_to_sq(m)
                        if (color == BLACK and to_sq == opp_ksq + 9) or (color == WHITE and to_sq == opp_ksq - 9):
                            if not self.has_legal_move():
                                uchifuzume = True
                    if not uchifuzume:
                        legal.append(m)
                self.unmake_move()
            return legal
        finally:
            self.evaluator = saved_eval

    def is_move_legal(self, move: int) -> bool:
        if move == MOVE_NONE:
            return False
        return move in self.generate_legal_moves()

    def is_sennichite(self) -> int:
        """Check 4-fold repetition from the current position.

        Returns:
            0: not repetition
            1: normal draw repetition (Sennichite)
            2: perpetual check by side to move (side to move loses)
            3: perpetual check by opponent (side to move wins)
        """
        cur_hash = self.zobrist_hash
        hist = self.hash_history
        n = len(hist)
        if n < 13:
            return 0

        count = 1
        first_idx = n - 1
        for i in range(n - 3, -1, -2):
            if hist[i] == cur_hash:
                count += 1
                first_idx = i
                if count >= 4:
                    break
        if count < 4:
            return 0

        # Check for perpetual check between first_idx and n-1
        # check_history[k] corresponds to whether side-to-move at hash_history[k] was in check.
        # In normal play check_history may not be populated for every search ply, so compute safely if needed.
        if len(self.check_history) == n:
            my_in_check_all = all(self.check_history[i] for i in range(first_idx, n, 2))
            opp_in_check_all = all(self.check_history[i] for i in range(first_idx + 1, n, 2))
            if my_in_check_all and not opp_in_check_all:
                return 3  # opponent perpetually checked us -> we win
            if opp_in_check_all and not my_in_check_all:
                return 2  # we perpetually checked opponent -> we lose
        return 1

    def can_declare_win(self) -> bool:
        """CSA 27-point rule (Jishogi / Nyugyoku declaration win)."""
        color = self.turn
        ksq = self.king_sq[color]
        if ksq < 0:
            return False
        if not IN_PROMO_ZONE[color][ksq // 9]:
            return False
        if self.is_in_check(color):
            return False

        my_flag = WHITE_FLAG if color == WHITE else 0
        count_in_zone = 0
        points = 0
        for sq in range(NUM_SQ):
            p = self.pieces[sq]
            if p == EMPTY or (p & WHITE_FLAG) != my_flag:
                continue
            pt = p & PIECE_TYPE_MASK
            if pt == KING:
                continue
            if IN_PROMO_ZONE[color][sq // 9]:
                count_in_zone += 1
                if pt in (BISHOP, ROOK, HORSE, DRAGON):
                    points += 5
                else:
                    points += 1

        if count_in_zone < 10:
            return False

        hand = self.hands[color]
        for pt in HAND_PIECE_TYPES:
            cnt = hand[pt]
            if pt in (BISHOP, ROOK):
                points += cnt * 5
            else:
                points += cnt

        required = 28 if color == BLACK else 27
        return points >= required

    def move_to_usi(self, move: int) -> str:
        if move == MOVE_NONE:
            return "resign"
        to_str = SQ_TO_USI[move_to_sq(move)]
        if move_is_drop(move):
            return f"{DROP_USI[move_drop_pt(move)]}{to_str}"
        from_str = SQ_TO_USI[move_from_sq(move)]
        promo = "+" if move_is_promote(move) else ""
        return f"{from_str}{to_str}{promo}"

    def usi_to_move(self, usi: str) -> int:
        usi = usi.strip()
        if len(usi) < 4:
            raise ValueError(f"Invalid USI move: {usi!r}")
        to_sq = USI_TO_SQ[usi[2:4]]
        color = self.turn
        if usi[1] == "*":
            pt = USI_TO_DROP_PT[usi[0]]
            return encode_move(DROP_OFFSET + pt, to_sq, 0, make_piece(color, pt), EMPTY)
        from_sq = USI_TO_SQ[usi[:2]]
        promo = 1 if (len(usi) >= 5 and usi[4] == "+") else 0
        p = self.pieces[from_sq]
        cap = self.pieces[to_sq]
        return encode_move(from_sq, to_sq, promo, p, cap)

    def move_to_csa(self, move: int) -> str:
        """Convert move to CSA string including leading turn sign (+/-)."""
        if move == MOVE_NONE:
            return "%TORYO"
        p = move_piece(move)
        color = piece_color(p)
        sign = "+" if color == BLACK else "-"
        to_sq = move_to_sq(move)
        to_str = SQ_TO_CSA[to_sq]
        if move_is_drop(move):
            pt = move_drop_pt(move)
            return f"{sign}00{to_str}{PT_TO_CSA[pt]}"
        from_str = SQ_TO_CSA[move_from_sq(move)]
        pt = piece_type(p)
        if move_is_promote(move):
            pt = PROMOTE_MAP[pt]
        return f"{sign}{from_str}{to_str}{PT_TO_CSA[pt]}"

    def csa_to_move(self, csa: str) -> int:
        """Convert CSA move string (with or without leading +/-) to encoded move."""
        s = csa.strip()
        if s.startswith("+") or s.startswith("-"):
            color = BLACK if s[0] == "+" else WHITE
            body = s[1:]
        else:
            color = self.turn
            body = s
        if "," in body:
            body = body.split(",", 1)[0]
        if len(body) < 6:
            raise ValueError(f"Invalid CSA move: {csa!r}")
        from_str = body[0:2]
        to_str = body[2:4]
        end_pt = CSA_TO_PT[body[4:6]]
        to_sq = CSA_TO_SQ[to_str]
        if from_str == "00":
            return encode_move(DROP_OFFSET + end_pt, to_sq, 0, make_piece(color, end_pt), EMPTY)
        from_sq = CSA_TO_SQ[from_str]
        p = self.pieces[from_sq]
        if p == EMPTY:
            raise ValueError(f"No piece at source square for CSA move {csa!r}")
        orig_pt = piece_type(p)
        promo = 1 if (end_pt != orig_pt and PROMOTE_MAP.get(orig_pt) == end_pt) else 0
        cap = self.pieces[to_sq]
        return encode_move(from_sq, to_sq, promo, p, cap)

    def pretty(self) -> str:
        """Return a readable Japanese text diagram of the board."""
        def fmt_hand(color: int) -> str:
            parts = []
            for pt in (ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN):
                cnt = self.hands[color][pt]
                if cnt > 0:
                    parts.append(f"{PT_TO_KANJI[pt]}{cnt if cnt > 1 else ''}")
            return " ".join(parts) if parts else "なし"

        lines = [f"後手の持駒：{fmt_hand(WHITE)}", "  ９ ８ ７ ６ ５ ４ ３ ２ １", "+---------------------------+"]
        kanji_ranks = "一二三四五六七八九"
        for r in range(9):
            cells = []
            for f in range(9):
                p = self.pieces[r * 9 + f]
                if p == EMPTY:
                    cells.append(" ・")
                else:
                    prefix = "v" if piece_color(p) == WHITE else " "
                    cells.append(f"{prefix}{PT_TO_KANJI[piece_type(p)]}")
            lines.append("|" + "".join(cells) + f"|{kanji_ranks[r]}")
        lines.append("+---------------------------+")
        lines.append(f"先手の持駒：{fmt_hand(BLACK)}")
        lines.append(f"手番：{'先手' if self.turn == BLACK else '後手'} ({self.ply}手目)")
        return "\n".join(lines)
