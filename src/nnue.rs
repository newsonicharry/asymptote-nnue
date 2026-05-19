/* Asymptote, a UCI chess engine
   Copyright (C) 2018-2022  Maximilian Lupke

   This program is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/
use std::mem::transmute;

use crate::bitboard::*;
use crate::movegen::*;
use crate::position::*;

use std::mem;

const NUM_FEATURES: usize = 768;
const HIDDEN_SIZE: usize = 768;

const CR_MIN: i32 = 0;
const CR_MAX: i32 = 255;

const QA: i32 = 255;
const QAB: i32 = 255 * 64;

const EVAL_SCALE: i32 = 400;

const NUM_SQUARES: usize = 64;

#[repr(u8)]
#[derive(Copy, Clone, Debug)]
enum PieceAndColor {
    WhitePawn = 0,
    WhiteKnight,
    WhiteBishop,
    WhiteRook,
    WhiteQueen,
    WhiteKing,
    BlackPawn,
    BlackKnight,
    BlackBishop,
    BlackRook,
    BlackQueen,
    BlackKing,
}

impl PieceAndColor {
    pub fn new(piece: Piece, is_white: bool) -> Self {
        let value = if is_white {
            piece as u8
        } else {
            piece as u8 + 6
        };
        unsafe { transmute(value) }
    }
}

#[repr(C)]
pub struct Network {
    pub feature_weights: [i16; NUM_FEATURES * HIDDEN_SIZE],
    pub feature_biases: [i16; HIDDEN_SIZE],
    pub output_weights: [i16; HIDDEN_SIZE * 2],
    pub output_bias: i16,
}

pub static MODEL: Network = unsafe {
    mem::transmute(*include_bytes!(
        "~/Desktop/Rust-Chess-Engine/src/engine/eval/bins/quantised_768.bin"
    ))
};

#[derive(Copy, Clone)]
pub struct Accumulator {
    pub white: [i16; HIDDEN_SIZE],
    pub black: [i16; HIDDEN_SIZE],
}

impl Default for Accumulator {
    fn default() -> Self {
        Self {
            white: MODEL.feature_biases,
            black: MODEL.feature_biases,
        }
    }
}

impl Accumulator {
    fn nnue_index(piece: PieceAndColor, square: Square) -> (usize, usize) {
        let white_idx = NUM_SQUARES * piece as usize + Into::<u8>::into(square) as usize;

        let mut reversed_color = piece as usize;
        if reversed_color >= 6 {
            reversed_color -= 6;
        } else {
            reversed_color += 6;
        }

        let black_idx =
            NUM_SQUARES * reversed_color as usize + Into::<u8>::into(square.flip_rank()) as usize;

        (white_idx * HIDDEN_SIZE, black_idx * HIDDEN_SIZE)
    }

    pub fn remove_piece(&mut self, piece: PieceAndColor, square: Square) {
        let (white_idx, black_idx) = Self::nnue_index(piece, square);

        for i in 0..HIDDEN_SIZE {
            self.white[i] -= MODEL.feature_weights[i + white_idx];
            self.black[i] -= MODEL.feature_weights[i + black_idx];
        }
    }
    pub fn add_piece(&mut self, piece: PieceAndColor, square: Square) {
        let (white_idx, black_idx) = Self::nnue_index(piece, square);

        for i in 0..HIDDEN_SIZE {
            self.white[i] += MODEL.feature_weights[i + white_idx];
            self.black[i] += MODEL.feature_weights[i + black_idx];
        }
    }

    pub fn move_piece(&mut self, piece: PieceAndColor, from: Square, to: Square) {
        self.add_piece(piece, to);
        self.remove_piece(piece, from);
    }

    pub fn make_castle(
        &mut self,
        king: PieceAndColor,
        rook: PieceAndColor,
        king_from: Square,
        king_to: Square,
        rook_from: Square,
        rook_to: Square,
    ) {
        self.move_piece(king, king_from, king_to);
        self.move_piece(rook, rook_from, rook_to);
    }

    pub fn make_capture(
        &mut self,
        piece: PieceAndColor,
        from: Square,
        to: Square,
        capture_piece: PieceAndColor,
        capture_square: Square,
    ) {
        self.move_piece(piece, from, to);
        self.remove_piece(capture_piece, capture_square);
    }

    pub fn make_promotion(
        &mut self,
        pawn: PieceAndColor,
        promotion: PieceAndColor,
        from: Square,
        to: Square,
    ) {
        self.remove_piece(pawn, from);
        self.add_piece(promotion, to);
    }
}

const MAX_MOVES: usize = 128;

#[derive(Copy, Clone)]
pub struct NNUE {
    accumulator_stack: [Accumulator; MAX_MOVES],
    cur_accumulator: usize,
}

impl Default for NNUE {
    fn default() -> Self {
        Self {
            accumulator_stack: [Accumulator::default(); MAX_MOVES],
            cur_accumulator: 0,
        }
    }
}

fn all_squares(mut mask: u64) -> Vec<Square> {
    let mut all_squares = Vec::new();
    while mask != 0 {
        let lsb = mask.trailing_zeros() as u8;
        all_squares.push(Square::from(lsb));
        mask &= !(1 << lsb);
    }

    all_squares
}

impl NNUE {
    pub fn new(&mut self, board: &Position) {
        let squares_with_pieces = all_squares(board.all_pieces.0);
        for square in squares_with_pieces {
            let piece = board.find_piece(square).unwrap();
            let in_white_side = (board.pieces[1].0 & square.to_bb().0) != 0;
            let piece_and_color = PieceAndColor::new(piece, in_white_side);
            // println!(
            //     "Adding {:?} at {:?} and in white side is {}",
            //     piece_and_color, square, in_white_side
            // );
            self.accumulator_stack[self.cur_accumulator].add_piece(piece_and_color, square);
        }
    }

    pub fn make_move(&mut self, played: &Move, board: &Position) {
        self.cur_accumulator += 1;
        self.accumulator_stack[self.cur_accumulator] =
            self.accumulator_stack[self.cur_accumulator - 1];
        let current_accumulator = &mut self.accumulator_stack[self.cur_accumulator];

        let from = played.from;
        let to = played.to;

        let raw_piece = played.piece;
        let raw_capture = played.captured;

        let piece = PieceAndColor::new(raw_piece, board.white_to_move);

        // let capture = PieceAndColor {
        //     piece: raw_capture,
        //     is_white: !board.white_to_move,
        // };

        if played.is_kingside_castle() {
            current_accumulator.move_piece(piece, from, to);

            match board.white_to_move {
                true => {
                    current_accumulator.move_piece(PieceAndColor::WhiteRook, SQUARE_H1, SQUARE_F1);
                }
                false => {
                    current_accumulator.move_piece(PieceAndColor::BlackRook, SQUARE_H8, SQUARE_F8);
                }
            }
        } else if played.is_queenside_castle() {
            current_accumulator.move_piece(piece, from, to);

            match board.white_to_move {
                true => {
                    current_accumulator.move_piece(PieceAndColor::WhiteRook, SQUARE_A1, SQUARE_D1);
                }
                false => {
                    current_accumulator.move_piece(PieceAndColor::BlackRook, SQUARE_A8, SQUARE_D8);
                }
            }
        } else if played.is_quiet() {
            current_accumulator.move_piece(piece, from, to);
        } else if let Some(promotion_piece) = played.promoted {
            if let Some(piece_captured) = raw_capture {
                current_accumulator
                    .remove_piece(PieceAndColor::new(piece_captured, !board.white_to_move), to);
            }
            current_accumulator.make_promotion(
                piece,
                PieceAndColor::new(promotion_piece, board.white_to_move),
                from,
                to,
            );
        } else if let Some(piece_captured) = raw_capture {
            if played.en_passant {
                current_accumulator.move_piece(piece, from, to);

                match board.white_to_move {
                    true => {
                        current_accumulator.remove_piece(
                            PieceAndColor::new(Piece::Pawn, !board.white_to_move),
                            Square::from(Into::<u8>::into(to) - 8),
                        );
                    }
                    false => {
                        current_accumulator.remove_piece(
                            PieceAndColor::new(Piece::Pawn, !board.white_to_move),
                            Square::from(Into::<u8>::into(to) + 8),
                        );
                    }
                }
            } else {
                current_accumulator.move_piece(piece, from, to);
                current_accumulator
                    .remove_piece(PieceAndColor::new(piece_captured, !board.white_to_move), to);
            }
        }
    }

    pub fn undo_move(&mut self) {
        self.cur_accumulator -= 1;
    }

    fn squared_crelu(value: i16) -> i32 {
        (value as i32).clamp(CR_MIN, CR_MAX).pow(2)
    }
    pub fn evaluate(&self, white_to_move: bool) -> i16 {
        let white_accumulator = &self.accumulator_stack[self.cur_accumulator].white;
        let black_accumulator = &self.accumulator_stack[self.cur_accumulator].black;

        let (us, them) = match white_to_move {
            true => (white_accumulator.iter(), black_accumulator.iter()),
            false => (black_accumulator.iter(), white_accumulator.iter()),
        };

        let mut out = 0;
        for (&value, &weight) in us.zip(&MODEL.output_weights[..HIDDEN_SIZE]) {
            out += Self::squared_crelu(value) * weight as i32;
        }
        for (&value, &weight) in them.zip(&MODEL.output_weights[HIDDEN_SIZE..]) {
            out += Self::squared_crelu(value) * weight as i32;
        }

        ((out / QA + MODEL.output_bias as i32) * EVAL_SCALE / QAB) as i16
    }
}
