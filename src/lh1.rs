//! Clean-room LHA/LZH `-lh1-` decompressor (dynamic Huffman + 4 KiB LZSS).
//!
//! Implements the classic adaptive Huffman `-lh1-` format:
//! - 314-symbol dynamic Huffman tree (`0..=255` literals, `256..=313` match
//!   lengths `3..=60`) with frequency halving/reconstruction at `0x8000`
//! - Static canonical 6-bit upper-offset prefix table + 6 verbatim lower bits
//!   forming a 12-bit LZSS back-reference distance (`0..4096`)
//! - 4 KiB sliding window initialized with `0x20` (ASCII space) bytes

use std::io::Write;

use crate::crc16::Crc16Hasher;
use crate::window::RingWindow;
use crate::{DecodePolicy, Error};

/// Sliding window size (4 KiB).
const WINDOW_SIZE: usize = 4096;

/// Minimum and maximum LZSS match lengths.
const THRESHOLD: usize = 3;
const MAX_MATCH: usize = 60;

/// Alphabet size: 256 literal bytes + 58 match lengths (`3..=60`).
const N_CHAR: usize = 256 - THRESHOLD + MAX_MATCH + 1; // 314
/// Total nodes in the dynamic Huffman tree (`2 * N_CHAR - 1`).
const TREE_NODES: usize = 2 * N_CHAR - 1; // 627
/// Root node index.
const ROOT: usize = TREE_NODES - 1; // 626
/// Frequency threshold triggering tree reconstruction.
const MAX_FREQ: u16 = 0x8000;

/// Maximum zero-padding bytes allowed past end-of-input in `DecodePolicy::Compatible`.
const MAX_EOF_PAD_BYTES: u64 = 8;

/// Canonical code-length distribution for the 64 upper-6-bit position symbols.
const POS_LENGTH_COUNTS: [(u8, usize); 6] = [
    (3, 1),  // symbol 0
    (4, 3),  // symbols 1..=3
    (5, 8),  // symbols 4..=11
    (6, 12), // symbols 12..=23
    (7, 24), // symbols 24..=47
    (8, 16), // symbols 48..=63
];

const fn build_pos_tables() -> ([u8; 256], [u8; 256]) {
    let mut d_code = [0u8; 256];
    let mut d_len = [0u8; 256];
    let mut sym = 0u8;
    let mut idx = 0usize;
    let mut group = 0usize;
    while group < POS_LENGTH_COUNTS.len() {
        let (bits, count) = POS_LENGTH_COUNTS[group];
        let repeat = 1usize << (8 - bits);
        let mut c = 0usize;
        while c < count {
            let mut r = 0usize;
            while r < repeat {
                d_code[idx] = sym;
                d_len[idx] = bits;
                idx += 1;
                r += 1;
            }
            sym = sym.wrapping_add(1);
            c += 1;
        }
        group += 1;
    }
    (d_code, d_len)
}

const POS_TABLES: ([u8; 256], [u8; 256]) = build_pos_tables();

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
    bits_consumed: u64,
    max_consumable_bits: u64,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], policy: DecodePolicy) -> Self {
        let total_bits = (data.len() as u64).saturating_mul(8);
        let pad_bits = match policy {
            DecodePolicy::Strict => 0,
            DecodePolicy::Compatible => MAX_EOF_PAD_BYTES * 8,
        };
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
            bits_consumed: 0,
            max_consumable_bits: total_bits.saturating_add(pad_bits),
        }
    }

    /// Fill speculative lookahead buffer with real bytes or zero padding.
    #[inline]
    fn fill(&mut self, min_bits: u8) {
        while self.bit_count < min_bits {
            let byte = if self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                b
            } else {
                0u8
            };
            self.bit_buf |= u32::from(byte) << (24 - self.bit_count);
            self.bit_count += 8;
        }
    }

    #[inline]
    fn consume(&mut self, n: u8) -> Result<(), Error> {
        self.bits_consumed += u64::from(n);
        if self.bits_consumed > self.max_consumable_bits {
            return Err(Error::Truncated);
        }
        self.bit_buf <<= n;
        self.bit_count -= n;
        Ok(())
    }

    #[inline]
    fn read_bit(&mut self) -> Result<usize, Error> {
        self.fill(1);
        let bit = (self.bit_buf >> 31) as usize;
        self.consume(1)?;
        Ok(bit)
    }

    #[inline]
    fn peek_u8(&mut self) -> u8 {
        self.fill(8);
        (self.bit_buf >> 24) as u8
    }

    #[inline]
    fn skip_bits(&mut self, n: u8) -> Result<(), Error> {
        self.consume(n)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u16, Error> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        let val = (self.bit_buf >> (32 - n)) as u16;
        self.consume(n)?;
        Ok(val)
    }
}

struct DynamicHuffman {
    /// Node frequencies; index `TREE_NODES` holds sentinel `0xFFFF`.
    freq: [u16; TREE_NODES + 1],
    /// Parent of each node `0..TREE_NODES`, and leaf node index for each symbol at `TREE_NODES + sym`.
    prnt: [u16; TREE_NODES + N_CHAR],
    /// Left child for internal nodes (`< TREE_NODES`) or `TREE_NODES + sym` for leaf nodes.
    son: [u16; TREE_NODES],
}

impl DynamicHuffman {
    fn new() -> Self {
        let mut h = Self {
            freq: [0u16; TREE_NODES + 1],
            prnt: [0u16; TREE_NODES + N_CHAR],
            son: [0u16; TREE_NODES],
        };
        h.reset();
        h
    }

    fn reset(&mut self) {
        for i in 0..N_CHAR {
            self.freq[i] = 1;
            self.son[i] = (i + TREE_NODES) as u16;
            self.prnt[i + TREE_NODES] = i as u16;
        }

        let mut j = 0usize;
        for i in N_CHAR..TREE_NODES {
            self.freq[i] = self.freq[j] + self.freq[j + 1];
            self.son[i] = j as u16;
            self.prnt[j] = i as u16;
            self.prnt[j + 1] = i as u16;
            j += 2;
        }

        self.freq[TREE_NODES] = 0xFFFF;
        self.prnt[ROOT] = 0;
    }

    fn reconst(&mut self) {
        // Collect leaf nodes in order into 0..N_CHAR with halved (rounded up) frequencies.
        let mut leaf_idx = 0usize;
        for i in 0..TREE_NODES {
            if usize::from(self.son[i]) >= TREE_NODES {
                self.freq[leaf_idx] = self.freq[i].div_ceil(2);
                self.son[leaf_idx] = self.son[i];
                leaf_idx += 1;
            }
        }

        // Rebuild internal nodes while maintaining non-decreasing frequency order.
        let mut i = 0usize;
        for j in N_CHAR..TREE_NODES {
            let f = self.freq[i].saturating_add(self.freq[i + 1]);
            let mut k = j;
            while k > 0 && f < self.freq[k - 1] {
                k -= 1;
            }
            if k < j {
                self.freq.copy_within(k..j, k + 1);
                self.son.copy_within(k..j, k + 1);
            }
            self.freq[k] = f;
            self.son[k] = i as u16;
            i += 2;
        }

        // Reconnect parent pointers.
        for idx in 0..TREE_NODES {
            let child = usize::from(self.son[idx]);
            self.prnt[child] = idx as u16;
            if child < TREE_NODES {
                self.prnt[child + 1] = idx as u16;
            }
        }
        self.prnt[ROOT] = 0;
    }

    fn update(&mut self, sym: usize) {
        if self.freq[ROOT] == MAX_FREQ {
            self.reconst();
        }
        let mut c = usize::from(self.prnt[sym + TREE_NODES]);
        loop {
            self.freq[c] = self.freq[c].saturating_add(1);
            let k = self.freq[c];

            let mut l = c + 1;
            if k > self.freq[l] {
                while k > self.freq[l + 1] {
                    l += 1;
                }
                self.freq[c] = self.freq[l];
                self.freq[l] = k;

                let i = usize::from(self.son[c]);
                self.prnt[i] = l as u16;
                if i < TREE_NODES {
                    self.prnt[i + 1] = l as u16;
                }

                let j = usize::from(self.son[l]);
                self.son[l] = i as u16;
                self.prnt[j] = c as u16;
                if j < TREE_NODES {
                    self.prnt[j + 1] = c as u16;
                }
                self.son[c] = j as u16;

                c = l;
            }

            c = usize::from(self.prnt[c]);
            if c == 0 {
                break;
            }
        }
    }

    fn decode_symbol(&mut self, bits: &mut BitReader<'_>) -> Result<usize, Error> {
        let mut c = usize::from(self.son[ROOT]);
        let mut depth = 0usize;
        while c < TREE_NODES {
            let bit = bits.read_bit()?;
            c = usize::from(self.son[c + bit]);
            depth += 1;
            if depth > TREE_NODES {
                return Err(Error::InvalidStream(
                    "corrupt -lh1- dynamic Huffman tree traversal".to_string(),
                ));
            }
        }
        let sym = c - TREE_NODES;
        if sym >= N_CHAR {
            return Err(Error::InvalidStream(format!(
                "decoded invalid -lh1- symbol {sym}"
            )));
        }
        self.update(sym);
        Ok(sym)
    }
}

/// Reusable scratch storage for `-lh1-` dynamic Huffman decompression.
pub(crate) struct Lh1Workspace {
    huff: DynamicHuffman,
    window: RingWindow<WINDOW_SIZE>,
}

impl Lh1Workspace {
    pub(crate) fn new() -> Self {
        Self {
            huff: DynamicHuffman::new(),
            window: RingWindow::new(WINDOW_SIZE - MAX_MATCH),
        }
    }

    pub(crate) fn decompress_to<W: Write>(
        &mut self,
        input: &[u8],
        expected_size: usize,
        max_output: usize,
        policy: DecodePolicy,
        sink: &mut W,
        crc: &mut Crc16Hasher,
    ) -> Result<u64, Error> {
        if expected_size > max_output {
            return Err(Error::LimitExceeded {
                limit: "max_output_bytes",
                actual: expected_size,
                max: max_output,
            });
        }
        if expected_size == 0 {
            return Ok(0);
        }
        if input.is_empty() {
            return Err(Error::Truncated);
        }

        let (d_code, d_len) = &POS_TABLES;
        self.huff.reset();
        self.window.reset(WINDOW_SIZE - MAX_MATCH);
        let mut bits = BitReader::new(input, policy);
        let expected_u64 = expected_size as u64;

        while self.window.written() < expected_u64 {
            let sym = self.huff.decode_symbol(&mut bits)?;
            if sym < 256 {
                self.window.push_literal(sym as u8, sink, crc)?;
            } else {
                let match_len = sym - 256 + THRESHOLD;
                let peek = usize::from(bits.peek_u8());
                let upper = usize::from(d_code[peek]);
                bits.skip_bits(d_len[peek])?;
                let lower = usize::from(bits.read_bits(6)?);
                let distance = ((upper << 6) | lower) + 1;

                let remaining = (expected_u64 - self.window.written()) as usize;
                let copy_len = if match_len > remaining {
                    match policy {
                        DecodePolicy::Strict => {
                            return Err(Error::InvalidStream(
                                "LZSS match extends past declared original_size".to_string(),
                            ));
                        }
                        DecodePolicy::Compatible => remaining,
                    }
                } else {
                    match_len
                };

                self.window.push_match(distance, copy_len, sink, crc)?;
            }
        }

        self.window.flush(sink, crc)?;
        Ok(self.window.written())
    }
}

/// Decompress a raw `-lh1-` compressed byte stream into `expected_size` bytes,
/// enforcing `max_output` as an upper bound.
pub fn decompress_lh1(
    input: &[u8],
    expected_size: usize,
    max_output: usize,
) -> Result<Vec<u8>, Error> {
    if expected_size > max_output {
        return Err(Error::LimitExceeded {
            limit: "max_output_bytes",
            actual: expected_size,
            max: max_output,
        });
    }
    let mut out = Vec::with_capacity(expected_size.min(1024 * 1024));
    let mut crc = Crc16Hasher::new();
    let mut ws = Lh1Workspace::new();
    ws.decompress_to(
        input,
        expected_size,
        max_output,
        DecodePolicy::Strict,
        &mut out,
        &mut crc,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc16_arc;

    const WINDOW_MASK: usize = WINDOW_SIZE - 1;

    struct BitWriter {
        out: Vec<u8>,
        cur_byte: u8,
        cur_bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                cur_byte: 0,
                cur_bits: 0,
            }
        }

        fn push_bit(&mut self, bit: u8) {
            self.cur_byte = (self.cur_byte << 1) | (bit & 1);
            self.cur_bits += 1;
            if self.cur_bits == 8 {
                self.out.push(self.cur_byte);
                self.cur_byte = 0;
                self.cur_bits = 0;
            }
        }

        fn encode_sym(&mut self, huff: &mut DynamicHuffman, sym: usize) {
            let mut code_bits = Vec::new();
            let mut node = usize::from(huff.prnt[sym + TREE_NODES]);
            while node != ROOT {
                let parent = usize::from(huff.prnt[node]);
                let left = usize::from(huff.son[parent]);
                code_bits.push(u8::from(node != left));
                node = parent;
            }
            for &b in code_bits.iter().rev() {
                self.push_bit(b);
            }
            huff.update(sym);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.cur_bits > 0 {
                self.out.push(self.cur_byte << (8 - self.cur_bits));
            }
            self.out
        }
    }

    fn encode_lh1_reference(data: &[u8]) -> Vec<u8> {
        let mut huff = DynamicHuffman::new();
        let mut bw = BitWriter::new();

        let mut pos_code = [0u8; 64];
        let mut pos_len = [0u8; 64];
        let mut sym = 0usize;
        let mut prefix = 0u16;
        let mut prev_bits = 0u8;
        for &(bits, count) in &POS_LENGTH_COUNTS {
            if prev_bits != 0 {
                prefix <<= bits - prev_bits;
            }
            for _ in 0..count {
                pos_code[sym] = prefix as u8;
                pos_len[sym] = bits;
                prefix += 1;
                sym += 1;
            }
            prev_bits = bits;
        }

        let mut window = [0x20u8; WINDOW_SIZE];
        let mut wpos = WINDOW_SIZE - MAX_MATCH;
        let mut i = 0usize;

        while i < data.len() {
            let max_l = (data.len() - i).min(MAX_MATCH);
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            if max_l >= THRESHOLD {
                for dist in 0..256usize {
                    let mut src = wpos.wrapping_sub(dist + 1) & WINDOW_MASK;
                    let mut len = 0usize;
                    while len < max_l && window[src] == data[i + len] {
                        if dist < len {
                            break;
                        }
                        src = (src + 1) & WINDOW_MASK;
                        len += 1;
                    }
                    if len > best_len {
                        best_len = len;
                        best_dist = dist;
                    }
                }
            }

            if best_len >= THRESHOLD {
                bw.encode_sym(&mut huff, 256 + best_len - THRESHOLD);
                let upper = best_dist >> 6;
                let lower = best_dist & 0x3F;
                let plen = pos_len[upper];
                let pcode = pos_code[upper];
                for shift in (0..plen).rev() {
                    bw.push_bit((pcode >> shift) & 1);
                }
                for shift in (0..6).rev() {
                    bw.push_bit(((lower >> shift) & 1) as u8);
                }
                for _ in 0..best_len {
                    let b = data[i];
                    window[wpos] = b;
                    wpos = (wpos + 1) & WINDOW_MASK;
                    i += 1;
                }
            } else {
                let b = data[i];
                bw.encode_sym(&mut huff, usize::from(b));
                window[wpos] = b;
                wpos = (wpos + 1) & WINDOW_MASK;
                i += 1;
            }
        }

        bw.finish()
    }

    #[test]
    fn roundtrip_literals_and_matches() {
        let mut payload = Vec::new();
        for _ in 0..40 {
            payload.extend_from_slice(b"    LHA -lh1- dynamic Huffman synthetic test! ");
        }
        let compressed = encode_lh1_reference(&payload);
        assert!(compressed.len() < payload.len());
        let decoded = decompress_lh1(&compressed, payload.len(), 1024 * 1024).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn roundtrip_triggers_huffman_reconst() {
        let mut payload = Vec::with_capacity(40_000);
        for i in 0..40_000usize {
            payload.push(((i * 37 + (i >> 5)) & 0xFF) as u8);
        }
        let compressed = encode_lh1_reference(&payload);
        let mut ws = Lh1Workspace::new();
        let mut out = Vec::new();
        let mut crc = Crc16Hasher::new();
        let n = ws
            .decompress_to(
                &compressed,
                payload.len(),
                1024 * 1024,
                DecodePolicy::Strict,
                &mut out,
                &mut crc,
            )
            .unwrap();
        assert_eq!(n, payload.len() as u64);
        assert_eq!(out, payload);
        assert_eq!(crc.finalize(), crc16_arc(&payload));
    }

    #[test]
    fn roundtrip_initial_space_window_match() {
        let payload = b"                                        HELLO";
        let compressed = encode_lh1_reference(payload);
        let decoded = decompress_lh1(&compressed, payload.len(), 1024).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn strict_rejects_truncated_lh1_stream_past_eof() {
        let payload = b"truncated lh1 stream test payload";
        let mut compressed = encode_lh1_reference(payload);
        compressed.truncate(compressed.len() / 2);
        let mut ws = Lh1Workspace::new();
        let mut out = Vec::new();
        let mut crc = Crc16Hasher::new();
        assert_eq!(
            ws.decompress_to(
                &compressed,
                payload.len(),
                1024,
                DecodePolicy::Strict,
                &mut out,
                &mut crc,
            ),
            Err(Error::Truncated)
        );
    }

    #[test]
    fn enforces_max_output_limit() {
        assert!(matches!(
            decompress_lh1(&[0x00, 0xFF], 64, 32),
            Err(Error::LimitExceeded {
                limit: "max_output_bytes",
                actual: 64,
                max: 32,
            })
        ));
    }
}
