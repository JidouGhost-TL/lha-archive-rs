//! Clean-room LHA/LZH `-lh1-` decompressor (dynamic Huffman + 4 KiB LZSS).
//!
//! Implements the classic adaptive Huffman `-lh1-` format:
//! - 314-symbol dynamic Huffman tree (`0..=255` literals, `256..=313` match
//!   lengths `3..=60`) with frequency halving/reconstruction at `0x8000`
//! - Static canonical 6-bit upper-offset prefix table + 6 verbatim lower bits
//!   forming a 12-bit LZSS back-reference distance (`0..4096`)
//! - 4 KiB sliding window initialized with `0x20` (ASCII space) bytes

use crate::Error;

/// Sliding window size (4 KiB).
const WINDOW_SIZE: usize = 4096;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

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

/// Maximum zero-padding bytes allowed past end-of-input before reporting truncation.
const MAX_EOF_PAD_BYTES: usize = 8;

/// Canonical code-length distribution for the 64 upper-6-bit position symbols.
const POS_LENGTH_COUNTS: [(u8, usize); 6] = [
    (3, 1),  // symbol 0
    (4, 3),  // symbols 1..=3
    (5, 8),  // symbols 4..=11
    (6, 12), // symbols 12..=23
    (7, 24), // symbols 24..=47
    (8, 16), // symbols 48..=63
];

fn build_pos_tables() -> ([u8; 256], [u8; 256]) {
    let mut d_code = [0u8; 256];
    let mut d_len = [0u8; 256];
    let mut sym = 0u8;
    let mut idx = 0usize;
    for &(bits, count) in &POS_LENGTH_COUNTS {
        let repeat = 1usize << (8 - bits);
        for _ in 0..count {
            for _ in 0..repeat {
                d_code[idx] = sym;
                d_len[idx] = bits;
                idx += 1;
            }
            sym = sym.wrapping_add(1);
        }
    }
    (d_code, d_len)
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
    eof_pad_bytes: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
            eof_pad_bytes: 0,
        }
    }

    fn fill(&mut self, min_bits: u8) -> Result<(), Error> {
        while self.bit_count < min_bits {
            let byte = if self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                b
            } else {
                self.eof_pad_bytes += 1;
                if self.eof_pad_bytes > MAX_EOF_PAD_BYTES {
                    return Err(Error::Truncated);
                }
                0u8
            };
            self.bit_buf |= u32::from(byte) << (24 - self.bit_count);
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bit(&mut self) -> Result<usize, Error> {
        self.fill(1)?;
        let bit = (self.bit_buf >> 31) as usize;
        self.bit_buf <<= 1;
        self.bit_count -= 1;
        Ok(bit)
    }

    fn peek_u8(&mut self) -> Result<u8, Error> {
        self.fill(8)?;
        Ok((self.bit_buf >> 24) as u8)
    }

    fn skip_bits(&mut self, n: u8) {
        self.bit_buf <<= n;
        self.bit_count -= n;
    }

    fn read_bits(&mut self, n: u8) -> Result<u16, Error> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n)?;
        let val = (self.bit_buf >> (32 - n)) as u16;
        self.bit_buf <<= n;
        self.bit_count -= n;
        Ok(val)
    }
}

struct DynamicHuffman {
    /// Node frequencies; index `TREE_NODES` holds sentinel `0xFFFF`.
    freq: [u16; TREE_NODES + 1],
    /// Parent of each node `0..TREE_NODES`, and leaf node index for each symbol at `TREE_NODES + sym`.
    prnt: [usize; TREE_NODES + N_CHAR],
    /// Left child for internal nodes (`< TREE_NODES`) or `TREE_NODES + sym` for leaf nodes.
    son: [usize; TREE_NODES],
}

impl DynamicHuffman {
    fn new() -> Self {
        let mut h = Self {
            freq: [0u16; TREE_NODES + 1],
            prnt: [0usize; TREE_NODES + N_CHAR],
            son: [0usize; TREE_NODES],
        };

        for i in 0..N_CHAR {
            h.freq[i] = 1;
            h.son[i] = i + TREE_NODES;
            h.prnt[i + TREE_NODES] = i;
        }

        let mut j = 0usize;
        for i in N_CHAR..TREE_NODES {
            h.freq[i] = h.freq[j] + h.freq[j + 1];
            h.son[i] = j;
            h.prnt[j] = i;
            h.prnt[j + 1] = i;
            j += 2;
        }

        h.freq[TREE_NODES] = 0xFFFF;
        h.prnt[ROOT] = 0;
        h
    }

    fn reconst(&mut self) {
        // Collect leaf nodes in order into 0..N_CHAR with halved (rounded up) frequencies.
        let mut leaf_idx = 0usize;
        for i in 0..TREE_NODES {
            if self.son[i] >= TREE_NODES {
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
            let mut m = j;
            while m > k {
                self.freq[m] = self.freq[m - 1];
                self.son[m] = self.son[m - 1];
                m -= 1;
            }
            self.freq[k] = f;
            self.son[k] = i;
            i += 2;
        }

        // Reconnect parent pointers.
        for idx in 0..TREE_NODES {
            let child = self.son[idx];
            self.prnt[child] = idx;
            if child < TREE_NODES {
                self.prnt[child + 1] = idx;
            }
        }
        self.prnt[ROOT] = 0;
    }

    fn update(&mut self, sym: usize) {
        if self.freq[ROOT] == MAX_FREQ {
            self.reconst();
        }
        let mut c = self.prnt[sym + TREE_NODES];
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

                let i = self.son[c];
                self.prnt[i] = l;
                if i < TREE_NODES {
                    self.prnt[i + 1] = l;
                }

                let j = self.son[l];
                self.son[l] = i;
                self.prnt[j] = c;
                if j < TREE_NODES {
                    self.prnt[j + 1] = c;
                }
                self.son[c] = j;

                c = l;
            }

            c = self.prnt[c];
            if c == 0 {
                break;
            }
        }
    }

    fn decode_symbol(&mut self, bits: &mut BitReader<'_>) -> Result<usize, Error> {
        let mut c = self.son[ROOT];
        let mut depth = 0usize;
        while c < TREE_NODES {
            let bit = bits.read_bit()?;
            c = self.son[c + bit];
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
    if expected_size == 0 {
        return Ok(Vec::new());
    }
    if input.is_empty() {
        return Err(Error::Truncated);
    }

    let (d_code, d_len) = build_pos_tables();
    let mut huff = DynamicHuffman::new();
    let mut bits = BitReader::new(input);

    let mut window = [0x20u8; WINDOW_SIZE];
    let mut wpos = WINDOW_SIZE - MAX_MATCH;
    let mut out = Vec::with_capacity(expected_size.min(1024 * 1024));

    while out.len() < expected_size {
        let sym = huff.decode_symbol(&mut bits)?;
        if sym < 256 {
            let b = sym as u8;
            out.push(b);
            window[wpos] = b;
            wpos = (wpos + 1) & WINDOW_MASK;
        } else {
            let match_len = sym - 256 + THRESHOLD;
            let peek = usize::from(bits.peek_u8()?);
            let upper = usize::from(d_code[peek]);
            bits.skip_bits(d_len[peek]);
            let lower = usize::from(bits.read_bits(6)?);
            let dist = (upper << 6) | lower;

            let mut src = wpos.wrapping_sub(dist + 1) & WINDOW_MASK;
            for _ in 0..match_len {
                let b = window[src];
                src = (src + 1) & WINDOW_MASK;
                out.push(b);
                window[wpos] = b;
                wpos = (wpos + 1) & WINDOW_MASK;
                if out.len() == expected_size {
                    break;
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let mut node = huff.prnt[sym + TREE_NODES];
            while node != ROOT {
                let parent = huff.prnt[node];
                let left = huff.son[parent];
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
        let decoded = decompress_lh1(&compressed, payload.len(), 1024 * 1024).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn roundtrip_initial_space_window_match() {
        let payload = b"                                        HELLO";
        let compressed = encode_lh1_reference(payload);
        let decoded = decompress_lh1(&compressed, payload.len(), 1024).unwrap();
        assert_eq!(decoded, payload);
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
