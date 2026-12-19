//! Clean-room LHA/LZH `-lh4-` and `-lh5-` decompressor (static-block canonical
//! Huffman + LZSS sliding window).
//!
//! - `-lh4-`: 4 KiB sliding window (`NP = 13`, `DICBIT = 12`)
//! - `-lh5-`: 8 KiB sliding window (`NP = 14`, `DICBIT = 13`)

use std::io::Write;

use crate::crc16::Crc16Hasher;
use crate::window::RingWindow;
use crate::{DecodePolicy, Error};

const NC: usize = 510; // 256 literals + 254 match lengths (3..=256)
const NT: usize = 19; // code-length tree alphabet size
const NP_LH4: usize = 13;
const NP_LH5: usize = 14;
const TBIT: u8 = 5;
const CBIT: u8 = 9;
const PBIT: u8 = 4;
const THRESHOLD: usize = 3;

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bits_in: u8,
    bits_consumed: u64,
    total_bits: u64,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bits_in: 0,
            bits_consumed: 0,
            total_bits: (data.len() as u64).saturating_mul(8),
        }
    }

    #[inline]
    fn ensure(&mut self, n: u8) {
        while self.bits_in < n {
            let b = if self.pos < self.data.len() {
                let v = self.data[self.pos];
                self.pos += 1;
                v
            } else {
                0
            };
            self.bit_buf = (self.bit_buf << 8) | u32::from(b);
            self.bits_in += 8;
        }
    }

    #[inline]
    fn peek(&mut self, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        self.ensure(n);
        (self.bit_buf >> (self.bits_in - n)) & ((1u32 << n) - 1)
    }

    #[inline]
    fn drop_bits(&mut self, n: u8) {
        self.ensure(n);
        self.bits_in -= n;
        self.bits_consumed += u64::from(n);
    }

    #[inline]
    fn get_bits(&mut self, n: u8) -> u32 {
        let v = self.peek(n);
        self.drop_bits(n);
        v
    }

    #[inline]
    fn overread(&self) -> bool {
        self.bits_consumed > self.total_bits
    }
}

/// Reusable canonical Huffman table with O(1) lookup for codes up to `table_bits`,
/// binary tree fallback for longer codes, and zero-allocation inline constant-symbol mode.
struct HuffTable {
    table_bits: u8,
    max_nchar: usize,
    single: Option<u16>,
    nchar: usize,
    table: Vec<u16>,
    left: Vec<u16>,
    right: Vec<u16>,
    bit_len: Vec<u8>,
}

impl HuffTable {
    fn new(table_bits: u8, max_nchar: usize) -> Self {
        Self {
            table_bits,
            max_nchar,
            single: None,
            nchar: 0,
            table: Vec::new(),
            left: Vec::new(),
            right: Vec::new(),
            bit_len: Vec::new(),
        }
    }

    /// Represent a constant single-symbol Huffman tree inline with zero heap allocations.
    #[inline]
    fn set_single(&mut self, sym: u16) {
        self.single = Some(sym);
        self.nchar = 0;
    }

    /// Rebuild the canonical Huffman table in place, reusing existing buffer capacity.
    fn rebuild(&mut self, nchar: usize, bit_len: &[u8]) -> Result<(), Error> {
        let mut count = [0u32; 17];
        for &bl in &bit_len[..nchar] {
            if bl > 16 {
                return Err(Error::InvalidStream(
                    "Huffman code length exceeds 16".to_string(),
                ));
            }
            count[usize::from(bl)] += 1;
        }

        let mut start = [0u32; 18];
        start[1] = 0;
        for i in 1..=16 {
            start[i + 1] = start[i] + (count[i] << (16 - i));
        }
        if start[17] != 0x1_0000 {
            return Err(Error::InvalidStream(
                "incomplete or oversubscribed canonical Huffman table".to_string(),
            ));
        }

        let table_bits = self.table_bits;
        let jutbits = 16 - u32::from(table_bits);
        let mut weight = [0u32; 17];
        for i in 1..=usize::from(table_bits) {
            start[i] >>= jutbits;
            weight[i] = 1u32 << (usize::from(table_bits) - i);
        }
        for (i, slot) in weight
            .iter_mut()
            .enumerate()
            .skip(usize::from(table_bits) + 1)
        {
            *slot = 1u32 << (16 - i);
        }

        let table_size = 1usize << table_bits;
        let max_tree = 2 * self.max_nchar + 1;
        let tree_size = 2 * nchar + 1;

        if self.table.capacity() < table_size {
            self.table.reserve_exact(table_size - self.table.len());
        }
        if self.left.capacity() < max_tree {
            self.left.reserve_exact(max_tree - self.left.len());
        }
        if self.right.capacity() < max_tree {
            self.right.reserve_exact(max_tree - self.right.len());
        }
        if self.bit_len.capacity() < self.max_nchar {
            self.bit_len
                .reserve_exact(self.max_nchar - self.bit_len.len());
        }

        self.table.clear();
        self.table.resize(table_size, 0);
        self.left.clear();
        self.left.resize(tree_size, 0);
        self.right.clear();
        self.right.resize(tree_size, 0);
        self.bit_len.clear();
        self.bit_len.extend_from_slice(&bit_len[..nchar]);

        let mut avail = nchar as u16;
        let mask = 1u32 << (15 - u32::from(table_bits));

        for (ch, &len_u8) in bit_len[..nchar].iter().enumerate() {
            let len = usize::from(len_u8);
            if len == 0 {
                continue;
            }
            let code = start[len];
            let next_code = code + weight[len];
            if len <= usize::from(table_bits) {
                if next_code as usize > table_size {
                    return Err(Error::InvalidStream("Huffman table overflow".to_string()));
                }
                for slot in &mut self.table[code as usize..next_code as usize] {
                    *slot = ch as u16;
                }
            } else {
                let mut k = code;
                let idx = (k >> jutbits) as usize;
                let mut cur_slot_is_table = true;
                let mut cur_node = 0usize;
                let mut cur_is_left = true;
                let mut i = len - usize::from(table_bits);
                while i != 0 {
                    let node_val = if cur_slot_is_table {
                        self.table[idx]
                    } else if cur_is_left {
                        self.left[cur_node]
                    } else {
                        self.right[cur_node]
                    };
                    let next_node = if node_val == 0 {
                        let a = avail;
                        if usize::from(a) >= self.left.len() {
                            return Err(Error::InvalidStream(
                                "Huffman tree node overflow".to_string(),
                            ));
                        }
                        avail += 1;
                        self.left[usize::from(a)] = 0;
                        self.right[usize::from(a)] = 0;
                        if cur_slot_is_table {
                            self.table[idx] = a;
                        } else if cur_is_left {
                            self.left[cur_node] = a;
                        } else {
                            self.right[cur_node] = a;
                        }
                        a
                    } else {
                        node_val
                    };
                    cur_slot_is_table = false;
                    cur_node = usize::from(next_node);
                    cur_is_left = (k & mask) == 0;
                    k <<= 1;
                    i -= 1;
                }
                if cur_is_left {
                    self.left[cur_node] = ch as u16;
                } else {
                    self.right[cur_node] = ch as u16;
                }
            }
            start[len] = next_code;
        }

        self.single = None;
        self.nchar = nchar;
        Ok(())
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<usize, Error> {
        if let Some(sym) = self.single {
            return Ok(usize::from(sym));
        }

        let mut sym = usize::from(self.table[br.peek(self.table_bits) as usize]);
        let nchar = self.nchar;
        if sym < nchar {
            let bl = self.bit_len[sym];
            br.drop_bits(bl);
            return Ok(sym);
        }
        let mut mask = 1u32 << (15 - u32::from(self.table_bits));
        let peek16 = br.peek(16);
        while sym >= nchar {
            if sym >= self.left.len() {
                return Err(Error::InvalidStream(
                    "Huffman tree walk out of bounds".to_string(),
                ));
            }
            sym = if (peek16 & mask) != 0 {
                usize::from(self.right[sym])
            } else {
                usize::from(self.left[sym])
            };
            mask >>= 1;
            if mask == 0 && sym >= nchar {
                return Err(Error::InvalidStream(
                    "Huffman code exceeds 16 bits".to_string(),
                ));
            }
        }
        br.drop_bits(self.bit_len[sym]);
        Ok(sym)
    }
}

/// Reusable scratch storage for `-lh4-` and `-lh5-` static Huffman decompression.
///
/// Reuses Huffman lookup tables across blocks within a stream and across multiple
/// extracted entries so multi-block streams perform zero per-block heap allocations
/// after initialization.
pub(crate) struct Lh5Workspace {
    c_table: HuffTable,
    /// Shared 8-bit table used first as the PT code-length table and then as the P distance table.
    pt_table: HuffTable,
    pt_len: [u8; NT],
    c_len: [u8; NC],
    window: RingWindow<8192>,
}

impl Lh5Workspace {
    pub(crate) fn new() -> Self {
        Self {
            c_table: HuffTable::new(12, NC),
            pt_table: HuffTable::new(8, NT),
            pt_len: [0u8; NT],
            c_len: [0u8; NC],
            window: RingWindow::new(0),
        }
    }

    pub(crate) fn decompress_lh4_to<W: Write>(
        &mut self,
        input: &[u8],
        expected_size: usize,
        max_output: usize,
        policy: DecodePolicy,
        sink: &mut W,
        crc: &mut Crc16Hasher,
    ) -> Result<u64, Error> {
        self.decompress_static_to(
            input,
            expected_size,
            max_output,
            NP_LH4,
            4096,
            policy,
            sink,
            crc,
        )
    }

    pub(crate) fn decompress_lh5_to<W: Write>(
        &mut self,
        input: &[u8],
        expected_size: usize,
        max_output: usize,
        policy: DecodePolicy,
        sink: &mut W,
        crc: &mut Crc16Hasher,
    ) -> Result<u64, Error> {
        self.decompress_static_to(
            input,
            expected_size,
            max_output,
            NP_LH5,
            8192,
            policy,
            sink,
            crc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decompress_static_to<W: Write>(
        &mut self,
        input: &[u8],
        expected_size: usize,
        max_output: usize,
        np: usize,
        window_size: usize,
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

        let mut br = BitReader::new(input);
        self.window.reset(0);
        let mut blocksize: usize = 0;
        let expected_u64 = expected_size as u64;

        while self.window.written() < expected_u64 {
            if blocksize == 0 {
                blocksize = br.get_bits(16) as usize;
                if br.overread() {
                    return Err(Error::Truncated);
                }
                if blocksize == 0 {
                    return Err(Error::InvalidStream(
                        "unexpected zero blocksize in -lh4-/-lh5- stream".to_string(),
                    ));
                }
                read_pt_len(
                    &mut br,
                    NT,
                    TBIT,
                    Some(3),
                    &mut self.pt_len,
                    &mut self.pt_table,
                )?;
                read_c_len(&mut br, &self.pt_table, &mut self.c_len, &mut self.c_table)?;
                read_pt_len(
                    &mut br,
                    np,
                    PBIT,
                    None,
                    &mut self.pt_len,
                    &mut self.pt_table,
                )?;
                if br.overread() {
                    return Err(Error::Truncated);
                }
            }
            blocksize -= 1;

            let sym = self.c_table.decode(&mut br)?;
            if sym < 256 {
                self.window.push_literal(sym as u8, sink, crc)?;
            } else {
                let length = sym - 256 + THRESHOLD;
                let p_sym = self.pt_table.decode(&mut br)?;
                let offset_minus_1 = if p_sym <= 1 {
                    p_sym
                } else {
                    let extra_bits = (p_sym - 1) as u8;
                    (1usize << extra_bits) + (br.get_bits(extra_bits) as usize)
                };
                let distance = offset_minus_1 + 1;
                if distance > window_size {
                    return Err(Error::InvalidStream(
                        "LZSS back-reference distance exceeds sliding window".to_string(),
                    ));
                }

                let remaining = (expected_u64 - self.window.written()) as usize;
                let copy_len = if length > remaining {
                    match policy {
                        DecodePolicy::Strict => {
                            return Err(Error::InvalidStream(
                                "LZSS match extends past declared original_size".to_string(),
                            ));
                        }
                        DecodePolicy::Compatible => remaining,
                    }
                } else {
                    length
                };

                self.window.push_match(distance, copy_len, sink, crc)?;
            }

            if br.overread() {
                return Err(Error::Truncated);
            }
        }

        self.window.flush(sink, crc)?;
        Ok(self.window.written())
    }
}

fn read_pt_len(
    br: &mut BitReader<'_>,
    nn: usize,
    nbit: u8,
    i_special: Option<usize>,
    pt_len: &mut [u8; NT],
    table: &mut HuffTable,
) -> Result<(), Error> {
    let n = br.get_bits(nbit) as usize;
    if n == 0 {
        let c = br.get_bits(nbit) as u16;
        if usize::from(c) >= nn {
            return Err(Error::InvalidStream(
                "single PT/P symbol out of range".to_string(),
            ));
        }
        table.set_single(c);
        return Ok(());
    }
    if n > nn {
        return Err(Error::InvalidStream(
            "PT/P table symbol count out of range".to_string(),
        ));
    }
    pt_len[..nn].fill(0);
    let mut i = 0usize;
    while i < n {
        let mut c = br.peek(3) as u8;
        if c == 7 {
            let mut mask = 1u32 << 12;
            let p16 = br.peek(16);
            while (p16 & mask) != 0 {
                mask >>= 1;
                c = c.saturating_add(1);
                if c > 16 {
                    return Err(Error::InvalidStream(
                        "PT/P unary code length exceeds 16".to_string(),
                    ));
                }
            }
            br.drop_bits(c - 3);
        } else {
            br.drop_bits(3);
        }
        pt_len[i] = c;
        i += 1;
        if Some(i) == i_special {
            let skip = br.get_bits(2) as usize;
            for _ in 0..skip {
                if i >= nn {
                    return Err(Error::InvalidStream(
                        "PT special zero run overflow".to_string(),
                    ));
                }
                pt_len[i] = 0;
                i += 1;
            }
        }
    }
    table.rebuild(nn, pt_len)
}

fn read_c_len(
    br: &mut BitReader<'_>,
    pt_table: &HuffTable,
    c_len: &mut [u8; NC],
    c_table: &mut HuffTable,
) -> Result<(), Error> {
    let n = br.get_bits(CBIT) as usize;
    if n == 0 {
        let c = br.get_bits(CBIT) as u16;
        if usize::from(c) >= NC {
            return Err(Error::InvalidStream(
                "single C symbol out of range".to_string(),
            ));
        }
        c_table.set_single(c);
        return Ok(());
    }
    if n > NC {
        return Err(Error::InvalidStream(
            "C table symbol count out of range".to_string(),
        ));
    }
    c_len[..NC].fill(0);
    let mut i = 0usize;
    while i < n {
        let sym = pt_table.decode(br)?;
        if sym <= 2 {
            let count = match sym {
                0 => 1,
                1 => br.get_bits(4) as usize + 3,
                _ => br.get_bits(CBIT) as usize + 20,
            };
            for _ in 0..count {
                if i >= n {
                    break;
                }
                c_len[i] = 0;
                i += 1;
            }
        } else {
            c_len[i] = (sym - 2) as u8;
            i += 1;
        }
    }
    c_table.rebuild(NC, c_len)
}

/// Decompress a raw `-lh4-` (4 KiB window) bitstream into `expected_size` bytes,
/// enforcing `max_output` as an upper bound.
pub fn decompress_lh4(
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
    let mut ws = Lh5Workspace::new();
    ws.decompress_lh4_to(
        input,
        expected_size,
        max_output,
        DecodePolicy::Strict,
        &mut out,
        &mut crc,
    )?;
    Ok(out)
}

/// Decompress a raw `-lh5-` (8 KiB window) bitstream into `expected_size` bytes,
/// enforcing `max_output` as an upper bound.
pub fn decompress_lh5(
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
    let mut ws = Lh5Workspace::new();
    ws.decompress_lh5_to(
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

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }

        fn write_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                let bit = ((val >> i) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.cur <<= 8 - self.bits;
                self.bytes.push(self.cur);
            }
            self.bytes
        }
    }

    fn build_overlap_lh5_stream() -> Vec<u8> {
        // Decodes "AB" + overlapping match(len=10, dist=2) => "ABABABABABAB" (12 bytes)
        let mut bw = BitWriter::new();
        bw.write_bits(3, 16); // blocksize = 3

        // PT-tree: sym 0 (len 2 -> 00), sym 2 (len 2 -> 01), sym 3 (len 2 -> 10), sym 4 (len 2 -> 11)
        bw.write_bits(5, TBIT);
        bw.write_bits(2, 3); // sym 0
        bw.write_bits(0, 3); // sym 1
        bw.write_bits(2, 3); // sym 2
        bw.write_bits(0, 2); // special skip = 0 after i == 3
        bw.write_bits(2, 3); // sym 3 (represents C len 1)
        bw.write_bits(2, 3); // sym 4 (represents C len 2)

        // C-tree: n = 264 (syms 0..264)
        bw.write_bits(264, CBIT);
        bw.write_bits(0b01, 2);
        bw.write_bits(45, CBIT);
        bw.write_bits(0b11, 2);
        bw.write_bits(0b11, 2);
        bw.write_bits(0b01, 2);
        bw.write_bits(176, CBIT);
        bw.write_bits(0b10, 2);

        // P-tree: constant symbol 1 (offset_minus_1 = 1 -> distance = 2)
        bw.write_bits(0, PBIT);
        bw.write_bits(1, PBIT);

        // Canonical C codes: sym 263 -> 0 (1 bit), sym 65 -> 10 (2 bits), sym 66 -> 11 (2 bits)
        bw.write_bits(0b10, 2); // 'A'
        bw.write_bits(0b11, 2); // 'B'
        bw.write_bits(0b0, 1); // match len 10, dist 2

        bw.finish()
    }

    #[test]
    fn decompresses_synthetic_lh5_with_overlap() {
        let compressed = build_overlap_lh5_stream();
        let out = decompress_lh5(&compressed, 12, 1024).unwrap();
        assert_eq!(out, b"ABABABABABAB");
    }

    #[test]
    fn single_symbol_huff_table_allocates_zero_heap() {
        // Constant-symbol stream: 16 copies of 'Z' (0x5A) using constant C-table and P-table.
        let mut bw = BitWriter::new();
        bw.write_bits(16, 16); // blocksize = 16
        bw.write_bits(0, TBIT);
        bw.write_bits(0, TBIT); // PT constant
        bw.write_bits(0, CBIT);
        bw.write_bits(u32::from(b'Z'), CBIT); // C constant = 'Z'
        bw.write_bits(0, PBIT);
        bw.write_bits(0, PBIT); // P constant

        let compressed = bw.finish();
        let mut ws = Lh5Workspace::new();
        let mut out = Vec::new();
        let mut crc = Crc16Hasher::new();
        let n = ws
            .decompress_lh5_to(
                &compressed,
                16,
                1024,
                DecodePolicy::Strict,
                &mut out,
                &mut crc,
            )
            .unwrap();
        assert_eq!(n, 16);
        assert_eq!(out, vec![b'Z'; 16]);
        assert_eq!(crc.finalize(), crc16_arc(&out));

        // Neither table allocated any heap buffers for constant-symbol trees!
        assert_eq!(ws.c_table.table.capacity(), 0);
        assert_eq!(ws.c_table.left.capacity(), 0);
        assert_eq!(ws.c_table.right.capacity(), 0);
        assert_eq!(ws.c_table.bit_len.capacity(), 0);
        assert_eq!(ws.pt_table.table.capacity(), 0);
    }

    #[test]
    fn multi_block_stream_reuses_huffman_tables_without_reallocating() {
        let block1 = build_overlap_lh5_stream();
        let mut ws = Lh5Workspace::new();
        let mut out = Vec::new();
        let mut crc = Crc16Hasher::new();

        // Warm up workspace on first stream
        ws.decompress_lh5_to(&block1, 12, 1024, DecodePolicy::Strict, &mut out, &mut crc)
            .unwrap();

        let c_ptr = ws.c_table.table.as_ptr();
        let c_cap = ws.c_table.table.capacity();
        let pt_ptr = ws.pt_table.table.as_ptr();
        let pt_cap = ws.pt_table.table.capacity();
        assert!(c_cap >= 4096);
        assert!(pt_cap >= 256);

        // Decode again — buffers must be reused in place with identical pointer & capacity
        out.clear();
        let mut crc2 = Crc16Hasher::new();
        ws.decompress_lh5_to(&block1, 12, 1024, DecodePolicy::Strict, &mut out, &mut crc2)
            .unwrap();
        assert_eq!(out, b"ABABABABABAB");
        assert_eq!(crc2.finalize(), crc16_arc(b"ABABABABABAB"));
        assert_eq!(ws.c_table.table.as_ptr(), c_ptr);
        assert_eq!(ws.c_table.table.capacity(), c_cap);
        assert_eq!(ws.pt_table.table.as_ptr(), pt_ptr);
        assert_eq!(ws.pt_table.table.capacity(), pt_cap);
    }

    #[test]
    fn strict_vs_compatible_match_overshoot() {
        // Stream emits 12 bytes ("AB" + match len 10), but caller declares expected_size = 8.
        let compressed = build_overlap_lh5_stream();
        let mut ws = Lh5Workspace::new();
        let mut out = Vec::new();
        let mut crc = Crc16Hasher::new();

        let err = ws
            .decompress_lh5_to(
                &compressed,
                8,
                1024,
                DecodePolicy::Strict,
                &mut out,
                &mut crc,
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidStream(_)));

        out.clear();
        let mut crc_compat = Crc16Hasher::new();
        let written = ws
            .decompress_lh5_to(
                &compressed,
                8,
                1024,
                DecodePolicy::Compatible,
                &mut out,
                &mut crc_compat,
            )
            .unwrap();
        assert_eq!(written, 8);
        assert_eq!(out, b"ABABABAB");
        assert_eq!(crc_compat.finalize(), crc16_arc(b"ABABABAB"));
    }

    #[test]
    fn enforces_max_output_limit() {
        assert!(matches!(
            decompress_lh5(&[0x00, 0x01], 128, 64),
            Err(Error::LimitExceeded {
                limit: "max_output_bytes",
                actual: 128,
                max: 64,
            })
        ));
    }
}
