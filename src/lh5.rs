//! Clean-room LHA/LZH `-lh4-` and `-lh5-` decompressor (static-block canonical
//! Huffman + LZSS sliding window).
//!
//! - `-lh4-`: 4 KiB sliding window (`NP = 13`, `DICBIT = 12`)
//! - `-lh5-`: 8 KiB sliding window (`NP = 14`, `DICBIT = 13`)

use crate::Error;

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
    bits_consumed: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bits_in: 0,
            bits_consumed: 0,
        }
    }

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

    fn peek(&mut self, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        self.ensure(n);
        (self.bit_buf >> (self.bits_in - n)) & ((1u32 << n) - 1)
    }

    fn drop_bits(&mut self, n: u8) {
        self.ensure(n);
        self.bits_in -= n;
        self.bits_consumed += usize::from(n);
    }

    fn get_bits(&mut self, n: u8) -> u32 {
        let v = self.peek(n);
        self.drop_bits(n);
        v
    }

    fn overread(&self) -> bool {
        self.bits_consumed > self.data.len().saturating_mul(8)
    }
}

/// Canonical Huffman table with O(1) lookup for codes up to `table_bits` and binary tree fallback.
struct HuffTable {
    table_bits: u8,
    table: Vec<u16>,
    left: Vec<u16>,
    right: Vec<u16>,
    bit_len: Vec<u8>,
}

impl HuffTable {
    fn build(nchar: usize, bit_len: &[u8], table_bits: u8) -> Result<Self, Error> {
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
        let mut table = vec![0u16; table_size];
        let mut left = vec![0u16; 2 * nchar + 1];
        let mut right = vec![0u16; 2 * nchar + 1];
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
                for slot in &mut table[code as usize..next_code as usize] {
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
                        table[idx]
                    } else if cur_is_left {
                        left[cur_node]
                    } else {
                        right[cur_node]
                    };
                    let next_node = if node_val == 0 {
                        let a = avail;
                        if usize::from(a) >= left.len() {
                            return Err(Error::InvalidStream(
                                "Huffman tree node overflow".to_string(),
                            ));
                        }
                        avail += 1;
                        left[usize::from(a)] = 0;
                        right[usize::from(a)] = 0;
                        if cur_slot_is_table {
                            table[idx] = a;
                        } else if cur_is_left {
                            left[cur_node] = a;
                        } else {
                            right[cur_node] = a;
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
                    left[cur_node] = ch as u16;
                } else {
                    right[cur_node] = ch as u16;
                }
            }
            start[len] = next_code;
        }

        Ok(Self {
            table_bits,
            table,
            left,
            right,
            bit_len: bit_len[..nchar].to_vec(),
        })
    }

    fn single(sym: u16, table_bits: u8) -> Self {
        Self {
            table_bits,
            table: vec![sym; 1usize << table_bits],
            left: Vec::new(),
            right: Vec::new(),
            bit_len: vec![0; usize::from(sym) + 1],
        }
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<usize, Error> {
        let mut sym = usize::from(self.table[br.peek(self.table_bits) as usize]);
        let nchar = self.bit_len.len();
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

fn read_pt_len(
    br: &mut BitReader<'_>,
    nn: usize,
    nbit: u8,
    i_special: Option<usize>,
) -> Result<HuffTable, Error> {
    let n = br.get_bits(nbit) as usize;
    if n == 0 {
        let c = br.get_bits(nbit) as u16;
        if usize::from(c) >= nn {
            return Err(Error::InvalidStream(
                "single PT/P symbol out of range".to_string(),
            ));
        }
        return Ok(HuffTable::single(c, 8));
    }
    if n > nn {
        return Err(Error::InvalidStream(
            "PT/P table symbol count out of range".to_string(),
        ));
    }
    let mut pt_len = vec![0u8; nn];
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
    HuffTable::build(nn, &pt_len, 8)
}

fn read_c_len(br: &mut BitReader<'_>, pt_table: &HuffTable) -> Result<HuffTable, Error> {
    let n = br.get_bits(CBIT) as usize;
    if n == 0 {
        let c = br.get_bits(CBIT) as u16;
        if usize::from(c) >= NC {
            return Err(Error::InvalidStream(
                "single C symbol out of range".to_string(),
            ));
        }
        return Ok(HuffTable::single(c, 12));
    }
    if n > NC {
        return Err(Error::InvalidStream(
            "C table symbol count out of range".to_string(),
        ));
    }
    let mut c_len = vec![0u8; NC];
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
    HuffTable::build(NC, &c_len, 12)
}

fn decompress_lh_static(
    input: &[u8],
    expected_size: usize,
    max_output: usize,
    np: usize,
    window_size: usize,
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

    let mut br = BitReader::new(input);
    let mut out = Vec::with_capacity(expected_size.min(1024 * 1024));
    let mut blocksize: usize = 0;
    let mut c_table = HuffTable::single(0, 12);
    let mut p_table = HuffTable::single(0, 8);

    while out.len() < expected_size {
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
            let t_table = read_pt_len(&mut br, NT, TBIT, Some(3))?;
            c_table = read_c_len(&mut br, &t_table)?;
            p_table = read_pt_len(&mut br, np, PBIT, None)?;
            if br.overread() {
                return Err(Error::Truncated);
            }
        }
        blocksize -= 1;

        let sym = c_table.decode(&mut br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else {
            let length = sym - 256 + THRESHOLD;
            let p_sym = p_table.decode(&mut br)?;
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
            let copy_len = length.min(expected_size - out.len());
            for _ in 0..copy_len {
                let b = if distance <= out.len() {
                    out[out.len() - distance]
                } else {
                    // LHA dictionary is pre-initialized with ASCII spaces (0x20).
                    0x20
                };
                out.push(b);
            }
        }

        if br.overread() {
            return Err(Error::Truncated);
        }
    }

    Ok(out)
}

/// Decompress a raw `-lh4-` (4 KiB window) bitstream into `expected_size` bytes,
/// enforcing `max_output` as an upper bound.
pub fn decompress_lh4(
    input: &[u8],
    expected_size: usize,
    max_output: usize,
) -> Result<Vec<u8>, Error> {
    decompress_lh_static(input, expected_size, max_output, NP_LH4, 4096)
}

/// Decompress a raw `-lh5-` (8 KiB window) bitstream into `expected_size` bytes,
/// enforcing `max_output` as an upper bound.
pub fn decompress_lh5(
    input: &[u8],
    expected_size: usize,
    max_output: usize,
) -> Result<Vec<u8>, Error> {
    decompress_lh_static(input, expected_size, max_output, NP_LH5, 8192)
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn decompresses_synthetic_lh5_with_overlap() {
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
        //   0..65  (65 zeros): sym 2 (01) + 9-bit (65 - 20 = 45)
        //   65 ('A'): sym 4 (11) -> len 2
        //   66 ('B'): sym 4 (11) -> len 2
        //   67..263 (196 zeros): sym 2 (01) + 9-bit (196 - 20 = 176)
        //   263 (match len 10): sym 3 (10) -> len 1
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

        let compressed = bw.finish();
        let out = decompress_lh5(&compressed, 12, 1024).unwrap();
        assert_eq!(out, b"ABABABABABAB");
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
