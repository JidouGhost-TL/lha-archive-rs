use lha_archive::{
    crc16_arc, decompress_lh1, decompress_lh4, decompress_lh5, sanitize_entry_path, Archive,
    DecodePolicy, Decoder, Error, Limits, Method,
};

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

/// Build a valid `-lh5-` (or `-lh4-`) bitstream using fixed 8-bit literal Huffman blocks.
fn encode_lh_static_literals(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    for chunk in data.chunks(16_384) {
        bw.write_bits(chunk.len() as u32, 16);
        // PT-tree: constant symbol 10 (C length = 10 - 2 = 8 bits for all 256 literals)
        bw.write_bits(0, 5);
        bw.write_bits(10, 5);
        // C-tree: n = 256 (all 256 literals get length 8 from constant PT symbol 10)
        bw.write_bits(256, 9);
        // P-tree: constant symbol 0
        bw.write_bits(0, 4);
        bw.write_bits(0, 4);
        for &b in chunk {
            bw.write_bits(u32::from(b), 8);
        }
    }
    bw.finish()
}

/// Build a valid `-lh1-` bitstream using a minimal dynamic Huffman encoder (literals only).
fn encode_lh1_literals(data: &[u8]) -> Vec<u8> {
    const N_CHAR: usize = 314;
    const TREE_NODES: usize = 2 * N_CHAR - 1;
    const ROOT: usize = TREE_NODES - 1;
    const MAX_FREQ: u16 = 0x8000;

    let mut freq = [0u16; TREE_NODES + 1];
    let mut prnt = [0usize; TREE_NODES + N_CHAR];
    let mut son = [0usize; TREE_NODES];

    for i in 0..N_CHAR {
        freq[i] = 1;
        son[i] = i + TREE_NODES;
        prnt[i + TREE_NODES] = i;
    }
    let mut j = 0usize;
    for i in N_CHAR..TREE_NODES {
        freq[i] = freq[j] + freq[j + 1];
        son[i] = j;
        prnt[j] = i;
        prnt[j + 1] = i;
        j += 2;
    }
    freq[TREE_NODES] = 0xFFFF;
    prnt[ROOT] = 0;

    let mut bw = BitWriter::new();
    for &b in data {
        let sym = usize::from(b);
        let mut bits = Vec::new();
        let mut node = prnt[sym + TREE_NODES];
        while node != ROOT {
            let parent = prnt[node];
            let left = son[parent];
            bits.push(u32::from(node != left));
            node = parent;
        }
        for &bit in bits.iter().rev() {
            bw.write_bits(bit, 1);
        }

        assert!(freq[ROOT] < MAX_FREQ);
        let mut c = prnt[sym + TREE_NODES];
        loop {
            freq[c] += 1;
            let k = freq[c];
            let mut l = c + 1;
            if k > freq[l] {
                while k > freq[l + 1] {
                    l += 1;
                }
                freq[c] = freq[l];
                freq[l] = k;

                let i = son[c];
                prnt[i] = l;
                if i < TREE_NODES {
                    prnt[i + 1] = l;
                }
                let j_node = son[l];
                son[l] = i;
                prnt[j_node] = c;
                if j_node < TREE_NODES {
                    prnt[j_node + 1] = c;
                }
                son[c] = j_node;
                c = l;
            }
            c = prnt[c];
            if c == 0 {
                break;
            }
        }
    }
    bw.finish()
}

fn build_level0_member(
    name: &str,
    method: &[u8; 5],
    orig: &[u8],
    payload: &[u8],
    dos_ts: u32,
) -> Vec<u8> {
    let crc = crc16_arc(orig);
    let name_bytes = name.as_bytes();
    let mut hdr = Vec::new();
    hdr.extend_from_slice(method);
    hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&(orig.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&dos_ts.to_le_bytes());
    hdr.push(0x20);
    hdr.push(0x00); // Level 0
    hdr.push(name_bytes.len() as u8);
    hdr.extend_from_slice(name_bytes);
    hdr.extend_from_slice(&crc.to_le_bytes());

    let sum = hdr.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    let mut out = vec![hdr.len() as u8, sum];
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    out
}

fn build_level1_member(
    dir: &[u8],
    name: &str,
    method: &[u8; 5],
    orig: &[u8],
    payload: &[u8],
    unix_mtime: Option<u32>,
) -> Vec<u8> {
    let crc = crc16_arc(orig);
    let mut ext_headers: Vec<(u8, Vec<u8>)> = vec![(0x02, dir.to_vec())];
    if let Some(ts) = unix_mtime {
        ext_headers.push((0x54, ts.to_le_bytes().to_vec()));
    }

    // Build extended header chain (2-byte next_ext_size)
    let mut ext_bytes = Vec::new();
    let sizes: Vec<u16> = ext_headers
        .iter()
        .map(|(_, p)| (1 + p.len() + 2) as u16)
        .collect();
    for (idx, (ty, p)) in ext_headers.iter().enumerate() {
        ext_bytes.push(*ty);
        ext_bytes.extend_from_slice(p);
        let next_sz = sizes.get(idx + 1).copied().unwrap_or(0);
        ext_bytes.extend_from_slice(&next_sz.to_le_bytes());
    }

    let first_ext = sizes.first().copied().unwrap_or(0);
    let skip_size = (payload.len() + ext_bytes.len()) as u32;
    let name_bytes = name.as_bytes();

    let mut base = Vec::new();
    base.extend_from_slice(method);
    base.extend_from_slice(&skip_size.to_le_bytes());
    base.extend_from_slice(&(orig.len() as u32).to_le_bytes());
    base.extend_from_slice(&0x5421_1234u32.to_le_bytes()); // DOS timestamp
    base.push(0x20);
    base.push(0x01); // Level 1
    base.push(name_bytes.len() as u8);
    base.extend_from_slice(name_bytes);
    base.extend_from_slice(&crc.to_le_bytes());
    base.push(b'M'); // OS ID
    base.extend_from_slice(&first_ext.to_le_bytes());

    let sum = base.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    let mut out = vec![base.len() as u8, sum];
    out.extend_from_slice(&base);
    out.extend_from_slice(&ext_bytes);
    out.extend_from_slice(payload);
    out
}

#[allow(clippy::too_many_arguments)]
fn build_level2_member(
    dir: Option<&[u8]>,
    name: &str,
    method: &[u8; 5],
    orig: &[u8],
    payload: &[u8],
    unix_ts: u32,
    include_header_crc: bool,
    win_times: Option<(u64, u64, u64)>,
) -> Vec<u8> {
    let crc = crc16_arc(orig);
    let mut ext_headers: Vec<(u8, Vec<u8>)> = Vec::new();
    if include_header_crc {
        ext_headers.push((0x00, vec![0x00, 0x00])); // placeholder for header CRC-16
    }
    ext_headers.push((0x01, name.as_bytes().to_vec()));
    if let Some(d) = dir {
        ext_headers.push((0x02, d.to_vec()));
    }
    if let Some((c, m, a)) = win_times {
        let mut buf = Vec::with_capacity(24);
        buf.extend_from_slice(&c.to_le_bytes());
        buf.extend_from_slice(&m.to_le_bytes());
        buf.extend_from_slice(&a.to_le_bytes());
        ext_headers.push((0x41, buf));
    }

    let sizes: Vec<u16> = ext_headers
        .iter()
        .map(|(_, p)| (1 + p.len() + 2) as u16)
        .collect();
    let mut ext_bytes = Vec::new();
    for (idx, (ty, p)) in ext_headers.iter().enumerate() {
        ext_bytes.push(*ty);
        ext_bytes.extend_from_slice(p);
        let next_sz = sizes.get(idx + 1).copied().unwrap_or(0);
        ext_bytes.extend_from_slice(&next_sz.to_le_bytes());
    }

    let total_hdr_size = (26 + ext_bytes.len()) as u16;
    let first_ext = sizes.first().copied().unwrap_or(0);

    let mut hdr = Vec::new();
    hdr.extend_from_slice(&total_hdr_size.to_le_bytes());
    hdr.extend_from_slice(method);
    hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&(orig.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&unix_ts.to_le_bytes());
    hdr.push(0x00);
    hdr.push(0x02); // Level 2
    hdr.extend_from_slice(&crc.to_le_bytes());
    hdr.push(b'U'); // OS ID
    hdr.extend_from_slice(&first_ext.to_le_bytes());
    hdr.extend_from_slice(&ext_bytes);

    if include_header_crc {
        let hdr_crc = crc16_arc(&hdr);
        // Header CRC sits at offset 26 + 1 (right after ext_type 0x00)
        hdr[27..29].copy_from_slice(&hdr_crc.to_le_bytes());
    }

    hdr.extend_from_slice(payload);
    hdr
}

fn build_level3_member(
    dir: Option<&[u8]>,
    name: &str,
    method: &[u8; 5],
    orig: &[u8],
    payload: &[u8],
    unix_ts: u32,
    include_header_crc: bool,
) -> Vec<u8> {
    let crc = crc16_arc(orig);
    let mut ext_headers: Vec<(u8, Vec<u8>)> = Vec::new();
    if include_header_crc {
        ext_headers.push((0x00, vec![0x00, 0x00]));
    }
    ext_headers.push((0x01, name.as_bytes().to_vec()));
    if let Some(d) = dir {
        ext_headers.push((0x02, d.to_vec()));
    }

    let sizes: Vec<u32> = ext_headers
        .iter()
        .map(|(_, p)| (1 + p.len() + 4) as u32)
        .collect();
    let mut ext_bytes = Vec::new();
    for (idx, (ty, p)) in ext_headers.iter().enumerate() {
        ext_bytes.push(*ty);
        ext_bytes.extend_from_slice(p);
        let next_sz = sizes.get(idx + 1).copied().unwrap_or(0);
        ext_bytes.extend_from_slice(&next_sz.to_le_bytes());
    }

    let total_hdr_size = (32 + ext_bytes.len()) as u32;
    let first_ext = sizes.first().copied().unwrap_or(0);

    let mut hdr = Vec::new();
    hdr.extend_from_slice(&4u16.to_le_bytes()); // word_size = 4
    hdr.extend_from_slice(method);
    hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&(orig.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&unix_ts.to_le_bytes());
    hdr.push(0x00);
    hdr.push(0x03); // Level 3
    hdr.extend_from_slice(&crc.to_le_bytes());
    hdr.push(b'U'); // OS ID
    hdr.extend_from_slice(&total_hdr_size.to_le_bytes());
    hdr.extend_from_slice(&first_ext.to_le_bytes());
    hdr.extend_from_slice(&ext_bytes);

    if include_header_crc {
        let hdr_crc = crc16_arc(&hdr);
        // Header CRC sits at offset 32 + 1 (right after ext_type 0x00)
        hdr[33..35].copy_from_slice(&hdr_crc.to_le_bytes());
    }

    hdr.extend_from_slice(payload);
    hdr
}

#[test]
fn parses_and_extracts_all_header_levels_0_1_2_3() {
    let payload = b"Synthetic archive payload across all four LHA header levels.";

    let mut a0_bytes = build_level0_member("level0.txt", b"-lh0-", payload, payload, 0x1122_3344);
    a0_bytes.push(0x00);
    let a0 = Archive::parse(&a0_bytes).unwrap();
    assert_eq!(a0.entries().len(), 1);
    assert_eq!(a0.entries()[0].header_level, 0);
    assert_eq!(a0.entries()[0].path, "level0.txt");
    assert_eq!(a0.entries()[0].timestamp.dos, Some(0x1122_3344));
    assert_eq!(a0.extract(&a0.entries()[0]).unwrap(), payload);

    let mut a1_bytes = build_level1_member(
        b"sub\xFFdir",
        "level1.bin",
        b"-lh0-",
        payload,
        payload,
        Some(1_700_000_000),
    );
    a1_bytes.push(0x00);
    let a1 = Archive::parse(&a1_bytes).unwrap();
    assert_eq!(a1.entries()[0].header_level, 1);
    assert_eq!(a1.entries()[0].path, "sub/dir/level1.bin");
    assert_eq!(a1.entries()[0].os_id, Some(b'M'));
    assert_eq!(a1.entries()[0].timestamp.unix, Some(1_700_000_000));
    assert_eq!(a1.extract(&a1.entries()[0]).unwrap(), payload);

    let mut a2_bytes = build_level2_member(
        Some(b"nested\xFFfolder"),
        "level2.dat",
        b"-lh0-",
        payload,
        payload,
        1_710_000_000,
        true,
        Some((100, 200, 300)),
    );
    a2_bytes.extend_from_slice(&[0x00, 0x00]);
    let a2 = Archive::parse(&a2_bytes).unwrap();
    assert_eq!(a2.entries()[0].header_level, 2);
    assert_eq!(a2.entries()[0].path, "nested/folder/level2.dat");
    assert_eq!(a2.entries()[0].timestamp.unix, Some(1_710_000_000));
    assert_eq!(a2.entries()[0].timestamp.windows_created, Some(100));
    assert_eq!(a2.entries()[0].timestamp.windows_modified, Some(200));
    assert_eq!(a2.entries()[0].timestamp.windows_accessed, Some(300));
    assert_eq!(a2.extract(&a2.entries()[0]).unwrap(), payload);

    let mut a3_bytes = build_level3_member(
        Some(b"alpha\xFFbeta"),
        "level3.bin",
        b"-lh0-",
        payload,
        payload,
        1_720_000_000,
        true,
    );
    a3_bytes.extend_from_slice(&[0x00, 0x00]);
    let a3 = Archive::parse(&a3_bytes).unwrap();
    assert_eq!(a3.entries()[0].header_level, 3);
    assert_eq!(a3.entries()[0].path, "alpha/beta/level3.bin");
    assert_eq!(a3.entries()[0].timestamp.unix, Some(1_720_000_000));
    assert_eq!(a3.extract(&a3.entries()[0]).unwrap(), payload);
}

#[test]
fn handles_level2_header_size_multiple_of_256() {
    // Construct a Level 2 header whose total_header_size is exactly 256 (0x00, 0x01 LE)
    // so byte 0 is 0x00, ensuring it is not mistaken for an end-of-archive marker.
    let payload = b"256-byte level 2 header";
    // 26 base + (1 + name_len + 2) = 256 => name_len = 227
    let long_name = "a".repeat(227);
    let mut bytes = build_level2_member(
        None,
        &long_name,
        b"-lh0-",
        payload,
        payload,
        1_700_000_001,
        false,
        None,
    );
    assert_eq!(bytes[0], 0x00);
    assert_eq!(bytes[1], 0x01);
    bytes.push(0x00);

    let archive = Archive::parse(&bytes).unwrap();
    assert_eq!(archive.entries().len(), 1);
    assert_eq!(archive.entries()[0].path, long_name);
    assert_eq!(archive.extract(&archive.entries()[0]).unwrap(), payload);
}

#[test]
fn extracts_lh0_lh1_lh4_lh5_and_lhd_in_one_archive() {
    let p0 = b"Stored -lh0- member bytes";
    let p1 = b"Dynamic Huffman -lh1- member payload 0123456789";
    let p4 = b"Static Huffman -lh4- member payload ABCDEFGHIJ";
    let p5 = b"Static Huffman -lh5- member payload KLMNOPQRST";

    let c1 = encode_lh1_literals(p1);
    let c4 = encode_lh_static_literals(p4);
    let c5 = encode_lh_static_literals(p5);

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&build_level0_member("m0.bin", b"-lh0-", p0, p0, 0));
    bytes.extend_from_slice(&build_level0_member("m1.bin", b"-lh1-", p1, &c1, 0));
    bytes.extend_from_slice(&build_level1_member(
        b"dir", "m4.bin", b"-lh4-", p4, &c4, None,
    ));
    bytes.extend_from_slice(&build_level2_member(
        Some(b"dir"),
        "m5.bin",
        b"-lh5-",
        p5,
        &c5,
        0,
        true,
        None,
    ));
    bytes.extend_from_slice(&build_level0_member("empty_dir/", b"-lhd-", b"", b"", 0));
    bytes.push(0x00);

    let archive = Archive::parse(&bytes).unwrap();
    assert_eq!(archive.entries().len(), 5);
    assert_eq!(archive.entries()[0].method, Method::Lh0);
    assert_eq!(archive.entries()[1].method, Method::Lh1);
    assert_eq!(archive.entries()[2].method, Method::Lh4);
    assert_eq!(archive.entries()[3].method, Method::Lh5);
    assert!(archive.entries()[4].is_dir());

    let extracted = archive.extract_all().unwrap();
    assert_eq!(extracted.len(), 4);
    assert_eq!(extracted[0], ("m0.bin".to_string(), p0.to_vec()));
    assert_eq!(extracted[1], ("m1.bin".to_string(), p1.to_vec()));
    assert_eq!(extracted[2], ("dir/m4.bin".to_string(), p4.to_vec()));
    assert_eq!(extracted[3], ("dir/m5.bin".to_string(), p5.to_vec()));
}

#[test]
fn enforces_limits_members_output_and_total() {
    let p = vec![0x42u8; 64];
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&build_level0_member("a.bin", b"-lh0-", &p, &p, 0));
    bytes.extend_from_slice(&build_level0_member("b.bin", b"-lh0-", &p, &p, 0));
    bytes.push(0x00);

    // max_members
    let err = Archive::parse_with_limits(
        &bytes,
        Limits {
            max_members: 1,
            ..Limits::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::LimitExceeded {
            limit: "max_members",
            actual: 2,
            max: 1
        }
    ));

    // max_output_bytes
    let archive = Archive::parse_with_limits(
        &bytes,
        Limits {
            max_output_bytes: 32,
            ..Limits::default()
        },
    )
    .unwrap();
    let err = archive.extract(&archive.entries()[0]).unwrap_err();
    assert!(matches!(
        err,
        Error::LimitExceeded {
            limit: "max_output_bytes",
            actual: 64,
            max: 32
        }
    ));

    // max_total_output_bytes
    let archive = Archive::parse_with_limits(
        &bytes,
        Limits {
            max_output_bytes: 64,
            max_total_output_bytes: 100,
            ..Limits::default()
        },
    )
    .unwrap();
    let err = archive.extract_all().unwrap_err();
    assert!(matches!(
        err,
        Error::LimitExceeded {
            limit: "max_total_output_bytes",
            actual: 128,
            max: 100
        }
    ));
}

#[test]
fn rejects_crc_and_checksum_mismatches() {
    let payload = b"integrity check payload";

    // Level 0 header checksum mismatch
    let mut bad_sum = build_level0_member("f.bin", b"-lh0-", payload, payload, 0);
    bad_sum[1] ^= 0x01;
    assert!(matches!(
        Archive::parse(&bad_sum),
        Err(Error::HeaderChecksumMismatch { .. })
    ));

    // Level 0 payload CRC-16 mismatch
    let mut bad_crc = build_level0_member("f.bin", b"-lh0-", payload, payload, 0);
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xFF;
    bad_crc.push(0x00);
    let archive = Archive::parse(&bad_crc).unwrap();
    assert!(matches!(
        archive.extract(&archive.entries()[0]),
        Err(Error::CrcMismatch { .. })
    ));

    // Level 2 common header CRC-16 mismatch
    let mut bad_l2_crc =
        build_level2_member(None, "l2.bin", b"-lh0-", payload, payload, 0, true, None);
    bad_l2_crc[27] ^= 0xFF;
    assert!(matches!(
        Archive::parse(&bad_l2_crc),
        Err(Error::HeaderCrcMismatch { .. })
    ));

    // Level 3 common header CRC-16 mismatch
    let mut bad_l3_crc = build_level3_member(None, "l3.bin", b"-lh0-", payload, payload, 0, true);
    bad_l3_crc[33] ^= 0xFF;
    assert!(matches!(
        Archive::parse(&bad_l3_crc),
        Err(Error::HeaderCrcMismatch { .. })
    ));
}

#[test]
fn rejects_truncated_malformed_and_unsupported_inputs() {
    assert_eq!(Archive::parse(&[]).unwrap_err(), Error::TooShort);
    assert_eq!(Archive::parse(&[0x01, 0x02]).unwrap_err(), Error::TooShort);
    assert!(matches!(
        Archive::parse(&[0x00]),
        Err(Error::InvalidHeader(_))
    ));

    // Truncated payload
    let payload = b"1234567890";
    let mut truncated = build_level0_member("t.bin", b"-lh0-", payload, payload, 0);
    truncated.pop();
    assert_eq!(Archive::parse(&truncated).unwrap_err(), Error::Truncated);

    // Unsupported compression method
    let mut unsup = build_level0_member("u.bin", b"-lh6-", payload, payload, 0);
    unsup.push(0x00);
    let archive = Archive::parse(&unsup).unwrap();
    assert_eq!(
        archive.extract(&archive.entries()[0]).unwrap_err(),
        Error::UnsupportedMethod(Method::Unknown(*b"-lh6-"))
    );

    // Unsupported header level
    let mut bad_level = vec![0u8; 32];
    bad_level[0] = 24;
    bad_level[2..7].copy_from_slice(b"-lh0-");
    bad_level[20] = 9;
    assert!(matches!(
        Archive::parse(&bad_level),
        Err(Error::InvalidHeader(_))
    ));

    // Zero blocksize in -lh5- and -lh4-
    assert!(matches!(
        decompress_lh5(&[0x00, 0x00, 0x00, 0x00], 16, 1024),
        Err(Error::InvalidStream(_))
    ));
    assert!(matches!(
        decompress_lh4(&[0x00, 0x00, 0x00, 0x00], 16, 1024),
        Err(Error::InvalidStream(_))
    ));

    // Empty input for non-zero expected size
    assert_eq!(decompress_lh1(&[], 8, 1024).unwrap_err(), Error::Truncated);
    assert_eq!(decompress_lh5(&[], 8, 1024).unwrap_err(), Error::Truncated);
}

#[test]
fn sanitizes_traversal_paths() {
    assert_eq!(
        sanitize_entry_path("/../../etc\\passwd"),
        "etc/passwd".to_string()
    );
    assert_eq!(sanitize_entry_path("./a/./b/../c.txt"), "a/b/c.txt");
}

#[test]
fn streams_multi_block_payload_larger_than_window_with_reusable_decoder() {
    // 40 KiB payload exercises multiple 16 KiB -lh5- blocks, 8 KiB ring-window wraparound,
    // 4 KiB output-buffer flushes, and incremental CRC-16/ARC verification.
    let mut big_payload = Vec::with_capacity(40_000);
    for i in 0..40_000usize {
        big_payload.push(((i * 73 + (i >> 4)) & 0xFF) as u8);
    }
    let c5 = encode_lh_static_literals(&big_payload);
    let c4 = encode_lh_static_literals(&big_payload[..12_000]);
    let c1 = encode_lh1_literals(&big_payload[..4_096]);

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&build_level2_member(
        Some(b"stream"),
        "big.lh5",
        b"-lh5-",
        &big_payload,
        &c5,
        1_700_000_000,
        true,
        None,
    ));
    bytes.extend_from_slice(&build_level1_member(
        b"stream",
        "med.lh4",
        b"-lh4-",
        &big_payload[..12_000],
        &c4,
        None,
    ));
    bytes.extend_from_slice(&build_level0_member(
        "small.lh1",
        b"-lh1-",
        &big_payload[..4_096],
        &c1,
        0,
    ));
    bytes.push(0x00);

    let archive = Archive::parse(&bytes).unwrap();
    let mut decoder = Decoder::new();

    let mut out5 = Vec::new();
    assert_eq!(
        decoder.extract_to(&archive, 0, &mut out5).unwrap(),
        big_payload.len() as u64
    );
    assert_eq!(out5, big_payload);

    let mut out4 = Vec::new();
    assert_eq!(
        decoder.extract_to(&archive, 1, &mut out4).unwrap(),
        12_000u64
    );
    assert_eq!(out4, &big_payload[..12_000]);

    let mut out1 = Vec::new();
    assert_eq!(archive.extract_to(2, &mut out1).unwrap(), 4_096u64);
    assert_eq!(out1, &big_payload[..4_096]);

    // extract_by_index convenience wrapper
    assert_eq!(archive.extract_by_index(2).unwrap(), &big_payload[..4_096]);

    // Out-of-bounds index returns EntryOutOfBounds
    assert_eq!(
        archive.extract_to(99, &mut Vec::new()),
        Err(Error::EntryOutOfBounds { index: 99, len: 3 })
    );
}

#[test]
fn streaming_propagates_sink_io_errors() {
    struct FailingWriter;
    impl std::io::Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "simulated disk full",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let payload = b"streaming sink io error test";
    let mut bytes = build_level0_member("io.bin", b"-lh0-", payload, payload, 0);
    bytes.push(0x00);

    let archive = Archive::parse(&bytes).unwrap();
    let err = archive.extract_to(0, &mut FailingWriter).unwrap_err();
    assert!(matches!(
        err,
        Error::Io {
            kind: std::io::ErrorKind::WriteZero,
            ..
        }
    ));
}

#[test]
fn preserves_raw_non_ascii_filename_and_directory_bytes() {
    // Shift-JIS bytes for "あ.txt" (0x82, 0xA0, ".txt") in raw Level 0 and Level 2 headers.
    let sjis_name: &[u8] = &[0x82, 0xA0, b'.', b't', b'x', b't'];
    let sjis_dir: &[u8] = &[0x82, 0xA2, 0xFF, b's', b'u', b'b'];
    let payload = b"shift-jis member";
    let crc = crc16_arc(payload);

    // Build Level 2 member with raw non-ASCII dir (0x02) and filename (0x01)
    let ext_headers: Vec<(u8, Vec<u8>)> =
        vec![(0x01, sjis_name.to_vec()), (0x02, sjis_dir.to_vec())];
    let sizes: Vec<u16> = ext_headers
        .iter()
        .map(|(_, p)| (1 + p.len() + 2) as u16)
        .collect();
    let mut ext_bytes = Vec::new();
    for (idx, (ty, p)) in ext_headers.iter().enumerate() {
        ext_bytes.push(*ty);
        ext_bytes.extend_from_slice(p);
        let next_sz = sizes.get(idx + 1).copied().unwrap_or(0);
        ext_bytes.extend_from_slice(&next_sz.to_le_bytes());
    }
    let total_hdr_size = (26 + ext_bytes.len()) as u16;
    let first_ext = sizes[0];
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&total_hdr_size.to_le_bytes());
    bytes.extend_from_slice(b"-lh0-");
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.push(0x00);
    bytes.push(0x02);
    bytes.extend_from_slice(&crc.to_le_bytes());
    bytes.push(b'M');
    bytes.extend_from_slice(&first_ext.to_le_bytes());
    bytes.extend_from_slice(&ext_bytes);
    bytes.extend_from_slice(payload);
    bytes.push(0x00);

    let archive = Archive::parse(&bytes).unwrap();
    let entry = &archive.entries()[0];
    assert_eq!(entry.path(), "__/sub/__.txt");
    assert_eq!(entry.raw_name(), sjis_name);
    assert_eq!(entry.raw_dir(), Some(sjis_dir));
    assert_eq!(entry.raw_path_bytes(), [sjis_dir, b"/", sjis_name].concat());
}

#[test]
fn decode_policy_strict_vs_compatible_for_padded_stored_member() {
    let orig = b"exact payload";
    let mut padded_payload = orig.to_vec();
    padded_payload.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);

    let mut bytes = build_level0_member("padded.bin", b"-lh0-", orig, &padded_payload, 0);
    bytes.push(0x00);

    let strict_archive = Archive::parse(&bytes).unwrap();
    assert_eq!(strict_archive.decode_policy(), DecodePolicy::Strict);
    assert!(matches!(
        strict_archive.extract_by_index(0),
        Err(Error::InvalidStream(_))
    ));

    let compat_archive = strict_archive.with_decode_policy(DecodePolicy::Compatible);
    assert_eq!(compat_archive.extract_by_index(0).unwrap(), orig);
}
