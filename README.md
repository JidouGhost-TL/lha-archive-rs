# lha-archive

Pure-Rust, zero-dependency LHA/LZH archive container parser and decompressor.

## Features

- **Pure Rust & safe**: `#![forbid(unsafe_code)]`, zero external dependencies, `wasm32-unknown-unknown` compatible.
- **Full header coverage**: Parses Level 0, Level 1, Level 2, and Level 3 LHA/LZH archive headers.
- **Extended headers**: Supports common header CRC (`0x00`), filename (`0x01`), directory path (`0x02`), Windows FILETIME timestamps (`0x41`), and Unix timestamps (`0x54`).
- **Decompression methods**:
  - `-lh0-` / `-lz4-` (stored uncompressed)
  - `-lh1-` (dynamic/adaptive Huffman + 4 KiB LZSS sliding window)
  - `-lh4-` (static-block canonical Huffman + 4 KiB LZSS sliding window)
  - `-lh5-` (static-block canonical Huffman + 8 KiB LZSS sliding window)
  - `-lhd-` (directory entry)
- **Integrity & safety**:
  - Header checksum verification (Levels 0 and 1) and header CRC-16 verification (`0x00` common extended header)
  - Payload CRC-16/ARC (reflected polynomial `0xA001`) verification
  - Path sanitization to prevent directory traversal
  - Explicit [`Limits`] bounding maximum member count, per-member decompressed size, and total archive extraction size

## Quick Start

```rust
use lha_archive::{crc16_arc, Archive, Limits, Method};

// Build a minimal Level 0 -lh0- archive in memory
let payload = b"Hello, LHA!";
let crc = crc16_arc(payload);
let name = b"hello.txt";
let mut hdr = Vec::new();
hdr.extend_from_slice(b"-lh0-");
hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
hdr.extend_from_slice(&0u32.to_le_bytes()); // DOS timestamp
hdr.push(0x20); // attribute
hdr.push(0x00); // Level 0
hdr.push(name.len() as u8);
hdr.extend_from_slice(name);
hdr.extend_from_slice(&crc.to_le_bytes());

let sum = hdr.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
let mut archive_bytes = vec![hdr.len() as u8, sum];
archive_bytes.extend_from_slice(&hdr);
archive_bytes.extend_from_slice(payload);
archive_bytes.push(0x00); // end-of-archive marker

let archive = Archive::parse_with_limits(&archive_bytes, Limits::default())?;
assert_eq!(archive.entries().len(), 1);
assert_eq!(archive.entries()[0].path, "hello.txt");
assert_eq!(archive.entries()[0].method, Method::Lh0);

let extracted = archive.extract(&archive.entries()[0])?;
assert_eq!(extracted, payload);
# Ok::<(), lha_archive::Error>(())
```

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
