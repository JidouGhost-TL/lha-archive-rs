# lha-archive

**Inspect and extract legacy Level 0–3 LHA/LZH archives in pure, zero-dependency Rust with bounded memory, streaming extraction, and explicit resource limits.**

Applications handling legacy LHA/LZH archives often need to list contents, retrieve individual files, verify checksums, and bound decompressed output without invoking external utilities or linking native libraries.

`lha-archive` parses archive metadata directly from a byte slice and extracts members either into memory or directly into any `std::io::Write` sink using a fixed 4 KiB / 8 KiB sliding window and incremental CRC-16/ARC verification.

## Installation

Minimum Supported Rust Version (MSRV): **1.75**.

```sh
cargo add lha-archive
```

## Quick Start

### Inspect and stream-extract members

```rust
use lha_archive::{Archive, Decoder, Error, Limits};

fn extract_archive(bytes: &[u8]) -> Result<(), Error> {
    let archive = Archive::parse_with_limits(bytes, Limits::default())?;
    let mut decoder = Decoder::new();

    for (index, entry) in archive.entries().iter().enumerate() {
        println!("{} ({} bytes, {})", entry.path(), entry.original_size, entry.method);

        if !entry.is_dir() {
            // Stream into any `std::io::Write` sink with O(1) history memory
            // and incremental CRC-16/ARC verification.
            let mut sink = Vec::new();
            let written = decoder.extract_to(&archive, index, &mut sink)?;
            println!("  extracted {written} bytes");
        }
    }

    Ok(())
}
```

For one-shot extraction into memory, `Archive::extract_by_index(index)`, `Archive::extract(entry)`, and `Archive::extract_all()` are also available as convenience wrappers.

## Capabilities and Limits

### Supported headers and compression methods

- **Headers**: LHA header Levels 0, 1, 2, and 3, plus selected extended headers: common header CRC (`0x00`), filename (`0x01`), directory path (`0x02`), Windows FILETIME timestamps (`0x41`), and Unix timestamps (`0x54`).
- **Compression methods**:
  - `-lh0-` / `-lz4-`: stored uncompressed
  - `-lh1-`: dynamic/adaptive Huffman + 4 KiB LZSS sliding window
  - `-lh4-`: static-block canonical Huffman + 4 KiB LZSS sliding window
  - `-lh5-`: static-block canonical Huffman + 8 KiB LZSS sliding window
  - `-lhd-`: directory entry

### Bounded streaming extraction & reusable tables

- `Archive::extract_to` and `Decoder::extract_to` stream decompressed bytes directly to any `std::io::Write` sink using a fixed 4 KiB (`-lh1-`, `-lh4-`) or 8 KiB (`-lh5-`) ring window and incremental CRC-16/ARC hashing.
- Multi-block `-lh4-` and `-lh5-` streams reuse Huffman lookup tables in place (zero per-block heap allocations after warmup), and single-symbol (constant) Huffman trees are represented inline with zero heap allocation.
- Reusing a `Decoder` across multiple entries reuses internal Huffman tables and ring windows across the entire archive.
- **Streaming error semantics**: bytes are written to the sink incrementally as they are decompressed, so the sink may already have received partial or unverified output if a mid-stream truncation or final CRC-16 mismatch occurs.

### Resource limits

Configure explicit caps via `Limits`:

| Field | Default | Enforcement scope |
|---|---:|---|
| `max_members` | 10,000 | Enforced during `Archive::parse_with_limits` |
| `max_output_bytes` | 64 MiB | Enforced per entry on every extraction method |
| `max_total_output_bytes` | 256 MiB | Enforced cumulatively across `Archive::extract_all` |

Repeated individual calls to `extract`, `extract_by_index`, or `extract_to` enforce `max_output_bytes` per call and do **not** maintain a cross-call cumulative budget; callers writing a custom extraction loop should track their own aggregate limit if needed.

### Path metadata and normalization

- Each `Entry` preserves the unmodified raw filename bytes (`entry.raw_name()`) and optional raw directory bytes (`entry.raw_dir()`, `entry.raw_path_bytes()`), allowing callers to apply custom character decoding (such as Shift-JIS / CP932) for legacy archives.
- `entry.path()` provides a lexically normalized relative display path: `\` and `0xFF` directory separators are converted to `/`, non-ASCII and control bytes are mapped to `_`, and empty, `.`, and `..` components are removed.
- Lexical normalization is **not** a complete filesystem security boundary. Callers writing extracted files to disk remain responsible for validating destination paths (including OS-reserved names, symlinks, and duplicate or case-colliding names).

### Decoding policies and integrity verification

- **Decoding policy**: `DecodePolicy::Strict` (default) requires exact stored sizes (`compressed_size == original_size`), rejects LZSS matches extending past `original_size`, and rejects `-lh1-` bitstreams that consume bits past EOF. Opt into `Archive::with_decode_policy(DecodePolicy::Compatible)` to tolerate trailing stored padding, clipped final matches, and legacy `-lh1-` EOF zero padding.
- **Integrity checks**: verifies 8-bit header checksums (Levels 0 and 1), common extended header CRC-16 (`0x00`, when present), and payload CRC-16/ARC (`0xA001`, when present).

## Compatibility and Verification

- Pure Rust with `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, and zero external dependencies.
- Verified on native targets and `wasm32-unknown-unknown` with Rust `1.75`+.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
