//! Inspect and extract legacy Level 0–3 LHA/LZH archives in pure, zero-dependency
//! Rust with bounded memory, streaming extraction, and explicit resource limits.
//!
//! # Capabilities
//!
//! - **Header Levels 0–3**: Parses Level 0, 1, 2, and 3 headers plus selected extended
//!   headers (common header CRC `0x00`, filename `0x01`, directory `0x02`, Windows
//!   FILETIME timestamps `0x41`, and Unix timestamp `0x54`).
//! - **Decompression methods**: `-lh0-`, `-lz4-`, `-lh1-`, `-lh4-`, `-lh5-`, and `-lhd-`.
//! - **Bounded streaming extraction**: [`Archive::extract_to`] and [`Decoder::extract_to`]
//!   stream decompressed bytes directly into any [`std::io::Write`] sink using a fixed
//!   4 KiB / 8 KiB ring window and incremental CRC-16/ARC verification.
//! - **Reusable decompression tables**: Multi-block `-lh4-`/`-lh5-` streams reuse
//!   Huffman lookup tables in place (zero per-block heap allocations after warmup) and
//!   represent constant-symbol trees inline with zero allocation.
//! - **Explicit resource limits**: [`Limits`] bounds member count (`max_members`),
//!   per-member output size (`max_output_bytes`), and cumulative bulk extraction size
//!   (`max_total_output_bytes`, enforced by [`Archive::extract_all`]).
//! - **Raw & normalized path metadata**: [`Entry`] preserves raw filename and directory
//!   bytes ([`Entry::raw_name`], [`Entry::raw_dir`]) alongside a lexically normalized
//!   relative display path ([`Entry::path`]).
//!
//! # Example
//!
//! ```
//! use lha_archive::{Archive, Error, Limits};
//!
//! fn inspect_and_stream(bytes: &[u8]) -> Result<(), Error> {
//!     let archive = Archive::parse_with_limits(bytes, Limits::default())?;
//!
//!     for (idx, entry) in archive.entries().iter().enumerate() {
//!         if !entry.is_dir() {
//!             let mut out = Vec::new();
//!             let written = archive.extract_to(idx, &mut out)?;
//!             assert_eq!(written, out.len() as u64);
//!         }
//!     }
//!     Ok(())
//! }
//! # let _ = inspect_and_stream;
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod crc16;
mod header;
mod lh1;
mod lh5;
mod window;

use std::fmt;
use std::io::{self, Write};

pub use crc16::{crc16_arc, Crc16Hasher};
pub use header::sanitize_entry_path;
pub use lh1::decompress_lh1;
pub use lh5::{decompress_lh4, decompress_lh5};

/// Resource limits enforced during archive parsing and extraction.
///
/// # Scope of each limit
///
/// - `max_members` is enforced during [`Archive::parse_with_limits`].
/// - `max_output_bytes` is enforced on every single-member extraction call
///   ([`Archive::extract`], [`Archive::extract_to`], [`Archive::extract_entry_to`],
///   and [`Decoder::extract_to`]).
/// - `max_total_output_bytes` is enforced cumulatively by [`Archive::extract_all`].
///   Repeated individual calls to [`Archive::extract`] or [`Archive::extract_to`]
///   do **not** track a cross-call cumulative budget; callers writing a custom
///   extraction loop should enforce their own aggregate cap if needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum number of entries allowed in a single archive (default: `10_000`).
    pub max_members: usize,
    /// Maximum uncompressed size allowed for any single entry in bytes (default: 64 MiB).
    pub max_output_bytes: usize,
    /// Maximum cumulative uncompressed size allowed across [`Archive::extract_all`] in bytes (default: 256 MiB).
    pub max_total_output_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_members: 10_000,
            max_output_bytes: 64 * 1024 * 1024,
            max_total_output_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Controls strictness when decoding compressed and stored LHA streams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DecodePolicy {
    /// Strict validation (default):
    /// - Stored members (`-lh0-` / `-lz4-`) must have `compressed_size == original_size`.
    /// - `-lh1-`, `-lh4-`, and `-lh5-` matches must not extend past `original_size`.
    /// - `-lh1-` bitstreams must not consume bits past the end of the compressed payload.
    #[default]
    Strict,
    /// Historical compatibility mode:
    /// - Stored members may have trailing padding (`compressed_size >= original_size`).
    /// - Final LZSS matches that extend past `original_size` are clipped to `original_size`.
    /// - `-lh1-` bitstreams may consume up to 8 synthetic zero bytes past EOF.
    Compatible,
}

/// Errors returned while parsing or extracting LHA/LZH archives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Input slice is empty or too short to contain an archive header.
    TooShort,
    /// Archive header or compressed payload is truncated.
    Truncated,
    /// Archive header failed structural validation.
    InvalidHeader(String),
    /// Level 0 or Level 1 8-bit header checksum mismatch.
    HeaderChecksumMismatch {
        /// Checksum stored in the header.
        expected: u8,
        /// Checksum computed from the header bytes.
        actual: u8,
    },
    /// Extended common header (`0x00`) CRC-16 mismatch.
    HeaderCrcMismatch {
        /// CRC-16 stored in the common extended header.
        expected: u16,
        /// CRC-16 computed over the header bytes.
        actual: u16,
    },
    /// Decompressed payload CRC-16/ARC mismatch.
    CrcMismatch {
        /// CRC-16 stored in the entry header.
        expected: u16,
        /// CRC-16 computed over the decompressed payload.
        actual: u16,
    },
    /// Entry uses a compression method that is not supported for extraction.
    UnsupportedMethod(Method),
    /// Compressed bitstream is structurally invalid.
    InvalidStream(String),
    /// A configured [`Limits`] bound was exceeded.
    LimitExceeded {
        /// Name of the exceeded limit field.
        limit: &'static str,
        /// Requested or observed value.
        actual: usize,
        /// Configured maximum value.
        max: usize,
    },
    /// Entry index is out of bounds for the archive.
    EntryOutOfBounds {
        /// Requested entry index.
        index: usize,
        /// Total number of entries in the archive.
        len: usize,
    },
    /// The output sink returned an I/O error during streaming extraction.
    Io {
        /// The underlying [`io::ErrorKind`].
        kind: io::ErrorKind,
        /// Human-readable error message from the sink.
        message: String,
    },
}

impl Error {
    pub(crate) fn from_io(err: io::Error) -> Self {
        Self::Io {
            kind: err.kind(),
            message: err.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => write!(f, "input too short for LHA archive header"),
            Self::Truncated => write!(f, "LHA archive or compressed stream is truncated"),
            Self::InvalidHeader(msg) => write!(f, "invalid LHA header: {msg}"),
            Self::HeaderChecksumMismatch { expected, actual } => write!(
                f,
                "LHA header checksum mismatch: expected 0x{expected:02X}, got 0x{actual:02X}"
            ),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "LHA header CRC-16 mismatch: expected 0x{expected:04X}, got 0x{actual:04X}"
            ),
            Self::CrcMismatch { expected, actual } => write!(
                f,
                "LHA payload CRC-16 mismatch: expected 0x{expected:04X}, got 0x{actual:04X}"
            ),
            Self::UnsupportedMethod(m) => write!(f, "unsupported LHA compression method: {m}"),
            Self::InvalidStream(msg) => write!(f, "invalid LHA compressed stream: {msg}"),
            Self::LimitExceeded { limit, actual, max } => {
                write!(f, "LHA limit `{limit}` exceeded: {actual} > {max}")
            }
            Self::EntryOutOfBounds { index, len } => {
                write!(
                    f,
                    "LHA entry index {index} out of bounds (archive has {len} entries)"
                )
            }
            Self::Io { message, .. } => write!(f, "LHA extraction sink I/O error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// LHA/LZH 5-byte compression method identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Method {
    /// `-lh0-`: Stored uncompressed.
    Lh0,
    /// `-lh1-`: Dynamic Huffman + 4 KiB LZSS sliding window.
    Lh1,
    /// `-lh4-`: Static canonical Huffman + 4 KiB LZSS sliding window.
    Lh4,
    /// `-lh5-`: Static canonical Huffman + 8 KiB LZSS sliding window.
    Lh5,
    /// `-lz4-`: Stored uncompressed (LZSS stored variant).
    Lz4,
    /// `-lhd-`: Directory entry (zero-byte payload).
    Lhd,
    /// Unrecognized 5-byte ASCII method tag.
    Unknown([u8; 5]),
}

impl Method {
    /// Construct a [`Method`] from its 5-byte ASCII signature.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 5]) -> Self {
        match &bytes {
            b"-lh0-" => Self::Lh0,
            b"-lh1-" => Self::Lh1,
            b"-lh4-" => Self::Lh4,
            b"-lh5-" => Self::Lh5,
            b"-lz4-" => Self::Lz4,
            b"-lhd-" => Self::Lhd,
            _ => Self::Unknown(bytes),
        }
    }

    /// Return the 5-byte ASCII method signature.
    #[must_use]
    pub const fn as_bytes(self) -> [u8; 5] {
        match self {
            Self::Lh0 => *b"-lh0-",
            Self::Lh1 => *b"-lh1-",
            Self::Lh4 => *b"-lh4-",
            Self::Lh5 => *b"-lh5-",
            Self::Lz4 => *b"-lz4-",
            Self::Lhd => *b"-lhd-",
            Self::Unknown(b) => b,
        }
    }
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bytes = self.as_bytes();
        let s = std::str::from_utf8(&bytes).unwrap_or("?????");
        f.write_str(s)
    }
}

/// Timestamps parsed from base and extended LHA headers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Timestamp {
    /// Packed MS-DOS date/time from Level 0/1 base header (low 16 bits = time, high 16 bits = date).
    pub dos: Option<u32>,
    /// Unix timestamp (seconds since 1970-01-01 UTC) from Level 2/3 base header or `0x54` extended header.
    pub unix: Option<u32>,
    /// Windows FILETIME creation timestamp from `0x41` extended header (100-ns intervals since 1601-01-01).
    pub windows_created: Option<u64>,
    /// Windows FILETIME modification timestamp from `0x41` extended header.
    pub windows_modified: Option<u64>,
    /// Windows FILETIME access timestamp from `0x41` extended header.
    pub windows_accessed: Option<u64>,
}

/// Metadata for a single member inside an LHA/LZH archive.
///
/// Both the lexically normalized ASCII display path (`path`) and the unmodified raw
/// header bytes (`raw_name`, `raw_dir`) are retained so callers working with legacy
/// Shift-JIS / CP932 or other non-UTF-8 archives can decode names with their own
/// character-encoding policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Lexically normalized relative display path (using `/` separators, with non-ASCII
    /// and control bytes mapped to `_` and empty / `.` / `..` components stripped).
    ///
    /// Callers writing extracted files to disk remain responsible for validating
    /// destination paths against OS-specific rules and collisions.
    pub path: String,
    /// Unmodified raw filename bytes from the base header or `0x01` extended header.
    pub raw_name: Vec<u8>,
    /// Unmodified raw directory bytes from the `0x02` extended header, if present.
    ///
    /// Note that LHA `0x02` extended headers conventionally use `0xFF` as a directory separator.
    pub raw_dir: Option<Vec<u8>>,
    /// Compression method identifier.
    pub method: Method,
    /// LHA header level (`0`, `1`, `2`, or `3`).
    pub header_level: u8,
    /// Compressed payload length in bytes.
    pub compressed_size: u32,
    /// Uncompressed payload length in bytes.
    pub original_size: u32,
    /// Optional CRC-16/ARC of the uncompressed payload.
    pub crc16: Option<u16>,
    /// Optional OS identifier byte (present in Levels 1, 2, and 3).
    pub os_id: Option<u8>,
    /// Timestamps extracted from base and extended headers.
    pub timestamp: Timestamp,
    /// Byte offset of the compressed payload within the archive slice.
    pub data_offset: usize,
}

impl Entry {
    /// Returns `true` if this entry represents a directory (`-lhd-`).
    #[must_use]
    pub const fn is_dir(&self) -> bool {
        matches!(self.method, Method::Lhd)
    }

    /// Return the lexically normalized relative display path.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Return the unmodified raw filename bytes from the archive header.
    #[must_use]
    pub fn raw_name(&self) -> &[u8] {
        &self.raw_name
    }

    /// Return the unmodified raw directory bytes from the `0x02` extended header, if present.
    #[must_use]
    pub fn raw_dir(&self) -> Option<&[u8]> {
        self.raw_dir.as_deref()
    }

    /// Return the combined raw directory and filename bytes, joined by `/` when
    /// a non-empty `raw_dir` is present (with `0xFF` separators left intact for
    /// caller-controlled decoding).
    #[must_use]
    pub fn raw_path_bytes(&self) -> Vec<u8> {
        match &self.raw_dir {
            Some(dir) if !dir.is_empty() => {
                let mut combined = Vec::with_capacity(dir.len() + 1 + self.raw_name.len());
                combined.extend_from_slice(dir);
                if !dir.ends_with(b"/") && !dir.ends_with(&[0xFF]) {
                    combined.push(b'/');
                }
                combined.extend_from_slice(&self.raw_name);
                combined
            }
            _ => self.raw_name.clone(),
        }
    }
}

/// Reusable decompression workspace for extracting multiple entries without
/// reallocating internal Huffman tables or LZSS ring windows.
pub struct Decoder {
    lh1: lh1::Lh1Workspace,
    lh5: lh5::Lh5Workspace,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder").finish_non_exhaustive()
    }
}

impl Decoder {
    /// Create a new reusable [`Decoder`] workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            lh1: lh1::Lh1Workspace::new(),
            lh5: lh5::Lh5Workspace::new(),
        }
    }

    /// Stream-decompress and CRC-verify the archive entry at `index` into `sink`,
    /// reusing this decoder's internal Huffman tables and sliding window.
    ///
    /// Returns the number of uncompressed bytes written to `sink`.
    ///
    /// **Note on streaming errors:** Bytes are written to `sink` incrementally as they
    /// are decompressed. If a mid-stream truncation or final CRC-16 mismatch occurs,
    /// `sink` may already have received partial or unverified output.
    pub fn extract_to<W: Write>(
        &mut self,
        archive: &Archive<'_>,
        index: usize,
        sink: &mut W,
    ) -> Result<u64, Error> {
        let entry = archive.entries.get(index).ok_or(Error::EntryOutOfBounds {
            index,
            len: archive.entries.len(),
        })?;
        self.extract_entry_to(archive, entry, sink)
    }

    /// Stream-decompress and CRC-verify `entry` from `archive` into `sink`,
    /// respecting `archive.limits().max_output_bytes`.
    pub fn extract_entry_to<W: Write>(
        &mut self,
        archive: &Archive<'_>,
        entry: &Entry,
        sink: &mut W,
    ) -> Result<u64, Error> {
        self.extract_entry_to_with_max_output(archive, entry, archive.limits.max_output_bytes, sink)
    }

    /// Stream-decompress and CRC-verify `entry` from `archive` into `sink` with an
    /// explicit per-entry output byte limit.
    pub fn extract_entry_to_with_max_output<W: Write>(
        &mut self,
        archive: &Archive<'_>,
        entry: &Entry,
        max_output_bytes: usize,
        sink: &mut W,
    ) -> Result<u64, Error> {
        let orig_len = entry.original_size as usize;
        if orig_len > max_output_bytes {
            return Err(Error::LimitExceeded {
                limit: "max_output_bytes",
                actual: orig_len,
                max: max_output_bytes,
            });
        }

        let compressed = archive.compressed_payload(entry)?;
        let mut crc = Crc16Hasher::new();

        let written = match entry.method {
            Method::Lhd => {
                if orig_len != 0 {
                    return Err(Error::InvalidHeader(
                        "-lhd- directory entry has non-zero original_size".to_string(),
                    ));
                }
                0u64
            }
            Method::Lh0 | Method::Lz4 => {
                if compressed.len() < orig_len {
                    return Err(Error::Truncated);
                }
                if archive.decode_policy == DecodePolicy::Strict && compressed.len() > orig_len {
                    return Err(Error::InvalidStream(
                        "stored member compressed_size exceeds declared original_size".to_string(),
                    ));
                }
                let slice = &compressed[..orig_len];
                crc.update(slice);
                sink.write_all(slice).map_err(Error::from_io)?;
                orig_len as u64
            }
            Method::Lh1 => self.lh1.decompress_to(
                compressed,
                orig_len,
                max_output_bytes,
                archive.decode_policy,
                sink,
                &mut crc,
            )?,
            Method::Lh4 => self.lh5.decompress_lh4_to(
                compressed,
                orig_len,
                max_output_bytes,
                archive.decode_policy,
                sink,
                &mut crc,
            )?,
            Method::Lh5 => self.lh5.decompress_lh5_to(
                compressed,
                orig_len,
                max_output_bytes,
                archive.decode_policy,
                sink,
                &mut crc,
            )?,
            other => return Err(Error::UnsupportedMethod(other)),
        };

        if let Some(expected_crc) = entry.crc16 {
            let actual_crc = crc.finalize();
            if actual_crc != expected_crc {
                return Err(Error::CrcMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
        }

        Ok(written)
    }
}

/// Parsed view over an LHA/LZH archive byte slice.
#[derive(Debug, Clone)]
pub struct Archive<'a> {
    data: &'a [u8],
    entries: Vec<Entry>,
    limits: Limits,
    decode_policy: DecodePolicy,
}

impl<'a> Archive<'a> {
    /// Parse an LHA/LZH archive using [`Limits::default()`] and [`DecodePolicy::Strict`].
    pub fn parse(data: &'a [u8]) -> Result<Self, Error> {
        Self::parse_with_limits(data, Limits::default())
    }

    /// Parse an LHA/LZH archive enforcing the supplied [`Limits`] and [`DecodePolicy::Strict`].
    pub fn parse_with_limits(data: &'a [u8], limits: Limits) -> Result<Self, Error> {
        if data.is_empty() {
            return Err(Error::TooShort);
        }

        let mut entries = Vec::new();
        let mut pos = 0usize;

        while pos < data.len() {
            if header::is_end_of_archive(data, pos) {
                break;
            }
            if pos + 22 > data.len() {
                if entries.is_empty() {
                    return Err(Error::TooShort);
                }
                return Err(Error::Truncated);
            }

            if entries.len() >= limits.max_members {
                return Err(Error::LimitExceeded {
                    limit: "max_members",
                    actual: entries.len() + 1,
                    max: limits.max_members,
                });
            }

            let (entry, next_pos) = header::parse_entry(data, pos)?;
            entries.push(entry);
            pos = next_pos;
        }

        if entries.is_empty() {
            return Err(Error::InvalidHeader(
                "archive contains no LHA entries".to_string(),
            ));
        }

        Ok(Self {
            data,
            entries,
            limits,
            decode_policy: DecodePolicy::Strict,
        })
    }

    /// Set the [`DecodePolicy`] used when extracting members from this archive.
    #[must_use]
    pub const fn with_decode_policy(mut self, policy: DecodePolicy) -> Self {
        self.decode_policy = policy;
        self
    }

    /// Return the active [`DecodePolicy`] for this archive.
    #[must_use]
    pub const fn decode_policy(&self) -> DecodePolicy {
        self.decode_policy
    }

    /// Return the parsed archive entries in archive order.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Return the [`Limits`] configured for this archive.
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Return the raw compressed payload bytes for `entry`.
    pub fn compressed_payload(&self, entry: &Entry) -> Result<&'a [u8], Error> {
        let start = entry.data_offset;
        let end = start
            .checked_add(entry.compressed_size as usize)
            .ok_or(Error::Truncated)?;
        self.data.get(start..end).ok_or(Error::Truncated)
    }

    /// Stream-decompress and CRC-verify the entry at `index` into `sink` using
    /// bounded O(1) history memory and incremental CRC-16/ARC verification.
    ///
    /// Enforces `self.limits().max_output_bytes`. Returns the number of uncompressed
    /// bytes written to `sink`.
    ///
    /// **Note on streaming errors:** Bytes are written to `sink` incrementally as they
    /// are decompressed, so `sink` may already have received partial or unverified output
    /// if an error (such as [`Error::CrcMismatch`]) is returned.
    pub fn extract_to<W: Write>(&self, index: usize, sink: &mut W) -> Result<u64, Error> {
        let mut decoder = Decoder::new();
        decoder.extract_to(self, index, sink)
    }

    /// Stream-decompress and CRC-verify `entry` into `sink` using bounded O(1) history
    /// memory and incremental CRC-16/ARC verification.
    ///
    /// Enforces `self.limits().max_output_bytes`. Returns the number of uncompressed
    /// bytes written to `sink`.
    pub fn extract_entry_to<W: Write>(&self, entry: &Entry, sink: &mut W) -> Result<u64, Error> {
        let mut decoder = Decoder::new();
        decoder.extract_entry_to(self, entry, sink)
    }

    /// Stream-decompress and CRC-verify `entry` into `sink` with an explicit per-entry
    /// output limit.
    pub fn extract_entry_to_with_max_output<W: Write>(
        &self,
        entry: &Entry,
        max_output_bytes: usize,
        sink: &mut W,
    ) -> Result<u64, Error> {
        let mut decoder = Decoder::new();
        decoder.extract_entry_to_with_max_output(self, entry, max_output_bytes, sink)
    }

    /// Decompress and CRC-verify a single archive entry into a `Vec<u8>`,
    /// respecting `self.limits().max_output_bytes`.
    pub fn extract(&self, entry: &Entry) -> Result<Vec<u8>, Error> {
        self.extract_with_max_output(entry, self.limits.max_output_bytes)
    }

    /// Decompress and CRC-verify the entry at `index` into a `Vec<u8>`,
    /// respecting `self.limits().max_output_bytes`.
    pub fn extract_by_index(&self, index: usize) -> Result<Vec<u8>, Error> {
        let entry = self.entries.get(index).ok_or(Error::EntryOutOfBounds {
            index,
            len: self.entries.len(),
        })?;
        self.extract(entry)
    }

    /// Decompress and CRC-verify a single archive entry into a `Vec<u8>` with an
    /// explicit per-entry output limit.
    pub fn extract_with_max_output(
        &self,
        entry: &Entry,
        max_output_bytes: usize,
    ) -> Result<Vec<u8>, Error> {
        let orig_len = entry.original_size as usize;
        if orig_len > max_output_bytes {
            return Err(Error::LimitExceeded {
                limit: "max_output_bytes",
                actual: orig_len,
                max: max_output_bytes,
            });
        }
        let mut out = Vec::with_capacity(orig_len.min(1024 * 1024));
        self.extract_entry_to_with_max_output(entry, max_output_bytes, &mut out)?;
        Ok(out)
    }

    /// Extract all non-directory entries in archive order, enforcing both
    /// `max_output_bytes` per entry and `max_total_output_bytes` cumulatively.
    ///
    /// Reuses a single internal [`Decoder`] workspace across all extracted entries.
    pub fn extract_all(&self) -> Result<Vec<(String, Vec<u8>)>, Error> {
        let mut results = Vec::with_capacity(self.entries.len());
        let mut total_bytes = 0usize;
        let mut decoder = Decoder::new();

        for entry in &self.entries {
            if entry.is_dir() {
                continue;
            }
            let orig_len = entry.original_size as usize;
            if orig_len > self.limits.max_output_bytes {
                return Err(Error::LimitExceeded {
                    limit: "max_output_bytes",
                    actual: orig_len,
                    max: self.limits.max_output_bytes,
                });
            }
            let next_total = total_bytes
                .checked_add(orig_len)
                .ok_or(Error::LimitExceeded {
                    limit: "max_total_output_bytes",
                    actual: usize::MAX,
                    max: self.limits.max_total_output_bytes,
                })?;
            if next_total > self.limits.max_total_output_bytes {
                return Err(Error::LimitExceeded {
                    limit: "max_total_output_bytes",
                    actual: next_total,
                    max: self.limits.max_total_output_bytes,
                });
            }
            let mut bytes = Vec::with_capacity(orig_len.min(1024 * 1024));
            decoder.extract_entry_to(self, entry, &mut bytes)?;
            total_bytes = next_total;
            results.push((entry.path.clone(), bytes));
        }

        Ok(results)
    }
}
