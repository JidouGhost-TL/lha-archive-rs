//! Pure-Rust, zero-dependency LHA/LZH archive container parser and extractor.
//!
//! Supports:
//! - Header Levels 0, 1, 2, and 3
//! - Extended headers (common header CRC `0x00`, filename `0x01`, directory `0x02`,
//!   Windows FILETIME timestamps `0x41`, Unix timestamp `0x54`)
//! - CRC-16/ARC (`0xA001`) header and payload verification
//! - Compression methods `-lh0-`, `-lz4-`, `-lh1-`, `-lh4-`, `-lh5-`, and `-lhd-`
//! - Explicit resource [`Limits`] (member count, per-member output size, total output size)
//!
//! # Example
//!
//! ```
//! use lha_archive::{crc16_arc, Archive, Limits, Method};
//!
//! let payload = b"Hello, LHA!";
//! let crc = crc16_arc(payload);
//! let name = b"hello.txt";
//! let mut hdr = Vec::new();
//! hdr.extend_from_slice(b"-lh0-");
//! hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
//! hdr.extend_from_slice(&(payload.len() as u32).to_le_bytes());
//! hdr.extend_from_slice(&0u32.to_le_bytes());
//! hdr.push(0x20);
//! hdr.push(0x00); // Level 0
//! hdr.push(name.len() as u8);
//! hdr.extend_from_slice(name);
//! hdr.extend_from_slice(&crc.to_le_bytes());
//!
//! let sum = hdr.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
//! let mut archive_bytes = vec![hdr.len() as u8, sum];
//! archive_bytes.extend_from_slice(&hdr);
//! archive_bytes.extend_from_slice(payload);
//! archive_bytes.push(0x00);
//!
//! let archive = Archive::parse_with_limits(&archive_bytes, Limits::default())?;
//! assert_eq!(archive.entries().len(), 1);
//! assert_eq!(archive.entries()[0].method, Method::Lh0);
//! assert_eq!(archive.extract(&archive.entries()[0])?, payload);
//! # Ok::<(), lha_archive::Error>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod crc16;
mod header;
mod lh1;
mod lh5;

use std::fmt;

pub use crc16::{crc16_arc, Crc16Hasher};
pub use header::sanitize_entry_path;
pub use lh1::decompress_lh1;
pub use lh5::{decompress_lh4, decompress_lh5};

/// Resource limits enforced during archive parsing and extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Maximum number of entries allowed in a single archive.
    pub max_members: usize,
    /// Maximum uncompressed size allowed for any single entry (in bytes).
    pub max_output_bytes: usize,
    /// Maximum cumulative uncompressed size allowed across `extract_all` (in bytes).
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Sanitized relative path (using `/` separators).
    pub path: String,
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
}

/// Parsed view over an LHA/LZH archive byte slice.
#[derive(Debug, Clone)]
pub struct Archive<'a> {
    data: &'a [u8],
    entries: Vec<Entry>,
    limits: Limits,
}

impl<'a> Archive<'a> {
    /// Parse an LHA/LZH archive using [`Limits::default()`].
    pub fn parse(data: &'a [u8]) -> Result<Self, Error> {
        Self::parse_with_limits(data, Limits::default())
    }

    /// Parse an LHA/LZH archive enforcing the supplied [`Limits`].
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
        })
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

    /// Decompress and CRC-verify a single archive entry, respecting `self.limits().max_output_bytes`.
    pub fn extract(&self, entry: &Entry) -> Result<Vec<u8>, Error> {
        self.extract_with_max_output(entry, self.limits.max_output_bytes)
    }

    /// Decompress and CRC-verify a single archive entry with an explicit per-entry output limit.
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

        let compressed = self.compressed_payload(entry)?;

        let output = match entry.method {
            Method::Lhd => {
                if orig_len != 0 {
                    return Err(Error::InvalidHeader(
                        "-lhd- directory entry has non-zero original_size".to_string(),
                    ));
                }
                Vec::new()
            }
            Method::Lh0 | Method::Lz4 => {
                if compressed.len() < orig_len {
                    return Err(Error::Truncated);
                }
                compressed[..orig_len].to_vec()
            }
            Method::Lh1 => decompress_lh1(compressed, orig_len, max_output_bytes)?,
            Method::Lh4 => decompress_lh4(compressed, orig_len, max_output_bytes)?,
            Method::Lh5 => decompress_lh5(compressed, orig_len, max_output_bytes)?,
            other => return Err(Error::UnsupportedMethod(other)),
        };

        if let Some(expected_crc) = entry.crc16 {
            let actual_crc = crc16_arc(&output);
            if actual_crc != expected_crc {
                return Err(Error::CrcMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
        }

        Ok(output)
    }

    /// Extract all non-directory entries in archive order, enforcing both
    /// `max_output_bytes` per entry and `max_total_output_bytes` cumulatively.
    pub fn extract_all(&self) -> Result<Vec<(String, Vec<u8>)>, Error> {
        let mut results = Vec::with_capacity(self.entries.len());
        let mut total_bytes = 0usize;

        for entry in &self.entries {
            if entry.is_dir() {
                continue;
            }
            let orig_len = entry.original_size as usize;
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
            let bytes = self.extract(entry)?;
            total_bytes = next_total;
            results.push((entry.path.clone(), bytes));
        }

        Ok(results)
    }
}
