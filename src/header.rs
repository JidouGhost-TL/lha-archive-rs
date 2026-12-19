//! LHA/LZH header parsing for Levels 0, 1, 2, and 3, including extended headers.

use crate::crc16::Crc16Hasher;
use crate::{Entry, Error, Method, Timestamp};

fn read_u16_le(data: &[u8], offset: usize) -> Result<u16, Error> {
    let bytes: [u8; 2] = data
        .get(offset..offset + 2)
        .ok_or(Error::Truncated)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(data: &[u8], offset: usize) -> Result<u32, Error> {
    let bytes: [u8; 4] = data
        .get(offset..offset + 4)
        .ok_or(Error::Truncated)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(data: &[u8], offset: usize) -> Result<u64, Error> {
    let bytes: [u8; 8] = data
        .get(offset..offset + 8)
        .ok_or(Error::Truncated)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    Ok(u64::from_le_bytes(bytes))
}

fn parse_method(raw: &[u8]) -> Result<Method, Error> {
    if raw.len() != 5 || raw[0] != b'-' || raw[4] != b'-' || !raw.is_ascii() {
        return Err(Error::InvalidHeader(
            "invalid 5-byte LHA method signature".to_string(),
        ));
    }
    let bytes: [u8; 5] = [raw[0], raw[1], raw[2], raw[3], raw[4]];
    Ok(Method::from_bytes(bytes))
}

fn decode_path_bytes(raw: &[u8]) -> String {
    raw.iter()
        .map(|&b| {
            if b == b'\\' || b == 0xFF {
                '/'
            } else if (0x20..=0x7E).contains(&b) {
                b as char
            } else {
                '_'
            }
        })
        .collect()
}

/// Normalize an archive entry path into a relative, `/`-separated display path.
///
/// Backslashes (`\`) are converted to `/`, and empty, `.`, and `..` path components
/// are removed.
///
/// **Note:** This performs lexical path normalization only and does not constitute a
/// complete filesystem security boundary. Callers writing extracted files to disk remain
/// responsible for validating destination paths (for example, OS-reserved names, symlinks,
/// duplicate or case-colliding names, and character-encoding conversion via
/// [`Entry::raw_name`] / [`Entry::raw_dir`]).
///
/// # Example
///
/// ```
/// assert_eq!(lha_archive::sanitize_entry_path("/../sub\\dir/./file.txt"), "sub/dir/file.txt");
/// ```
#[must_use]
pub fn sanitize_entry_path(path: &str) -> String {
    let normalized = path.replace('\\', "/");
    let parts: Vec<&str> = normalized
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != "." && *seg != "..")
        .collect();
    parts.join("/")
}

fn combine_dir_and_name(dir: Option<&[u8]>, name: &[u8]) -> String {
    let decoded_name = decode_path_bytes(name);
    let full = match dir {
        Some(d) if !d.is_empty() => {
            let decoded_dir = decode_path_bytes(d);
            format!("{}/{}", decoded_dir.trim_end_matches('/'), decoded_name)
        }
        _ => decoded_name,
    };
    sanitize_entry_path(&full)
}

#[derive(Default)]
struct ExtendedFields {
    raw_filename: Option<Vec<u8>>,
    raw_directory: Option<Vec<u8>>,
    unix_mtime: Option<u32>,
    windows_created: Option<u64>,
    windows_modified: Option<u64>,
    windows_accessed: Option<u64>,
    header_crc: Option<(u16, usize)>,
}

fn apply_extended_header(
    ext_type: u8,
    payload: &[u8],
    payload_offset: usize,
    fields: &mut ExtendedFields,
) -> Result<(), Error> {
    match ext_type {
        // Common header: first 2 bytes are header CRC-16 (computed with those 2 bytes zeroed).
        0x00 if payload.len() >= 2 => {
            let expected = u16::from_le_bytes([payload[0], payload[1]]);
            fields.header_crc = Some((expected, payload_offset));
        }
        // Filename (preserve raw bytes for caller-controlled encoding)
        0x01 => {
            fields.raw_filename = Some(payload.to_vec());
        }
        // Directory name (preserve raw bytes for caller-controlled encoding)
        0x02 => {
            fields.raw_directory = Some(payload.to_vec());
        }
        // Windows FILETIME timestamps (creation, last modification, last access)
        0x41 if payload.len() >= 24 => {
            fields.windows_created = Some(read_u64_le(payload, 0)?);
            fields.windows_modified = Some(read_u64_le(payload, 8)?);
            fields.windows_accessed = Some(read_u64_le(payload, 16)?);
        }
        // Unix last-modified timestamp (seconds since 1970-01-01 UTC)
        0x54 if payload.len() >= 4 => {
            fields.unix_mtime = Some(read_u32_le(payload, 0)?);
        }
        // Other extended headers (permissions, uid/gid, comments, etc.) are safely skipped.
        _ => {}
    }
    Ok(())
}

fn verify_header_crc(
    data: &[u8],
    header_start: usize,
    header_end: usize,
    header_crc: Option<(u16, usize)>,
) -> Result<(), Error> {
    if let Some((expected, crc_offset)) = header_crc {
        if crc_offset < header_start || crc_offset + 2 > header_end {
            return Err(Error::InvalidHeader(
                "common extended header CRC offset out of bounds".to_string(),
            ));
        }
        let mut hasher = Crc16Hasher::new();
        hasher.update(&data[header_start..crc_offset]);
        hasher.update(&[0u8, 0u8]);
        hasher.update(&data[crc_offset + 2..header_end]);
        let actual = hasher.finalize();
        if actual != expected {
            return Err(Error::HeaderCrcMismatch { expected, actual });
        }
    }
    Ok(())
}

/// Returns `true` if `data[pos..]` begins with an end-of-archive marker rather than a header.
pub(crate) fn is_end_of_archive(data: &[u8], pos: usize) -> bool {
    if pos >= data.len() {
        return true;
    }
    if data[pos] != 0 {
        return false;
    }
    // Single trailing 0x00 or double 0x00 0x00 is always end-of-archive.
    if pos + 1 >= data.len() || data[pos + 1] == 0 {
        return true;
    }
    // A Level 2 header whose total_header_size is a non-zero multiple of 256 has data[pos] == 0
    // and data[pos + 1] != 0, with level == 2 at offset 20 and `-xxx-` at 2..7.
    if pos + 26 <= data.len()
        && data[pos + 20] == 2
        && data[pos + 2] == b'-'
        && data[pos + 6] == b'-'
    {
        return false;
    }
    true
}

pub(crate) fn parse_entry(data: &[u8], pos: usize) -> Result<(Entry, usize), Error> {
    if pos + 22 > data.len() {
        return Err(Error::Truncated);
    }
    let level = data[pos + 20];
    match level {
        0 => parse_level0(data, pos),
        1 => parse_level1(data, pos),
        2 => parse_level2(data, pos),
        3 => parse_level3(data, pos),
        other => Err(Error::InvalidHeader(format!(
            "unsupported LHA header level {other}"
        ))),
    }
}

fn parse_level0(data: &[u8], pos: usize) -> Result<(Entry, usize), Error> {
    let header_size = usize::from(data[pos]);
    let expected_sum = data[pos + 1];
    if header_size < 21 {
        return Err(Error::InvalidHeader(
            "Level 0 header_size smaller than 21 bytes".to_string(),
        ));
    }
    let header_end = pos.checked_add(2 + header_size).ok_or(Error::Truncated)?;
    if header_end > data.len() {
        return Err(Error::Truncated);
    }

    let actual_sum = data[pos + 2..header_end]
        .iter()
        .fold(0u8, |acc, &b| acc.wrapping_add(b));
    if actual_sum != expected_sum {
        return Err(Error::HeaderChecksumMismatch {
            expected: expected_sum,
            actual: actual_sum,
        });
    }

    let method = parse_method(&data[pos + 2..pos + 7])?;
    let compressed_size = read_u32_le(data, pos + 7)?;
    let original_size = read_u32_le(data, pos + 11)?;
    let dos_timestamp = read_u32_le(data, pos + 15)?;

    let name_len = usize::from(data[pos + 21]);
    let name_end = pos + 22 + name_len;
    if name_end > header_end {
        return Err(Error::InvalidHeader(
            "Level 0 filename exceeds header_size".to_string(),
        ));
    }
    let raw_name = data[pos + 22..name_end].to_vec();
    let decoded_name = decode_path_bytes(&raw_name);
    let crc16 = if name_end + 2 <= header_end {
        Some(read_u16_le(data, name_end)?)
    } else {
        None
    };

    let data_offset = header_end;
    let next_pos = data_offset
        .checked_add(compressed_size as usize)
        .ok_or(Error::Truncated)?;
    if next_pos > data.len() {
        return Err(Error::Truncated);
    }

    Ok((
        Entry {
            path: sanitize_entry_path(&decoded_name),
            raw_name,
            raw_dir: None,
            method,
            header_level: 0,
            compressed_size,
            original_size,
            crc16,
            os_id: None,
            timestamp: Timestamp {
                dos: Some(dos_timestamp),
                unix: None,
                windows_created: None,
                windows_modified: None,
                windows_accessed: None,
            },
            data_offset,
        },
        next_pos,
    ))
}

fn parse_level1(data: &[u8], pos: usize) -> Result<(Entry, usize), Error> {
    let base_size = usize::from(data[pos]);
    let expected_sum = data[pos + 1];
    if base_size < 25 {
        return Err(Error::InvalidHeader(
            "Level 1 base_header_size smaller than 25 bytes".to_string(),
        ));
    }
    let base_end = pos.checked_add(2 + base_size).ok_or(Error::Truncated)?;
    if base_end > data.len() {
        return Err(Error::Truncated);
    }

    let actual_sum = data[pos + 2..base_end]
        .iter()
        .fold(0u8, |acc, &b| acc.wrapping_add(b));
    if actual_sum != expected_sum {
        return Err(Error::HeaderChecksumMismatch {
            expected: expected_sum,
            actual: actual_sum,
        });
    }

    let method = parse_method(&data[pos + 2..pos + 7])?;
    let skip_size = read_u32_le(data, pos + 7)?;
    let original_size = read_u32_le(data, pos + 11)?;
    let dos_timestamp = read_u32_le(data, pos + 15)?;

    let name_len = usize::from(data[pos + 21]);
    let name_end = pos + 22 + name_len;
    if name_end + 5 > base_end {
        return Err(Error::InvalidHeader(
            "Level 1 filename/CRC/OS/ext_size exceeds base header".to_string(),
        ));
    }
    let base_raw_name = data[pos + 22..name_end].to_vec();
    let crc16 = read_u16_le(data, name_end)?;
    let os_id = data[name_end + 2];
    let mut next_ext = usize::from(read_u16_le(data, base_end - 2)?);

    let mut cur = base_end;
    let mut ext_total = 0usize;
    let mut ext = ExtendedFields::default();

    while next_ext != 0 {
        if next_ext < 3 {
            return Err(Error::InvalidHeader(
                "Level 1 extended header smaller than 3 bytes".to_string(),
            ));
        }
        let ext_end = cur.checked_add(next_ext).ok_or(Error::Truncated)?;
        if ext_end > data.len() {
            return Err(Error::Truncated);
        }
        let ext_type = data[cur];
        let payload = &data[cur + 1..ext_end - 2];
        apply_extended_header(ext_type, payload, cur + 1, &mut ext)?;

        next_ext = usize::from(read_u16_le(data, ext_end - 2)?);
        ext_total = ext_total
            .checked_add(ext_end - cur)
            .ok_or(Error::Truncated)?;
        cur = ext_end;
    }

    verify_header_crc(data, pos, cur, ext.header_crc)?;

    let ext_total_u32 = u32::try_from(ext_total)
        .map_err(|_| Error::InvalidHeader("Level 1 extended headers exceed u32".to_string()))?;
    let compressed_size = skip_size.checked_sub(ext_total_u32).ok_or_else(|| {
        Error::InvalidHeader("Level 1 skip_size smaller than extended headers".to_string())
    })?;

    let data_offset = cur;
    let next_pos = data_offset
        .checked_add(compressed_size as usize)
        .ok_or(Error::Truncated)?;
    if next_pos > data.len() {
        return Err(Error::Truncated);
    }

    let raw_name = ext.raw_filename.unwrap_or(base_raw_name);
    let path = combine_dir_and_name(ext.raw_directory.as_deref(), &raw_name);
    Ok((
        Entry {
            path,
            raw_name,
            raw_dir: ext.raw_directory,
            method,
            header_level: 1,
            compressed_size,
            original_size,
            crc16: Some(crc16),
            os_id: Some(os_id),
            timestamp: Timestamp {
                dos: Some(dos_timestamp),
                unix: ext.unix_mtime,
                windows_created: ext.windows_created,
                windows_modified: ext.windows_modified,
                windows_accessed: ext.windows_accessed,
            },
            data_offset,
        },
        next_pos,
    ))
}

fn parse_level2(data: &[u8], pos: usize) -> Result<(Entry, usize), Error> {
    if pos + 26 > data.len() {
        return Err(Error::Truncated);
    }
    let total_header_size = usize::from(read_u16_le(data, pos)?);
    if total_header_size < 26 {
        return Err(Error::InvalidHeader(
            "Level 2 total_header_size smaller than 26 bytes".to_string(),
        ));
    }
    let header_end = pos.checked_add(total_header_size).ok_or(Error::Truncated)?;
    if header_end > data.len() {
        return Err(Error::Truncated);
    }

    let method = parse_method(&data[pos + 2..pos + 7])?;
    let compressed_size = read_u32_le(data, pos + 7)?;
    let original_size = read_u32_le(data, pos + 11)?;
    let unix_timestamp = read_u32_le(data, pos + 15)?;
    let crc16 = read_u16_le(data, pos + 21)?;
    let os_id = data[pos + 23];
    let mut next_ext = usize::from(read_u16_le(data, pos + 24)?);

    let mut cur = pos + 26;
    let mut ext = ExtendedFields::default();

    while next_ext != 0 {
        if next_ext < 3 {
            return Err(Error::InvalidHeader(
                "Level 2 extended header smaller than 3 bytes".to_string(),
            ));
        }
        let ext_end = cur.checked_add(next_ext).ok_or(Error::Truncated)?;
        if ext_end > header_end {
            return Err(Error::InvalidHeader(
                "Level 2 extended header exceeds total_header_size".to_string(),
            ));
        }
        let ext_type = data[cur];
        let payload = &data[cur + 1..ext_end - 2];
        apply_extended_header(ext_type, payload, cur + 1, &mut ext)?;

        next_ext = usize::from(read_u16_le(data, ext_end - 2)?);
        cur = ext_end;
    }

    verify_header_crc(data, pos, header_end, ext.header_crc)?;

    let data_offset = header_end;
    let next_pos = data_offset
        .checked_add(compressed_size as usize)
        .ok_or(Error::Truncated)?;
    if next_pos > data.len() {
        return Err(Error::Truncated);
    }

    let raw_name = ext.raw_filename.unwrap_or_default();
    let path = combine_dir_and_name(ext.raw_directory.as_deref(), &raw_name);
    Ok((
        Entry {
            path,
            raw_name,
            raw_dir: ext.raw_directory,
            method,
            header_level: 2,
            compressed_size,
            original_size,
            crc16: Some(crc16),
            os_id: Some(os_id),
            timestamp: Timestamp {
                dos: None,
                unix: Some(ext.unix_mtime.unwrap_or(unix_timestamp)),
                windows_created: ext.windows_created,
                windows_modified: ext.windows_modified,
                windows_accessed: ext.windows_accessed,
            },
            data_offset,
        },
        next_pos,
    ))
}

fn parse_level3(data: &[u8], pos: usize) -> Result<(Entry, usize), Error> {
    if pos + 32 > data.len() {
        return Err(Error::Truncated);
    }
    let word_size = read_u16_le(data, pos)?;
    if word_size != 4 {
        return Err(Error::InvalidHeader(format!(
            "unsupported Level 3 word_size {word_size} (expected 4)"
        )));
    }

    let method = parse_method(&data[pos + 2..pos + 7])?;
    let compressed_size = read_u32_le(data, pos + 7)?;
    let original_size = read_u32_le(data, pos + 11)?;
    let unix_timestamp = read_u32_le(data, pos + 15)?;
    let crc16 = read_u16_le(data, pos + 21)?;
    let os_id = data[pos + 23];
    let total_header_size = read_u32_le(data, pos + 24)? as usize;
    if total_header_size < 32 {
        return Err(Error::InvalidHeader(
            "Level 3 total_header_size smaller than 32 bytes".to_string(),
        ));
    }
    let header_end = pos.checked_add(total_header_size).ok_or(Error::Truncated)?;
    if header_end > data.len() {
        return Err(Error::Truncated);
    }

    let mut next_ext = read_u32_le(data, pos + 28)? as usize;
    let mut cur = pos + 32;
    let mut ext = ExtendedFields::default();

    while next_ext != 0 {
        if next_ext < 5 {
            return Err(Error::InvalidHeader(
                "Level 3 extended header smaller than 5 bytes".to_string(),
            ));
        }
        let ext_end = cur.checked_add(next_ext).ok_or(Error::Truncated)?;
        if ext_end > header_end {
            return Err(Error::InvalidHeader(
                "Level 3 extended header exceeds total_header_size".to_string(),
            ));
        }
        let ext_type = data[cur];
        let payload = &data[cur + 1..ext_end - 4];
        apply_extended_header(ext_type, payload, cur + 1, &mut ext)?;

        next_ext = read_u32_le(data, ext_end - 4)? as usize;
        cur = ext_end;
    }

    verify_header_crc(data, pos, header_end, ext.header_crc)?;

    let data_offset = header_end;
    let next_pos = data_offset
        .checked_add(compressed_size as usize)
        .ok_or(Error::Truncated)?;
    if next_pos > data.len() {
        return Err(Error::Truncated);
    }

    let raw_name = ext.raw_filename.unwrap_or_default();
    let path = combine_dir_and_name(ext.raw_directory.as_deref(), &raw_name);
    Ok((
        Entry {
            path,
            raw_name,
            raw_dir: ext.raw_directory,
            method,
            header_level: 3,
            compressed_size,
            original_size,
            crc16: Some(crc16),
            os_id: Some(os_id),
            timestamp: Timestamp {
                dos: None,
                unix: Some(ext.unix_mtime.unwrap_or(unix_timestamp)),
                windows_created: ext.windows_created,
                windows_modified: ext.windows_modified,
                windows_accessed: ext.windows_accessed,
            },
            data_offset,
        },
        next_pos,
    ))
}
