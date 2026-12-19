//! CRC-16/ARC (IBM) checksum implementation used by LHA/LZH archives.

/// Reflected CRC-16/ARC polynomial (`x^16 + x^15 + x^2 + 1`).
const POLY: u16 = 0xA001;

const fn build_table() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u16;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC16_TABLE: [u16; 256] = build_table();

/// Incremental CRC-16/ARC hasher.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Crc16Hasher {
    state: u16,
}

impl Crc16Hasher {
    /// Create a new hasher initialized to `0x0000`.
    #[must_use]
    pub const fn new() -> Self {
        Self { state: 0 }
    }

    /// Feed a slice of bytes into the checksum.
    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        for &b in data {
            let idx = ((crc ^ u16::from(b)) & 0x00FF) as usize;
            crc = (crc >> 8) ^ CRC16_TABLE[idx];
        }
        self.state = crc;
    }

    /// Return the finalized CRC-16/ARC value.
    #[must_use]
    pub const fn finalize(self) -> u16 {
        self.state
    }
}

/// Compute standard LHA/ARC CRC-16 (reflected polynomial `0xA001`, init `0x0000`, xorout `0x0000`).
///
/// # Example
///
/// ```
/// assert_eq!(lha_archive::crc16_arc(b"123456789"), 0xBB3D);
/// ```
#[must_use]
pub fn crc16_arc(data: &[u8]) -> u16 {
    let mut hasher = Crc16Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_check_vector() {
        assert_eq!(crc16_arc(b"123456789"), 0xBB3D);
        assert_eq!(crc16_arc(b""), 0x0000);
    }

    #[test]
    fn incremental_matches_oneshot() {
        let mut h = Crc16Hasher::new();
        h.update(b"1234");
        h.update(b"56789");
        assert_eq!(h.finalize(), 0xBB3D);
    }
}
