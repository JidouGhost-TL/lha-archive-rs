//! Bounded-memory LZSS ring window and buffered streaming sink with incremental CRC-16.

use std::io::Write;

use crate::crc16::Crc16Hasher;
use crate::Error;

/// Internal output chunk buffer size for streaming writes.
const OUT_BUF_SIZE: usize = 4096;

/// Fixed-size LZSS sliding window paired with a 4 KiB output buffer.
///
/// Supports streaming decompression directly to any [`Write`] sink while updating
/// a [`Crc16Hasher`] incrementally and keeping history memory strictly O(1).
pub(crate) struct RingWindow<const N: usize> {
    window: [u8; N],
    wpos: usize,
    out_buf: [u8; OUT_BUF_SIZE],
    out_len: usize,
    written: u64,
}

impl<const N: usize> RingWindow<N> {
    /// Create a new ring window initialized with `0x20` (ASCII space) bytes,
    /// starting at `initial_pos`.
    pub(crate) fn new(initial_pos: usize) -> Self {
        debug_assert!(N.is_power_of_two());
        Self {
            window: [0x20u8; N],
            wpos: initial_pos & (N - 1),
            out_buf: [0u8; OUT_BUF_SIZE],
            out_len: 0,
            written: 0,
        }
    }

    /// Reset the ring window to its initial `0x20`-filled state for a new stream.
    pub(crate) fn reset(&mut self, initial_pos: usize) {
        self.window.fill(0x20);
        self.wpos = initial_pos & (N - 1);
        self.out_len = 0;
        self.written = 0;
    }

    /// Total number of bytes emitted so far (including bytes still in `out_buf`).
    #[inline]
    pub(crate) fn written(&self) -> u64 {
        self.written
    }

    /// Flush buffered output bytes to `sink` and feed them into `crc`.
    pub(crate) fn flush<W: Write>(
        &mut self,
        sink: &mut W,
        crc: &mut Crc16Hasher,
    ) -> Result<(), Error> {
        if self.out_len > 0 {
            let chunk = &self.out_buf[..self.out_len];
            crc.update(chunk);
            sink.write_all(chunk).map_err(Error::from_io)?;
            self.out_len = 0;
        }
        Ok(())
    }

    /// Emit a single literal byte into the window and output buffer.
    #[inline]
    pub(crate) fn push_literal<W: Write>(
        &mut self,
        byte: u8,
        sink: &mut W,
        crc: &mut Crc16Hasher,
    ) -> Result<(), Error> {
        if self.out_len == OUT_BUF_SIZE {
            self.flush(sink, crc)?;
        }
        self.out_buf[self.out_len] = byte;
        self.out_len += 1;
        self.window[self.wpos] = byte;
        self.wpos = (self.wpos + 1) & (N - 1);
        self.written += 1;
        Ok(())
    }

    /// Emit an LZSS back-reference match of `length` bytes at 1-based backward `distance`.
    ///
    /// `length` must not exceed `OUT_BUF_SIZE`, and `distance` must be in `1..=N`.
    pub(crate) fn push_match<W: Write>(
        &mut self,
        distance: usize,
        length: usize,
        sink: &mut W,
        crc: &mut Crc16Hasher,
    ) -> Result<(), Error> {
        debug_assert!(distance >= 1 && distance <= N);
        debug_assert!(length <= OUT_BUF_SIZE);

        if length == 0 {
            return Ok(());
        }
        if self.out_len + length > OUT_BUF_SIZE {
            self.flush(sink, crc)?;
        }

        let mask = N - 1;
        let out_start = self.out_len;

        if distance == 1 {
            let b = self.window[self.wpos.wrapping_sub(1) & mask];
            self.out_buf[out_start..out_start + length].fill(b);
            fill_window(&mut self.window, &mut self.wpos, b, length);
        } else if distance >= length {
            let src = self.wpos.wrapping_sub(distance) & mask;
            let dst = &mut self.out_buf[out_start..out_start + length];
            copy_from_window(&self.window, src, dst);
            copy_to_window(&mut self.window, &mut self.wpos, dst);
        } else {
            // Overlapping match: seed the initial `distance` bytes, then double in `out_buf`.
            let src = self.wpos.wrapping_sub(distance) & mask;
            copy_from_window(
                &self.window,
                src,
                &mut self.out_buf[out_start..out_start + distance],
            );
            let mut copied = distance;
            while copied < length {
                let step = copied.min(length - copied);
                self.out_buf
                    .copy_within(out_start..out_start + step, out_start + copied);
                copied += step;
            }
            copy_to_window(
                &mut self.window,
                &mut self.wpos,
                &self.out_buf[out_start..out_start + length],
            );
        }

        self.out_len += length;
        self.written += length as u64;
        Ok(())
    }
}

fn copy_from_window<const N: usize>(window: &[u8; N], src: usize, dst: &mut [u8]) {
    let total = dst.len();
    let first = total.min(N - src);
    dst[..first].copy_from_slice(&window[src..src + first]);
    if first < total {
        dst[first..].copy_from_slice(&window[..total - first]);
    }
}

fn copy_to_window<const N: usize>(window: &mut [u8; N], wpos: &mut usize, src: &[u8]) {
    let len = src.len();
    let first = len.min(N - *wpos);
    window[*wpos..*wpos + first].copy_from_slice(&src[..first]);
    if first < len {
        window[..len - first].copy_from_slice(&src[first..]);
    }
    *wpos = (*wpos + len) & (N - 1);
}

fn fill_window<const N: usize>(window: &mut [u8; N], wpos: &mut usize, byte: u8, len: usize) {
    let first = len.min(N - *wpos);
    window[*wpos..*wpos + first].fill(byte);
    if first < len {
        window[..len - first].fill(byte);
    }
    *wpos = (*wpos + len) & (N - 1);
}
