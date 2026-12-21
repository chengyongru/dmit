//! Per-window lock-free mode table for Vim / editor Normal<->Insert passthrough bridging.
//! Shared byte-for-byte between `dmit-tsf` (reader) and `dmit-ctl` (writer).
//!
//! Layout (256 bytes, little-endian, 8-byte aligned):
//!   - `0..8`:   magic `b"DMITMD01"`
//!   - `8..12`:  `version: u32` (1)
//!   - `12..16`: `global_mode: u32` (0 = follow per-window / default bilingual, 1 = force passthrough, 2 = force bilingual)
//!   - `16..24`: `seq: u64` (monotonic update sequence)
//!   - `24..32`: `boot_id: u64` (OS boot identifier so recycled HWNDs never inherit stale pre-reboot state)
//!   - `32..256`: 14 slots of `(hwnd: u64, mode: u32, stamp: u32)` = 14 * 16 = 224 bytes

pub const IPC_MODE_SIZE: usize = 256;
pub const IPC_MODE_MAGIC: &[u8; 8] = b"DMITMD01";
pub const IPC_SHM_NAME: &str = "Local\\DMIT_MODE_SHM_V1";
pub const IPC_STATE_FILENAME: &str = "dmit_mode.state";

pub const MODE_BILINGUAL: u32 = 0;
pub const MODE_PASSTHROUGH: u32 = 1;

pub const GLOBAL_NONE: u32 = 0;
pub const GLOBAL_PASSTHROUGH: u32 = 1;
pub const GLOBAL_BILINGUAL: u32 = 2;

const MAX_SLOTS: usize = 14;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowSlot {
    pub hwnd: u64,
    pub mode: u32,
    pub stamp: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeTable {
    pub global_mode: u32,
    pub seq: u64,
    pub boot_id: u64,
    pub slots: [WindowSlot; MAX_SLOTS],
}

impl Default for ModeTable {
    fn default() -> Self {
        Self {
            global_mode: GLOBAL_NONE,
            seq: 0,
            boot_id: 0,
            slots: [WindowSlot::default(); MAX_SLOTS],
        }
    }
}

impl ModeTable {
    pub fn from_bytes(buf: &[u8]) -> Option<Self> {
        if buf.len() < IPC_MODE_SIZE || &buf[0..8] != IPC_MODE_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(buf[8..12].try_into().ok()?);
        if ver != 1 {
            return None;
        }
        let global_mode = u32::from_le_bytes(buf[12..16].try_into().ok()?);
        let seq = u64::from_le_bytes(buf[16..24].try_into().ok()?);
        let boot_id = u64::from_le_bytes(buf[24..32].try_into().ok()?);
        let mut slots = [WindowSlot::default(); MAX_SLOTS];
        for (i, slot) in slots.iter_mut().enumerate() {
            let off = 32 + i * 16;
            slot.hwnd = u64::from_le_bytes(buf[off..off + 8].try_into().ok()?);
            slot.mode = u32::from_le_bytes(buf[off + 8..off + 12].try_into().ok()?);
            slot.stamp = u32::from_le_bytes(buf[off + 12..off + 16].try_into().ok()?);
        }
        Some(Self {
            global_mode,
            seq,
            boot_id,
            slots,
        })
    }

    pub fn to_bytes(&self) -> [u8; IPC_MODE_SIZE] {
        let mut buf = [0u8; IPC_MODE_SIZE];
        buf[0..8].copy_from_slice(IPC_MODE_MAGIC);
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[12..16].copy_from_slice(&self.global_mode.to_le_bytes());
        buf[16..24].copy_from_slice(&self.seq.to_le_bytes());
        buf[24..32].copy_from_slice(&self.boot_id.to_le_bytes());
        for (i, slot) in self.slots.iter().enumerate() {
            let off = 32 + i * 16;
            buf[off..off + 8].copy_from_slice(&slot.hwnd.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&slot.mode.to_le_bytes());
            buf[off + 12..off + 16].copy_from_slice(&slot.stamp.to_le_bytes());
        }
        buf
    }

    /// Clear stale per-window HWNDs if the table was persisted before the current OS boot.
    pub fn sanitize_boot_id(&mut self, current_boot_id: u64) {
        if current_boot_id != 0 && self.boot_id != 0 && self.boot_id != current_boot_id {
            self.slots = [WindowSlot::default(); MAX_SLOTS];
            self.global_mode = GLOBAL_NONE;
        }
        if current_boot_id != 0 {
            self.boot_id = current_boot_id;
        }
    }

    /// Remove slots for closed/destroyed HWNDs so dead windows never occupy LRU slots.
    pub fn prune_windows<F: Fn(u64) -> bool>(&mut self, is_alive: F) {
        for slot in &mut self.slots {
            if slot.hwnd != 0 && !is_alive(slot.hwnd) {
                *slot = WindowSlot::default();
            }
        }
    }

    /// Clear all per-window slots and global override (recover to pure bilingual everywhere).
    pub fn clear_all(&mut self) {
        self.global_mode = GLOBAL_NONE;
        self.slots = [WindowSlot::default(); MAX_SLOTS];
        self.seq = self.seq.wrapping_add(1);
    }

    /// Query effective passthrough state for a top-level window `hwnd`.
    pub fn is_passthrough_for(&self, hwnd: u64) -> bool {
        if self.global_mode == GLOBAL_PASSTHROUGH {
            return true;
        }
        if self.global_mode == GLOBAL_BILINGUAL {
            return false;
        }
        if hwnd != 0 {
            for slot in &self.slots {
                if slot.hwnd == hwnd {
                    return slot.mode == MODE_PASSTHROUGH;
                }
            }
        }
        false
    }

    /// Update mode for a specific top-level window `hwnd` (clears any global override).
    pub fn set_window_mode(&mut self, hwnd: u64, mode: u32) {
        self.global_mode = GLOBAL_NONE;
        self.seq = self.seq.wrapping_add(1);
        let stamp = (self.seq & 0xFFFF_FFFF) as u32;
        if hwnd == 0 {
            return;
        }
        for slot in &mut self.slots {
            if slot.hwnd == hwnd {
                slot.mode = mode;
                slot.stamp = stamp;
                return;
            }
        }
        let mut target = 0usize;
        let mut min_stamp = u32::MAX;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.hwnd == 0 {
                target = i;
                break;
            }
            if slot.stamp < min_stamp {
                min_stamp = slot.stamp;
                target = i;
            }
        }
        self.slots[target] = WindowSlot { hwnd, mode, stamp };
    }

    /// Set a global override across all windows (`GLOBAL_NONE`, `GLOBAL_PASSTHROUGH`, or `GLOBAL_BILINGUAL`).
    pub fn set_global_mode(&mut self, global_mode: u32) {
        self.global_mode = global_mode;
        self.seq = self.seq.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_table_roundtrip_and_per_window_isolation() {
        let mut tbl = ModeTable::default();
        tbl.sanitize_boot_id(42);
        assert!(!tbl.is_passthrough_for(100));
        assert!(!tbl.is_passthrough_for(200));

        tbl.set_window_mode(100, MODE_PASSTHROUGH);
        assert!(tbl.is_passthrough_for(100));
        assert!(!tbl.is_passthrough_for(200));

        let raw = tbl.to_bytes();
        let mut parsed = ModeTable::from_bytes(&raw).expect("valid ModeTable");
        assert_eq!(parsed, tbl);
        assert!(parsed.is_passthrough_for(100));
        assert!(!parsed.is_passthrough_for(200));

        // Boot change invalidates stale HWNDs
        parsed.sanitize_boot_id(99);
        assert!(!parsed.is_passthrough_for(100));

        // Return Vim window (100) to Insert (bilingual)
        tbl.set_window_mode(100, MODE_BILINGUAL);
        assert!(!tbl.is_passthrough_for(100));

        // Global override applies everywhere until cleared
        tbl.set_global_mode(GLOBAL_PASSTHROUGH);
        assert!(tbl.is_passthrough_for(100));
        assert!(tbl.is_passthrough_for(200));

        tbl.clear_all();
        assert!(!tbl.is_passthrough_for(100));
        assert!(!tbl.is_passthrough_for(200));
    }
}
