//! DMIT Core - *Don't Make Me Input Twice*
//! Zero-Shift co-axial bilingual Chinese/English/CLI lattice decoder,
//! biomechanical rollover transposition engine (`laing -> liang`),
//! and pure-Rust INT8 Self-Normalized GRU Micro-LM inference.

pub mod decoder;
pub mod ipc_mode;
pub mod lexicon;
pub mod microlm;
pub mod session;
pub mod syllable;

pub use decoder::{Candidate, DecodeConfig, Decoder, SegKind};
pub use ipc_mode::ModeTable;
pub use lexicon::{LexItem, Lexicon};
pub use microlm::{GruState, MicroLm};
pub use session::{DmitEngine, DmitSession, KeyAction, KeyInput, PAGE_SIZE};
pub use syllable::SyllableAutomaton;
