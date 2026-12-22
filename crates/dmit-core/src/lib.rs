//! DMIT Core - *Don't Make Me Input Twice*
//! Zero-Shift Deterministic Byte-Span Lattice Skeleton + End-to-End Trained Neural Lattice Scorer,
//! biomechanical rollover transposition automaton (`laing -> liang`),
//! and pure-Rust INT8 Self-Normalized Char+EN GRU Micro-LM inference (`DMITMLM3`).

pub mod decoder;
pub mod ipc_mode;
pub mod lexicon;
pub mod microlm;
pub mod scorer;
pub mod session;
pub mod syllable;

pub use decoder::{Candidate, DecodeConfig, Decoder, LatticeDump, LatticeDumpPath, SegKind};
pub use ipc_mode::ModeTable;
pub use lexicon::{LexItem, Lexicon};
pub use microlm::{GruState, MicroLm, SeqLmStats};
pub use scorer::{EdgeFeat, NeuralLatticeScorer, PathFeat};
pub use session::{DmitEngine, DmitSession, KeyAction, KeyInput, PAGE_SIZE};
pub use syllable::{SyllableAutomaton, SyllableEdit};
