//! Reference Model Adapters for P0 Flagship Models:
//! 1. `SmolVLA` (`lerobot/smolvla_base`, ~450M)
//! 2. `NVIDIA GR00T N1.7` (`nvidia/GR00T-N1.7-3B`, ~3B)
//! 3. `pi0.5` (`openpi` / `lerobot/pi0_base`, ~3B)

pub mod groot_n17;
pub mod pi05;
pub mod smolvla;
pub mod smolvla_full;

pub use groot_n17::GrootN17Adapter;
pub use pi05::Pi05Adapter;
pub use smolvla::SmolVlaAdapter;
