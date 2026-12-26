//! Reference Model Adapters:
//! P0 Flagship VLAs:
//!   1. `SmolVLA` (`lerobot/smolvla_base`, ~450M)
//!   2. `NVIDIA GR00T N1.7` (`nvidia/GR00T-N1.7-3B`, ~3B)
//!   3. `pi0.5` (`openpi` / `lerobot/pi0_base`, ~3B)
//! P1 World Action Models (WAMs) & Day-1 Reserves:
//!   4. `Cosmos-Policy` (`nvidia/Cosmos-Policy-Predict2-2B`, 28L DiT WAM)
//!   5. `Motus 2.0` (`motus-robotics/Motus-2.0`, MoT VLM + Wan 2.2 + Action + Tactile)
//!   6. `GR00T 2` (`nvidia/GR00T-2`, Day-1 bimanual + tactile WAM reserve)

pub mod act_edge;
pub mod ar_vla;
pub mod cosmos_policy;
pub mod dflash;
pub mod dreamzero;
#[cfg(feature = "cuda-nvrtc")]
pub mod fast_rua_cuda;
pub mod grammar;
pub mod groot2;
pub mod groot_n17;
pub mod motus2;
pub mod pi05;
pub mod rua;
pub mod smolvla;
pub mod smolvla_full;
pub mod taylor_seer;
#[cfg(feature = "cuda-nvrtc")]
pub mod wam_cuda;

pub use act_edge::{ActEdgeAdapter, ActEdgeFallbackRunner};
pub use ar_vla::{OpenVlaOftAdapter, Pi0FastAdapter, SpeculativeArVlaRunner, SpeculativeDecodeOutput};
pub use cosmos_policy::{CosmosPolicyAdapter, CosmosPolicyStepOutput, CosmosPolicyWamRunner};
pub use dflash::{
    DFlashConfig, DFlashSpeedupStats, DFlashVerifyResult, GrammarDFlashVerifyResult,
    verify_dflash_block, verify_dflash_block_with_grammar,
};
pub use dreamzero::{DreamZeroAdapter, DreamZeroStepOutput, DreamZeroWamRunner};
pub use grammar::{GrammarState, RuaGrammarFsm};
pub use groot2::{BimanualActionStep, Groot2Adapter, Groot2Day1Runner};
pub use groot_n17::GrootN17Adapter;
pub use motus2::{Motus2Adapter, Motus2ExpertMask, Motus2StepOutput, Motus2WamRunner};
pub use pi05::Pi05Adapter;
pub use rua::{
    CameraCalibration, FastRuaAdapter, NativeRuaAdapter, OpenRuaHybridAdapter, RuaProfile,
    RuaSpatialWorkspace, project_to_support_plane, triangulate_two_view,
};
pub use smolvla::SmolVlaAdapter;
pub use taylor_seer::{DiffusionFeatureForecaster, ForecastMode};
