//! Multi-service heterogeneous compute scheduler (Main GPU MPS + DLA/VIC + CPU + External NPU).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorityTier {
    P0HardRealtime,
    P1SoftRealtime,
    P2Background,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTarget {
    MainGpuMps(u8), // SM percentage quota
    OnChipDla(u8),  // DLA Core ID (0% GPU SM)
    OnChipNvenc,
    CpuIsolatedCore,
    ExternalNpu,
}

#[derive(Debug, Clone)]
pub struct ServicePlacement {
    pub name: &'static str,
    pub tier: PriorityTier,
    pub target: HardwareTarget,
}

pub fn default_thor_groot2_isaac_plan() -> Vec<ServicePlacement> {
    vec![
        ServicePlacement { name: "GR00T-2-Turbo + cuVSLAM", tier: PriorityTier::P0HardRealtime, target: HardwareTarget::MainGpuMps(60) },
        ServicePlacement { name: "Isaac-ROS nvblox (NITROS)", tier: PriorityTier::P1SoftRealtime, target: HardwareTarget::MainGpuMps(25) },
        ServicePlacement { name: "2D-Safety-Person-Det", tier: PriorityTier::P0HardRealtime, target: HardwareTarget::OnChipDla(0) },
        ServicePlacement { name: "Teleop-H265-Stream", tier: PriorityTier::P2Background, target: HardwareTarget::OnChipNvenc },
        ServicePlacement { name: "Whisper-ASR + Kokoro-TTS", tier: PriorityTier::P2Background, target: HardwareTarget::CpuIsolatedCore },
        ServicePlacement { name: "Local-7B-Dialog-VLM", tier: PriorityTier::P2Background, target: HardwareTarget::ExternalNpu },
    ]
}

/// Heterogeneous Jetson Thor placement for Hybrid RUA + 50 Hz VLA
/// (Fast-RUA / Native-RUA VLM + 3D SAM perception tool + P0 Guarded Executor / SmolVLA).
pub fn default_thor_fast_rua_hybrid_plan() -> Vec<ServicePlacement> {
    vec![
        ServicePlacement { name: "Hybrid-50Hz-VLA + GuardedExecutor", tier: PriorityTier::P0HardRealtime, target: HardwareTarget::MainGpuMps(35) },
        ServicePlacement { name: "Fast-RUA / Native-RUA VLM (MXFP8)", tier: PriorityTier::P1SoftRealtime, target: HardwareTarget::MainGpuMps(45) },
        ServicePlacement { name: "Fast-RUA 3D Perception (SAM/BBox)", tier: PriorityTier::P1SoftRealtime, target: HardwareTarget::MainGpuMps(15) },
        ServicePlacement { name: "2D-Safety-Person-Det", tier: PriorityTier::P0HardRealtime, target: HardwareTarget::OnChipDla(0) },
        ServicePlacement { name: "Teleop-H265-Stream", tier: PriorityTier::P2Background, target: HardwareTarget::OnChipNvenc },
        ServicePlacement { name: "RUA-Tool-Sandbox + StateMemory", tier: PriorityTier::P1SoftRealtime, target: HardwareTarget::CpuIsolatedCore },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_gpu_sm_quota_never_exceeds_100() {
        for plan in [default_thor_groot2_isaac_plan(), default_thor_fast_rua_hybrid_plan()] {
            let total_sm: u16 = plan.iter().map(|s| match s.target {
                HardwareTarget::MainGpuMps(p) => p as u16,
                _ => 0,
            }).sum();
            assert!(total_sm <= 100);
        }
    }
}
