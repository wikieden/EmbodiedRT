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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_gpu_sm_quota_never_exceeds_100() {
        let plan = default_thor_groot2_isaac_plan();
        let total_sm: u16 = plan.iter().map(|s| match s.target {
            HardwareTarget::MainGpuMps(p) => p as u16,
            _ => 0,
        }).sum();
        assert!(total_sm <= 100);
    }
}
