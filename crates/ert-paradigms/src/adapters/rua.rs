//! 5th Paradigm: Robot-Use Agents (`ParadigmKind::RobotUseAgent`):
//!   - **Fast-RUA** (`roboterax/Fast-RUA`, `arXiv:2612.06021`): sub-second local RUA with
//!     dedicated 3D perception tools (SAM/BBox), concise reasoning SFT, and `verl` RL parity.
//!   - **Native-RUA** (`Good-Fellow/NativeRUA-9B-RoboDojo`): Qwen3.5-9B with 2D->3D calibrated
//!     ray-triangulation object anchors, guarded Python subgoals, and state-versioned memory.
//!   - **OpenRUA-Hybrid** (`Open-RUA/uni-robot-agent`): zero-shot RUA planner delegating
//!     high-frequency dexterous segments to 50 Hz VLA policies (`SmolVLA`, `GR00T-N1.7`, `pi0.5`).

use ert_kernels::PreprocessConfig;
use ert_kv::{AnchoredStateEntry, StateVersionedMemory};

use crate::adapter::{KvMode, ModelAdapter, ModelManifest, ParadigmKind};

/// Operating profile for a Robot-Use Agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuaProfile {
    /// Fast-RUA: dedicated 3D perception tool harness + concise CoT + `verl` online RL.
    FastRuaTools,
    /// Native-RUA: calibrated multi-view RGB 2D->3D anchor lifting + guarded Python subgoals.
    NativeRuaAnchors,
    /// OpenRUA Hybrid: high-level RUA tool/code planner + 50 Hz low-level VLA handoff.
    OpenRuaHybrid,
}

/// Pinhole camera intrinsics + world-frame extrinsics for pure-Rust 2D->3D anchor lifting.
#[derive(Debug, Clone, Copy)]
pub struct CameraCalibration {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    /// Camera optical center in world coordinates (meters).
    pub cam_pos_world: [f32; 3],
    /// 3x3 rotation matrix mapping camera-frame vectors into world-frame vectors (row-major).
    pub r_cam_to_world: [[f32; 3]; 3],
}

impl CameraCalibration {
    /// Projects a 3D world point back into 2D pixel coordinates `(u, v)`.
    /// Returns `None` if the point lies behind the camera (`z_cam <= 1e-6`).
    pub fn project_world_to_pixel(&self, p_world: [f32; 3]) -> Option<[f32; 2]> {
        let d = [
            p_world[0] - self.cam_pos_world[0],
            p_world[1] - self.cam_pos_world[1],
            p_world[2] - self.cam_pos_world[2],
        ];
        // R^T * d transforms world -> camera frame
        let r = &self.r_cam_to_world;
        let x_c = r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2];
        let y_c = r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2];
        let z_c = r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2];
        if z_c <= 1e-6 {
            return None;
        }
        Some([self.fx * (x_c / z_c) + self.cx, self.fy * (y_c / z_c) + self.cy])
    }

    /// Back-projects pixel `(u, v)` into a unit ray direction in world coordinates.
    pub fn pixel_to_world_ray(&self, u: f32, v: f32) -> [f32; 3] {
        let x_c = (u - self.cx) / self.fx;
        let y_c = (v - self.cy) / self.fy;
        let z_c = 1.0_f32;
        let r = &self.r_cam_to_world;
        let wx = r[0][0] * x_c + r[0][1] * y_c + r[0][2] * z_c;
        let wy = r[1][0] * x_c + r[1][1] * y_c + r[1][2] * z_c;
        let wz = r[2][0] * x_c + r[2][1] * y_c + r[2][2] * z_c;
        let norm = (wx * wx + wy * wy + wz * wz).sqrt().max(1e-9);
        [wx / norm, wy / norm, wz / norm]
    }
}

/// Single-view support-plane projection: intersects camera ray through `(u, v)` with `z = plane_z`.
pub fn project_to_support_plane(
    cam: &CameraCalibration,
    u: f32,
    v: f32,
    plane_z: f32,
) -> Option<[f32; 3]> {
    let dir = cam.pixel_to_world_ray(u, v);
    if dir[2].abs() < 1e-6 {
        return None;
    }
    let t = (plane_z - cam.cam_pos_world[2]) / dir[2];
    if t <= 0.0 {
        return None;
    }
    Some([
        cam.cam_pos_world[0] + t * dir[0],
        cam.cam_pos_world[1] + t * dir[1],
        plane_z,
    ])
}

/// Multi-view closed-form ray triangulation (midpoint of closest approach between two rays)
/// with 2D reprojection error verification (in pixels).
pub fn triangulate_two_view(
    cam1: &CameraCalibration,
    uv1: [f32; 2],
    cam2: &CameraCalibration,
    uv2: [f32; 2],
) -> Option<([f32; 3], f32)> {
    let o1 = cam1.cam_pos_world;
    let o2 = cam2.cam_pos_world;
    let d1 = cam1.pixel_to_world_ray(uv1[0], uv1[1]);
    let d2 = cam2.pixel_to_world_ray(uv2[0], uv2[1]);

    let w0 = [o1[0] - o2[0], o1[1] - o2[1], o1[2] - o2[2]];
    let a = dot3(d1, d1);
    let b = dot3(d1, d2);
    let c = dot3(d2, d2);
    let d = dot3(d1, w0);
    let e = dot3(d2, w0);
    let denom = a * c - b * b;
    if denom.abs() < 1e-7 {
        return None; // parallel rays
    }
    let t1 = (b * e - c * d) / denom;
    let t2 = (a * e - b * d) / denom;
    if t1 <= 0.0 || t2 <= 0.0 {
        return None; // intersection behind camera
    }
    let p1 = [o1[0] + t1 * d1[0], o1[1] + t1 * d1[1], o1[2] + t1 * d1[2]];
    let p2 = [o2[0] + t2 * d2[0], o2[1] + t2 * d2[1], o2[2] + t2 * d2[2]];
    let mid = [
        0.5 * (p1[0] + p2[0]),
        0.5 * (p1[1] + p2[1]),
        0.5 * (p1[2] + p2[2]),
    ];

    let r1 = cam1.project_world_to_pixel(mid)?;
    let r2 = cam2.project_world_to_pixel(mid)?;
    let err1 = ((r1[0] - uv1[0]).powi(2) + (r1[1] - uv1[1]).powi(2)).sqrt();
    let err2 = ((r2[0] - uv2[0]).powi(2) + (r2[1] - uv2[1]).powi(2)).sqrt();
    Some((mid, 0.5 * (err1 + err2)))
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Spatial grounding workspace pairing multi-view 3D anchor lifting with `StateVersionedMemory`.
pub struct RuaSpatialWorkspace {
    pub profile: RuaProfile,
    pub max_reproj_err_px: f32,
    pub memory: StateVersionedMemory,
}

impl RuaSpatialWorkspace {
    pub fn new(profile: RuaProfile, max_reproj_err_px: f32) -> Self {
        Self {
            profile,
            max_reproj_err_px,
            memory: StateVersionedMemory::new(),
        }
    }

    /// Triangulates a target object from two calibrated RGB views and stores the verified 3D anchor.
    pub fn ground_anchor_two_view(
        &mut self,
        key: &str,
        cam1: &CameraCalibration,
        uv1: [f32; 2],
        cam2: &CameraCalibration,
        uv2: [f32; 2],
    ) -> Result<&AnchoredStateEntry, String> {
        let (pt, err) = triangulate_two_view(cam1, uv1, cam2, uv2)
            .ok_or_else(|| format!("ray triangulation failed for '{key}'"))?;
        if err > self.max_reproj_err_px {
            return Err(format!(
                "reprojection error {:.2} px exceeds threshold {:.2} px for '{key}'",
                err, self.max_reproj_err_px
            ));
        }
        self.memory.upsert_anchor(key, pt, err);
        Ok(self
            .memory
            .get_valid_anchor(key)
            .expect("just inserted valid anchor"))
    }

    /// Computes a world-frame target pose as `anchor + offset_m`, rejecting dirty/missing anchors.
    pub fn resolve_relative_target(&self, anchor_key: &str, offset_m: [f32; 3]) -> Result<[f32; 3], String> {
        let a = self.memory.get_valid_anchor(anchor_key).ok_or_else(|| {
            format!("anchor '{anchor_key}' missing or dirty (re-grounding required)")
        })?;
        Ok([
            a.position_m[0] + offset_m[0],
            a.position_m[1] + offset_m[1],
            a.position_m[2] + offset_m[2],
        ])
    }
}

/// Fast-RUA Adapter (`roboterax/Fast-RUA`, `arXiv:2612.06021`):
/// Sub-second local RUA using dedicated 3D perception tools, concise SFT, and `verl` RL.
pub struct FastRuaAdapter {
    manifest: ModelManifest,
}

impl FastRuaAdapter {
    pub fn qwen_realtime() -> Self {
        Self {
            manifest: ModelManifest {
                id: "roboterax/Fast-RUA-Qwen",
                paradigm: ParadigmKind::RobotUseAgent,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 3584,
                expert_hidden: 3584,
                expert_layers: 28,
                num_heads: 28,
                num_kv_heads: 4,
                action_horizon: 1,
                action_dim: 7,
                ode_steps: 0,
                vlm_hz: 2,      // sub-second (< 500 ms) tool-call loop
                control_hz: 50, // guarded primitive executor @ 50 Hz
                state_relative_actions: true,
                kv_mode: KvMode::Radix,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 448, 448),
            },
        }
    }
}

impl ModelAdapter for FastRuaAdapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// Native-RUA Adapter (`Good-Fellow/NativeRUA-9B-RoboDojo`, Qwen3.5-9B backbone):
/// Pure-RGB 2D->3D anchor lifting + guarded Python subgoals + state-versioned episodic memory.
pub struct NativeRuaAdapter {
    manifest: ModelManifest,
}

impl NativeRuaAdapter {
    pub fn qwen35_9b() -> Self {
        Self {
            manifest: ModelManifest {
                id: "Good-Fellow/NativeRUA-9B-RoboDojo",
                paradigm: ParadigmKind::RobotUseAgent,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 4096,
                expert_hidden: 4096,
                expert_layers: 36,
                num_heads: 32,
                num_kv_heads: 8,
                action_horizon: 1,
                action_dim: 7,
                ode_steps: 0,
                vlm_hz: 2,
                control_hz: 50,
                state_relative_actions: true,
                kv_mode: KvMode::Radix,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 448, 448),
            },
        }
    }
}

impl ModelAdapter for NativeRuaAdapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

/// OpenRUA Hybrid Adapter (`Open-RUA/uni-robot-agent`):
/// High-level RUA planner paired with a 50 Hz low-level VLA (`SmolVLA` / `GR00T-N1.7` / `pi0.5`).
pub struct OpenRuaHybridAdapter {
    manifest: ModelManifest,
}

impl OpenRuaHybridAdapter {
    pub fn hybrid_vla() -> Self {
        Self {
            manifest: ModelManifest {
                id: "Open-RUA/uni-robot-agent-hybrid",
                paradigm: ParadigmKind::RobotUseAgent,
                num_cameras: 2,
                tactile_channels: 0,
                vlm_hidden: 3584,
                expert_hidden: 720,
                expert_layers: 16,
                num_heads: 15,
                num_kv_heads: 5,
                action_horizon: 50,
                action_dim: 32,
                ode_steps: 10,
                vlm_hz: 1,
                control_hz: 50,
                state_relative_actions: true,
                kv_mode: KvMode::Radix,
                preproc: PreprocessConfig::siglip_minus_one_to_one(480, 640, 512, 512),
            },
        }
    }
}

impl ModelAdapter for OpenRuaHybridAdapter {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_stereo_cameras() -> (CameraCalibration, CameraCalibration) {
        // Two overhead cameras looking straight down (-Z) at table z=0.0 from z=1.0
        let r_down = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let cam1 = CameraCalibration {
            fx: 600.0,
            fy: 600.0,
            cx: 320.0,
            cy: 240.0,
            cam_pos_world: [-0.25, 0.0, 1.0],
            r_cam_to_world: r_down,
        };
        let cam2 = CameraCalibration {
            fx: 600.0,
            fy: 600.0,
            cx: 320.0,
            cy: 240.0,
            cam_pos_world: [0.25, 0.0, 1.0],
            r_cam_to_world: r_down,
        };
        (cam1, cam2)
    }

    #[test]
    fn rua_two_view_triangulation_support_plane_and_dirty_anchor_guard() {
        let (cam1, cam2) = test_stereo_cameras();
        let gt_obj = [0.12_f32, -0.08, 0.15];
        let uv1 = cam1.project_world_to_pixel(gt_obj).unwrap();
        let uv2 = cam2.project_world_to_pixel(gt_obj).unwrap();

        // 1. Two-view triangulation recovers exact 3D coordinates with ~0 px reprojection error
        let mut ws = RuaSpatialWorkspace::new(RuaProfile::NativeRuaAnchors, 2.0);
        let anchor = ws
            .ground_anchor_two_view("red_cup", &cam1, uv1, &cam2, uv2)
            .unwrap();
        for i in 0..3 {
            assert!((anchor.position_m[i] - gt_obj[i]).abs() < 1e-4);
        }
        assert!(anchor.reprojection_err_px < 1e-3);

        // 2. Relative hover target (+10cm Z)
        let hover = ws.resolve_relative_target("red_cup", [0.0, 0.0, 0.10]).unwrap();
        assert!((hover[2] - 0.25).abs() < 1e-4);

        // 3. Boundary check: marking anchor dirty blocks stale relative moves until re-grounded
        ws.memory.mark_dirty("red_cup");
        assert!(ws.resolve_relative_target("red_cup", [0.0, 0.0, 0.05]).is_err());

        // 4. Boundary check: noisy inconsistent 2D pixels rejected by reprojection error gate
        assert!(
            ws.ground_anchor_two_view("bad_obj", &cam1, uv1, &cam2, [uv2[0], uv2[1] + 40.0])
                .is_err()
        );

        // 5. Single-view support-plane projection
        let table_pt = project_to_support_plane(&cam1, 320.0, 240.0, 0.0).unwrap();
        assert!((table_pt[0] - (-0.25)).abs() < 1e-5 && table_pt[2].abs() < 1e-5);
    }
}
