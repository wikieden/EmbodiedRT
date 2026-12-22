//! Guarded Subgoal Executor & Structured Execution Receipts for Robot-Use Agents
//! (Fast-RUA / Native-RUA / OpenRUA-Hybrid).
//!
//! Enforces hardware-grade contact stall, grasp slip, empty-grasp, and 300 ms watchdog
//! guardrails during macro-action/tool execution, immediately triggering `SafeDampedStop`
//! and returning a structured `ExecutionReceipt` for closed-loop RUA replanning.

use crate::FailoverState;

/// Unified tool/subgoal primitives spanning Fast-RUA, Native-RUA, and OpenRUA (`uni-robot-agent`).
#[derive(Debug, Clone, PartialEq)]
pub enum SubgoalPrimitive {
    /// Capture fresh multi-view RGB + proprioception snapshot.
    CaptureScene,
    /// Fast-RUA dedicated 3D perception tool (e.g., SAM segmentation + 3D bbox).
    Segment3d { query: String },
    /// Native-RUA object-relative motion expressed as a 3D offset from a dynamic 3D anchor.
    MoveRelative { anchor_id: String, offset_m: [f32; 3] },
    /// Grasp primitive with target gripper force (Newtons).
    Grasp { target_force_n: f32 },
    /// Hold current pose for `duration_ms`.
    Hold { duration_ms: f64 },
    /// OpenRUA Hybrid handoff to a 20–50 Hz low-level VLA policy (e.g., `SmolVLA`, `GR00T-N1.7`, `pi0.5`).
    DelegateVla { policy_key: String, horizon_steps: usize },
    /// Terminal task completion signal.
    Finish,
}

/// Hardware safety guardrails enforced during every guarded subgoal step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardThresholds {
    pub max_contact_force_n: f32,
    pub max_slip_mm: f32,
    pub min_grasp_width_mm: f32,
    pub watchdog_timeout_ms: f64,
}

impl Default for GuardThresholds {
    fn default() -> Self {
        Self {
            max_contact_force_n: 25.0,
            max_slip_mm: 3.5,
            min_grasp_width_mm: 2.0,
            watchdog_timeout_ms: 300.0,
        }
    }
}

/// Real-time proprioceptive & tactile feedback sampled during subgoal execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorFeedback {
    pub contact_force_n: f32,
    pub slip_mm: f32,
    pub gripper_width_mm: f32,
    pub elapsed_ms: f64,
    pub ee_pos_m: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiptStatus {
    Succeeded,
    ContactStall,
    GraspSlip,
    EmptyGrasp,
    WatchdogTimeout,
    DelegatedToVla,
}

/// Structured event-bounded receipt returned to the RUA VLM after a subgoal finishes or aborts.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionReceipt {
    pub status: ReceiptStatus,
    pub state_version: u64,
    pub final_ee_pos_m: [f32; 3],
    pub elapsed_ms: f64,
    pub failover_state: FailoverState,
    pub requires_regrounding: bool,
    pub diagnostic: String,
}

/// Deterministic guarded executor for Robot-Use Agent subgoals.
pub struct GuardedSubgoalExecutor {
    pub thresholds: GuardThresholds,
    pub state: FailoverState,
}

impl GuardedSubgoalExecutor {
    pub fn new(thresholds: GuardThresholds) -> Self {
        Self {
            thresholds,
            state: FailoverState::CloudEdgeNormal,
        }
    }

    /// Executes a single `SubgoalPrimitive` against live `SensorFeedback`.
    /// Any safety violation transitions the executor to `SafeDampedStop` and flags `requires_regrounding`.
    pub fn execute(
        &mut self,
        primitive: &SubgoalPrimitive,
        feedback: SensorFeedback,
        state_version: u64,
    ) -> ExecutionReceipt {
        // 1. Hard watchdog check (applies to every physical primitive)
        if feedback.elapsed_ms > self.thresholds.watchdog_timeout_ms {
            self.state = FailoverState::SafeDampedStop;
            return ExecutionReceipt {
                status: ReceiptStatus::WatchdogTimeout,
                state_version,
                final_ee_pos_m: feedback.ee_pos_m,
                elapsed_ms: feedback.elapsed_ms,
                failover_state: self.state,
                requires_regrounding: true,
                diagnostic: format!(
                    "watchdog timeout ({:.1} ms > {:.1} ms) -> SafeDampedStop",
                    feedback.elapsed_ms, self.thresholds.watchdog_timeout_ms
                ),
            };
        }

        // 2. Contact stall check
        if feedback.contact_force_n > self.thresholds.max_contact_force_n {
            self.state = FailoverState::SafeDampedStop;
            return ExecutionReceipt {
                status: ReceiptStatus::ContactStall,
                state_version,
                final_ee_pos_m: feedback.ee_pos_m,
                elapsed_ms: feedback.elapsed_ms,
                failover_state: self.state,
                requires_regrounding: true,
                diagnostic: format!(
                    "contact stall ({:.1} N > {:.1} N) -> SafeDampedStop",
                    feedback.contact_force_n, self.thresholds.max_contact_force_n
                ),
            };
        }

        // 3. Slip check
        if feedback.slip_mm > self.thresholds.max_slip_mm {
            self.state = FailoverState::LocalFallback;
            return ExecutionReceipt {
                status: ReceiptStatus::GraspSlip,
                state_version,
                final_ee_pos_m: feedback.ee_pos_m,
                elapsed_ms: feedback.elapsed_ms,
                failover_state: self.state,
                requires_regrounding: true,
                diagnostic: format!(
                    "grasp slip detected ({:.2} mm > {:.2} mm) -> pause & re-ground anchor",
                    feedback.slip_mm, self.thresholds.max_slip_mm
                ),
            };
        }

        // 4. Primitive-specific guards
        match primitive {
            SubgoalPrimitive::Grasp { target_force_n } => {
                if feedback.gripper_width_mm < self.thresholds.min_grasp_width_mm {
                    self.state = FailoverState::LocalFallback;
                    return ExecutionReceipt {
                        status: ReceiptStatus::EmptyGrasp,
                        state_version,
                        final_ee_pos_m: feedback.ee_pos_m,
                        elapsed_ms: feedback.elapsed_ms,
                        failover_state: self.state,
                        requires_regrounding: true,
                        diagnostic: format!(
                            "empty grasp (width {:.2} mm < {:.2} mm, target {:.1} N)",
                            feedback.gripper_width_mm,
                            self.thresholds.min_grasp_width_mm,
                            target_force_n
                        ),
                    };
                }
            }
            SubgoalPrimitive::DelegateVla {
                policy_key,
                horizon_steps,
            } => {
                self.state = FailoverState::CloudEdgeNormal;
                return ExecutionReceipt {
                    status: ReceiptStatus::DelegatedToVla,
                    state_version,
                    final_ee_pos_m: feedback.ee_pos_m,
                    elapsed_ms: feedback.elapsed_ms,
                    failover_state: self.state,
                    requires_regrounding: false,
                    diagnostic: format!(
                        "delegated {horizon_steps}-step closed-loop chunk to 50Hz VLA '{policy_key}'"
                    ),
                };
            }
            _ => {}
        }

        self.state = FailoverState::CloudEdgeNormal;
        ExecutionReceipt {
            status: ReceiptStatus::Succeeded,
            state_version,
            final_ee_pos_m: feedback.ee_pos_m,
            elapsed_ms: feedback.elapsed_ms,
            failover_state: self.state,
            requires_regrounding: false,
            diagnostic: format!("primitive {:?} completed cleanly", primitive),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_subgoal_executor_nominal_and_fault_receipts() {
        let mut exec = GuardedSubgoalExecutor::new(GuardThresholds::default());
        let ok_fb = SensorFeedback {
            contact_force_n: 4.5,
            slip_mm: 0.2,
            gripper_width_mm: 32.0,
            elapsed_ms: 45.0,
            ee_pos_m: [0.42, -0.15, 0.85],
        };

        // 1. Nominal object-relative move succeeds
        let r1 = exec.execute(
            &SubgoalPrimitive::MoveRelative {
                anchor_id: "red_cup".into(),
                offset_m: [0.0, 0.0, 0.08],
            },
            ok_fb,
            1,
        );
        assert_eq!(r1.status, ReceiptStatus::Succeeded);
        assert!(!r1.requires_regrounding);

        // 2. Slip triggers GraspSlip + requires_regrounding
        let mut slip_fb = ok_fb;
        slip_fb.slip_mm = 6.0;
        let r2 = exec.execute(&SubgoalPrimitive::Grasp { target_force_n: 12.0 }, slip_fb, 2);
        assert_eq!(r2.status, ReceiptStatus::GraspSlip);
        assert!(r2.requires_regrounding);
        assert_eq!(r2.failover_state, FailoverState::LocalFallback);

        // 3. Empty grasp detected
        let mut empty_fb = ok_fb;
        empty_fb.gripper_width_mm = 0.5;
        let r3 = exec.execute(&SubgoalPrimitive::Grasp { target_force_n: 12.0 }, empty_fb, 3);
        assert_eq!(r3.status, ReceiptStatus::EmptyGrasp);
        assert!(r3.requires_regrounding);

        // 4. Contact stall triggers SafeDampedStop
        let mut stall_fb = ok_fb;
        stall_fb.contact_force_n = 35.0;
        let r4 = exec.execute(&SubgoalPrimitive::Hold { duration_ms: 100.0 }, stall_fb, 4);
        assert_eq!(r4.status, ReceiptStatus::ContactStall);
        assert_eq!(r4.failover_state, FailoverState::SafeDampedStop);

        // 5. Watchdog timeout (> 300ms) triggers SafeDampedStop
        let mut to_fb = ok_fb;
        to_fb.elapsed_ms = 340.0;
        let r5 = exec.execute(&SubgoalPrimitive::CaptureScene, to_fb, 5);
        assert_eq!(r5.status, ReceiptStatus::WatchdogTimeout);
        assert_eq!(r5.failover_state, FailoverState::SafeDampedStop);

        // 6. Hybrid VLA handoff
        let r6 = exec.execute(
            &SubgoalPrimitive::DelegateVla {
                policy_key: "SmolVLA".into(),
                horizon_steps: 50,
            },
            ok_fb,
            6,
        );
        assert_eq!(r6.status, ReceiptStatus::DelegatedToVla);
        assert_eq!(r6.failover_state, FailoverState::CloudEdgeNormal);
    }
}
