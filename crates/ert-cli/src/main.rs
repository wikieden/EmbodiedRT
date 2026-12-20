//! `embodiedrt` CLI: demo | audit | plan | inspect <safetensors>
use ert_orchestrator::default_thor_groot2_isaac_plan;
use ert_paradigms::{FlowActionExpertRunner, SafetensorsArchive};
use ert_parity::{
    RlGateThresholds, audit_layer_stack, check_layer_parity, evaluate_gaussian_action_policy_rl_gate,
    evaluate_rl_logprob_trajectory, rl_mismatch_ratio,
};
use ert_realtime::AsyncRtcQueue;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "demo".to_string());
    match cmd.as_str() {
        "demo" => {
            println!("=== EmbodiedRT v0.1 (Pure Rust) · End-to-End Mini Closed-Loop Demo ===");
            let mut runner = FlowActionExpertRunner::new(16, 4);
            let pixels = [120_u8, 135, 140, 128, 150, 160];
            let (ref_chunk, hit1) = runner.infer_chunk("pick_red_cup", &pixels, 0.0);
            let (fp8_chunk, hit2) = runner.infer_chunk("pick_red_cup", &pixels, 1e-3);
            let parity = check_layer_parity(&ref_chunk, &fp8_chunk, 30.0);

            println!("1. Prefix Cache: frame1_hit={hit1}, frame2_hit={hit2}");
            println!(
                "2. Parity Gate : SNR={:.1} dB, cos={:.6}, passed={}",
                parity.snr_db, parity.cosine_sim, parity.passed
            );

            let mut rtc = AsyncRtcQueue::new(3, 300.0);
            rtc.push_chunk(&ref_chunk, 2, 0.0);
            let a0 = rtc.pop_control_step(20.0);
            let timeout = rtc.pop_control_step(350.0);
            println!("3. Async RTC   : 20ms_action={a0:?}, 350ms_watchdog={timeout:?} ({:?})", rtc.state);
        }
        "audit" => {
            let args: Vec<String> = std::env::args().collect();
            if args.len() >= 4 {
                let ref_path = &args[2];
                let cand_path = &args[3];
                let action_dim: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);
                let policy_std: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.5);
                let read_f32 = |p: &str| -> Vec<f32> {
                    let bytes = std::fs::read(p).unwrap_or_else(|e| {
                        eprintln!("Failed to read {p}: {e}");
                        std::process::exit(1);
                    });
                    bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                };
                let ref_a = read_f32(ref_path);
                let cand_a = read_f32(cand_path);
                let parity = check_layer_parity(&ref_a, &cand_a, 30.0);
                let rl = evaluate_gaussian_action_policy_rl_gate(
                    &ref_a,
                    &cand_a,
                    &ref_a,
                    action_dim,
                    policy_std,
                    &RlGateThresholds::default(),
                );
                println!("=== EmbodiedRT Action Parity & GRPO/PPO RL Gate ===");
                println!(
                    "  Layer Parity : SNR={:.2} dB, cos={:.6}, max_abs={:.5} -> {}",
                    parity.snr_db,
                    parity.cosine_sim,
                    parity.max_abs_diff,
                    if parity.passed { "PASS" } else { "FAIL" }
                );
                println!(
                    "  RL Policy Gate (H={}, D={}, sigma={:.2}): seq_ratio={:.4}, mean_kl={:.3e}, max_kl={:.3e} (step {}) -> {}",
                    rl.seq_len,
                    action_dim,
                    policy_std,
                    rl.seq_importance_ratio,
                    rl.mean_step_kl,
                    rl.max_step_kl,
                    rl.worst_step_index,
                    if rl.passed { "PASS" } else { "BLOCKED" }
                );
                if !parity.passed || !rl.passed {
                    std::process::exit(2);
                }
                return;
            }

            let th = RlGateThresholds::default();
            println!("=== EmbodiedRT Parity & GRPO/PPO RL Mismatch Audit ===");
            println!(
                "  Formula check: T=64, dlogp=0.002 -> ratio={:.2} (OK) | dlogp=0.015 -> ratio={:.2} (BREAKS PPO CLIP 1.20!)",
                rl_mismatch_ratio(64, 0.002),
                rl_mismatch_ratio(64, 0.015)
            );
            let tr_lp: Vec<f64> = (0..64).map(|t| -2.0 - 0.01 * (t as f64)).collect();
            let ro_ok: Vec<f64> = tr_lp.iter().map(|&x| x - 0.001).collect();
            let ro_bad: Vec<f64> = tr_lp.iter().map(|&x| x - 0.015).collect();
            let r_ok = evaluate_rl_logprob_trajectory(&tr_lp, &ro_ok, &th);
            let r_bad = evaluate_rl_logprob_trajectory(&tr_lp, &ro_bad, &th);
            println!(
                "  GRPO/PPO Gate (aligned): ratio={:.4}, mean_kl={:.2e}, passed={}",
                r_ok.seq_importance_ratio, r_ok.mean_step_kl, r_ok.passed
            );
            println!(
                "  GRPO/PPO Gate (drifted): ratio={:.4}, mean_kl={:.2e}, breaks_ppo_clip={}, passed={}",
                r_bad.seq_importance_ratio, r_bad.mean_step_kl, r_bad.breaks_ppo_clip, r_bad.passed
            );
            let stack = audit_layer_stack(
                &[
                    ("layers.0.norm", &[1.0, 2.0, 3.0, 4.0], &[1.001, 2.001, 2.999, 4.001]),
                    ("layers.17.adarms", &[1.0, 2.0, 3.0, 4.0], &[1.4, 2.5, 2.1, 3.2]),
                ],
                30.0,
            );
            println!(
                "  Layer Stack  : {}/{} passed, worst_layer={} ({:.2} dB)",
                stack.total_layers - stack.failing_layers.len(),
                stack.total_layers,
                stack.failing_layers[0].layer_name,
                stack.failing_layers[0].report.snr_db
            );
        }
        "plan" => {
            println!("=== EmbodiedRT Heterogeneous Placement Plan (Jetson Thor + Isaac ROS + GR00T 2) ===");
            for svc in default_thor_groot2_isaac_plan() {
                println!("  {:<28} | {:<15?} | {:?}", svc.name, svc.tier, svc.target);
            }
        }
        "inspect" => {
            let path = std::env::args().nth(2).unwrap_or_else(|| {
                eprintln!("Usage: embodiedrt inspect <path/to/model.safetensors>");
                std::process::exit(1);
            });
            let archive = SafetensorsArchive::from_file(&path).unwrap_or_else(|e| {
                eprintln!("Failed to open {path}: {e}");
                std::process::exit(1);
            });
            let metas = archive.list_tensors().unwrap();
            let total_params: usize = metas.iter().map(|m| m.num_elems).sum();
            println!(
                "=== Safetensors Inspect: {path} ({} tensors, {:.2}M params) ===",
                metas.len(),
                total_params as f64 / 1e6
            );
            for m in metas.iter().take(12) {
                println!("  {:<64} | {:<4} | {:?}", m.name, m.dtype, m.shape);
            }
        }
        _ => println!("Usage: embodiedrt [demo | audit | plan | inspect <safetensors>]"),
    }
}
