//! `embodiedrt` CLI: demo | audit | plan | inspect <safetensors>
use ert_orchestrator::default_thor_groot2_isaac_plan;
use ert_paradigms::{FlowActionExpertRunner, SafetensorsArchive};
use ert_parity::{check_layer_parity, rl_mismatch_ratio};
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
            println!("=== EmbodiedRT Parity & RL Mismatch Audit ===");
            println!("RL T=64, dlogp=0.002 (aligned) -> ratio = {:.2} (OK)", rl_mismatch_ratio(64, 0.002));
            println!("RL T=64, dlogp=0.015 (FP8 drift) -> ratio = {:.2} (BREAKS PPO CLIP 1.20!)", rl_mismatch_ratio(64, 0.015));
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
