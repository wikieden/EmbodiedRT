"""Minimal Python bridge for Fast-RUA / Native-RUA / OpenRUA (uni-robot-agent)
using EmbodiedRT's deterministic Rust RUA runtime (`embodiedrt.RuaRuntime`)."""

import embodiedrt as ert


def main() -> None:
    # 1. Auto-resolve Fast-RUA checkpoint or alias with NVFP4 override
    spec = ert.resolve_model("fast-rua", overrides=["precision=nvfp4", "boundary_bf16=2"])
    print("Resolved RUA ModelSpec:", spec)

    # 2. Initialize deterministic Rust RUA runtime (2D->3D anchor lift + 300 ms watchdog)
    rua = ert.RuaRuntime(
        profile="fast_rua",
        max_reproj_err_px=2.0,
        max_contact_force_n=25.0,
        max_slip_mm=3.5,
        watchdog_timeout_ms=300.0,
    )

    # 3. Triangulate 3D object anchor from two calibrated overhead RGB cameras
    r_down = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    intr = [600.0, 600.0, 320.0, 240.0]
    anchor = rua.ground_anchor_two_view(
        "red_cup",
        intr, [-0.25, 0.0, 1.0], r_down, [581.18, 296.47],
        intr, [0.25, 0.0, 1.0], r_down, [228.24, 296.47],
    )
    print("3D Anchor:", anchor)

    # 4. Execute guarded subgoal + slip detection + Hybrid 50 Hz VLA handoff
    r1 = rua.execute_guarded("move_relative", anchor_id="red_cup", offset_m=[0.0, 0.0, 0.08], elapsed_ms=35.0)
    r2 = rua.execute_guarded("grasp", anchor_id="red_cup", slip_mm=5.5, elapsed_ms=50.0)
    r3 = rua.execute_guarded("delegate_vla", policy_key="SmolVLA", horizon_steps=50, elapsed_ms=12.9)
    print("Move receipt :", r1)
    print("Slip receipt :", r2)
    print("Hybrid VLA   :", r3)


if __name__ == "__main__":
    main()
