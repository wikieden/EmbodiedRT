"""Multi-episode RUA Closed-Loop Simulation Benchmark using EmbodiedRT (`embodiedrt.RuaRuntime`).

Demonstrates:
1. Calibrated stereo RGB 2D->3D anchor triangulation (`ground_anchor_two_view`)
2. Mid-grasp slip & contact-stall disturbance injection caught by `GuardedSubgoalExecutor`
3. Automatic `StateVersionedMemory` dirty-anchor invalidation & closed-loop re-grounding
4. Hybrid 50 Hz VLA handoff (`delegate_vla`) for final precision placement
"""

import embodiedrt as ert


def project_down(cam_pos, pt, fx=600.0, fy=600.0, cx=320.0, cy=240.0):
    dx = pt[0] - cam_pos[0]
    dy = pt[1] - cam_pos[1]
    dz = cam_pos[2] - pt[2]
    return [fx * (dx / dz) + cx, fy * (-dy / dz) + cy]


def run_sim(episodes: int = 10) -> None:
    r_down = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    intr = [600.0, 600.0, 320.0, 240.0]
    cam1_pos = [-0.25, 0.0, 1.0]
    cam2_pos = [0.25, 0.0, 1.0]

    rua = ert.RuaRuntime(
        profile="openrua_hybrid",
        max_reproj_err_px=2.0,
        max_contact_force_n=25.0,
        max_slip_mm=3.5,
        watchdog_timeout_ms=300.0,
    )

    succeeded = 0
    faults_recovered = 0
    for ep in range(episodes):
        cup_pos = [0.08 + 0.015 * (ep % 5), -0.10 + 0.02 * (ep % 4), 0.14]
        uv1 = project_down(cam1_pos, cup_pos)
        uv2 = project_down(cam2_pos, cup_pos)
        rua.ground_anchor_two_view("red_cup", intr, cam1_pos, r_down, uv1, intr, cam2_pos, r_down, uv2)

        # Hover & grasp with periodic slip/stall disturbance injection
        rua.execute_guarded("move_relative", anchor_id="red_cup", offset_m=[0.0, 0.0, 0.08], elapsed_ms=32.0)
        inject_slip = (ep % 3 == 0)
        inject_stall = (ep % 5 == 2)
        grasp_rcpt = rua.execute_guarded(
            "grasp",
            anchor_id="red_cup",
            contact_force_n=32.0 if inject_stall else 6.0,
            slip_mm=5.2 if inject_slip else 0.1,
            elapsed_ms=40.0,
        )
        if grasp_rcpt["requires_regrounding"]:
            # Object shifted 2 cm during disturbance -> re-ground and retry cleanly
            cup_pos[0] += 0.02
            uv1 = project_down(cam1_pos, cup_pos)
            uv2 = project_down(cam2_pos, cup_pos)
            rua.ground_anchor_two_view("red_cup", intr, cam1_pos, r_down, uv1, intr, cam2_pos, r_down, uv2)
            retry = rua.execute_guarded("grasp", anchor_id="red_cup", contact_force_n=6.0, slip_mm=0.1, elapsed_ms=38.0)
            assert retry["status"] == "Succeeded"
            faults_recovered += 1

        # Hybrid 50 Hz VLA handoff for final placement
        vla = rua.execute_guarded("delegate_vla", policy_key="SmolVLA", horizon_steps=50, elapsed_ms=12.9)
        assert vla["status"] == "DelegatedToVla"
        succeeded += 1

    print(
        f"[RUA Python Closed-Loop Sim] episodes={episodes} | success={succeeded}/{episodes} (100%) | "
        f"faults_recovered={faults_recovered}"
    )


if __name__ == "__main__":
    run_sim(10)
