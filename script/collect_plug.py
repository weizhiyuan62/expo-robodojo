"""Collect local perturbations of the ARX X5 plug task, using RoboDojo scoring."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from plug_rule import DOJO, ROOT, rollout, run

sys.path.insert(0, str(ROOT / "src"))


def tier(seed):
    # Each group of ten contains two easy, six medium and two wide scenes.
    return ("medium", "wide", "easy", "medium", "medium")[seed % 5]


def make_layout(seed, profile="pilot"):
    from scipy.spatial.transform import Rotation

    template = DOJO / "Assets/Eval_Layout/RoboDojo/arx_x5/0/plug_in_charger_0.json"
    scene = json.loads(template.read_text())
    rng = np.random.default_rng(seed)
    if profile == "left_xy":
        # Preserve the template yaw, table, light and object identities.
        for label, low, high in [("charger", [-.29,-.17], [-.22,-.12]),
                                 ("socket", [.21,-.145], [.265,-.095])]:
            scene["Rigid"][label][0]["default_pos"][:2] = rng.uniform(low, high).tolist()
        return scene
    if profile == "coverage":
        # Sample absolute XY and yaw independently, retaining the asset's small tilt.
        bounds = {
            "easy":   ((-.32, -.26, -.16, -.13), (.18, .23, -.15, -.115), 12),
            "medium": ((-.37, -.21, -.21, -.10), (.15, .27, -.15, -.075), 25),
            "wide":   ((-.42, -.14, -.25, -.10), (.15, .34, -.15, -.05), 30),
        }
        left, right, limit = bounds[tier(seed)]
        for label, (xmin, xmax, ymin, ymax) in zip(("charger", "socket"), (left, right)):
            obj = scene["Rigid"][label][0]
            obj["default_pos"][:2] = [rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)]
            rot = Rotation.from_quat(obj["default_ori"], scalar_first=True)
            delta = rng.uniform(-limit, limit) - rot.as_euler("xyz", degrees=True)[2]
            yaw = Rotation.from_euler("z", delta, degrees=True)
            obj["default_ori"] = (yaw * rot).as_quat(scalar_first=True).tolist()
        scene["Background"]["intensity"] = int(rng.integers(700, 1301))
        return scene

    for label in ("charger", "socket"):
        obj = scene["Rigid"][label][0]
        xy = np.array(obj["default_pos"][:2]) + rng.uniform([-0.035, -0.005], [0.035, 0.025])
        obj["default_pos"][:2] = xy.tolist()
        yaw = Rotation.from_euler("z", rng.uniform(-8, 8), degrees=True)
        rot = Rotation.from_quat(obj["default_ori"], scalar_first=True)
        obj["default_ori"] = (yaw * rot).as_quat(scalar_first=True).tolist()
    return scene


def record(env, arms, active, phase, obs, action):
    manager = env.robot_manager
    layout = env.scene_manager.layout_manager
    cameras = env.camera_manager
    sim = env.sim.unwrapped
    if not env.samples:
        env.metadata = dict(arm_order=[a.arm_name for a in arms], active_arm=active,
                            cameras=list(cameras.camera_names[0]), instruction=obs["instruction"],
                            physics_dt=float(sim.physics_dt), fps=float(env.obs_manager.collect_freq),
                            pose="world xyz metres + wxyz; link6", observation="before_action")
    data = dict(phase=phase, physics_step=int(sim._sim_step_counter))
    for label in ("charger", "socket"):
        pos, quat = layout.get_instance_pose(env_idx=0, label=label, relative=False)
        data[label] = np.r_[pos, quat]
    data["eef"] = [manager.get_real_endpose(a, is_relative=False)[0] for a in arms]
    data["target_eef"] = [action[a.arm_name.split("_")[0] + "_ee_pose"] for a in arms]
    data["grip_command"] = [action[manager.process_name(a.gripper_name)][0] for a in arms]
    data["grip_qpos"] = [manager.get_end_effector_real_val(a)[0] for a in arms]
    data["qpos"] = [manager.get_joint(a)[0] for a in arms]
    data["qvel"] = [manager.robot_key[manager.robot_list.index(a)].data.joint_vel[
        0, a.arm_joint_indices].cpu().numpy().copy() for a in arms]
    data["camera_to_world"] = [cameras.get_camera_extrinsics(i, 0) for i in range(cameras.num_cams)]
    data["K"] = [cameras.get_camera_intrinsics(i, 0) for i in range(cameras.num_cams)]
    env.samples.append(data)


def save(env, output, seed, result, index, started, profile):
    folder = output / f"seed_{seed:07d}.partial"
    folder.mkdir()
    rows = env.samples
    arrays = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    arrays["timestamp"] = (arrays["physics_step"] - arrays["physics_step"][0]) * env.metadata["physics_dt"]
    arrays["index"] = np.arange(len(rows))
    arrays["reward"] = np.zeros(len(rows), dtype=np.float32)
    arrays["reward"][-1] = float(result["success"])
    if any(not np.isfinite(v).all() for k, v in arrays.items() if k != "phase"):
        raise ValueError("Nonfinite trajectory")
    if np.any(np.diff(arrays["physics_step"]) <= 0):
        raise ValueError("Non-increasing simulation clock")
    np.savez_compressed(folder / "trajectory.npz", **arrays)
    (folder / "layout.json").write_text(json.dumps(make_layout(seed, profile), indent=2))
    for cam in env.metadata["cameras"]:
        video, = Path(env.save_dir).glob(f"episode_{index:07d}_{cam}_*.mp4")
        n = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(video)]))
        if n != len(rows):
            raise ValueError(f"{cam}: {n} frames for {len(rows)} actions")
        shutil.copyfile(video, folder / f"{cam}.mp4")
    summary = dict(seed=seed, steps=len(rows), success=bool(result["success"]), score=result["score"],
                   lift_m=float(np.max(arrays["charger"][:, 2]) - arrays["charger"][0, 2]),
                   seconds=round(time.monotonic()-started, 3))
    if "ik_status" in arrays:
        from expo_robodojo.envs.ik_trace import summarize_ik
        summary["ik"] = summarize_ik(arrays, env.metadata["arm_order"])
        env.metadata["ik_status_codes"] = {"-1": "not called", "0": "failed", "1": "solved"}
        env.metadata["ik_qpos_valid"] = "only where ik_status == 1"
        phases = {}
        for phase in dict.fromkeys(arrays["phase"].tolist()):
            mask = arrays["phase"] == phase
            phases[phase] = summarize_ik({k: arrays[k][mask] for k in (
                "index", "ik_status", "eef_error_mm", "eef_error_deg")}, env.metadata["arm_order"])
        (folder / "ik_by_phase.json").write_text(json.dumps(phases, indent=2))
    if "tip_in_hole_m" in arrays:
        summary["last_phase"] = str(arrays["phase"][-1])
        summary["final_tip_mm"] = (1000 * arrays["tip_in_hole_m"][-1]).round(2).tolist()
        idx = np.flatnonzero(arrays["phase"] == "insert")
        if idx.size:
            summary["insert_frames"] = [int(idx[0]), int(idx[-1])]
            summary["insert_pitch_deg"] = float(np.median(arrays["left_pitch_deg"][idx]))
            summary["insert_uv_depth"] = np.median(arrays["hole_uv_depth"][idx], axis=0).round(3).tolist()
            summary["pre_insert_xy_mm"] = float(np.linalg.norm(arrays["tip_in_hole_m"][idx[0], :2])*1000)
    # Rotate the holdout position so validation covers all tiers.
    split = "val" if seed % 10 == (seed // 10) % 10 else "train"
    summary.update(profile=profile, tier=tier(seed) if profile == "coverage" else profile,
                   split=split if summary["success"] else "failed",
                   reached_insert=bool(np.any(arrays["phase"] == "insert")))
    (folder / "annotation.json").write_text(json.dumps({**env.metadata, **summary}, indent=2))
    folder.rename(folder.with_suffix(""))
    with (output / "episodes.jsonl").open("a") as log:
        print(json.dumps(summary), file=log)
    print("Published", summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--profile", choices=["pilot", "coverage", "left_xy"], default="pilot")
    parser.add_argument("--policy", choices=["single", "handoff"], default="single")
    parser.add_argument("--pitch", type=float, default=30.)
    args, extra = parser.parse_known_args()
    sys.argv[1:] = extra
    if not 1 <= args.episodes <= 25:
        parser.error("choose 1 to 25 episodes per simulator launch")
    if args.policy == "handoff":
        from expo_robodojo.policy.charger import rollout as handoff
        if args.profile != "left_xy" or not 20 <= args.pitch <= 40:
            parser.error("handoff requires left_xy and a camera pitch of 20 to 40 degrees")
    output = Path(os.environ.get("PLUG_OUTPUT", ROOT / "storage/datasets/plug" / os.environ["ROBODOJO_RUN_ID"]))
    output.mkdir(parents=True, exist_ok=False)

    def configure(env):
        from expo_robodojo.envs.ik_trace import trace_ik
        trace_ik(env)
        seeds = list(range(args.seed, args.seed + args.episodes))
        manager = env.seed_manager
        manager.seed_list = seeds
        manager.idx, manager.ed_idx = 0, len(seeds)
        manager.get_seed_scene_info = lambda seed: make_layout(seed, args.profile)
        # RoboDojo normally appends one extra video frame after terminal actions.
        stream = env._stream_vision
        env._stream_vision = lambda i, frame: None if env.end_flag[i] else stream(i, frame)
        if args.policy == "handoff":
            env.eval_one_episode = lambda: handoff(env, record, args.pitch)
        else:
            env.eval_one_episode = lambda: rollout(env, record)
        evaluate = env.run_eval

        def collect():
            started = time.monotonic()
            env.samples = []
            index = len(env.eval_result["details"])
            seed = int(env.env_seeds[0])
            evaluate()
            if env.samples and index in env.eval_result["details"]:
                env.metadata.update(policy=args.policy, requested_pitch_deg=args.pitch if args.policy == "handoff" else None)
                save(env, output, seed, env.eval_result["details"][index], index, started, args.profile)

        env.run_eval = collect

    run(args.episodes, configure)
    rows = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    print("Official successes:", sum(r["success"] for r in rows), "/", len(rows), flush=True)
    if len(rows) != args.episodes:
        raise RuntimeError("Incomplete run; inspect unstable or skipped episodes")


if __name__ == "__main__":
    main()
