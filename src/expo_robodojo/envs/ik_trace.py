"""Single-env diagnostics for RoboDojo's existing EEF action path."""
import numpy as np
from scipy.spatial.transform import Rotation


def trace_ik(env):
    """Install once on the collector's private env. Never run a second solve."""
    manager = env.robot_manager
    solve, step = manager.solve_ik, env.take_action
    results = {}

    def solve_ik(target_pose, env_idx, robot, *args, **kwargs):
        result = solve(target_pose, env_idx, robot, *args, **kwargs)
        if env_idx == 0:
            results[robot.arm_name] = result
        return result

    def take_action(action):
        results.clear()
        value = step(action)
        if not getattr(env, "samples", None):
            return value
        row = env.samples[-1]
        names = env.metadata["arm_order"]
        arms = {a.arm_name: a for a in manager.robot_list if a.type == "target"}
        # -1 = no solver call, 0 = solver failed, 1 = solved. Mask joint targets by status.
        status = np.full(len(names), -1, dtype=np.int8)
        joints = np.zeros_like(row["qpos"], dtype=float)
        for i, name in enumerate(names):
            if name in results:
                result = results[name]
                status[i] = int(result["status"] == "Success")
                env.metadata.setdefault("ik_joint_names", {})[name] = list(result["joint_names"])
                if status[i] == 1:
                    joints[i] = result["joint_value"]
        actual = np.stack([manager.get_real_endpose(arms[n], is_relative=False)[0] for n in names])
        target = np.asarray(row["target_eef"])
        mm = np.linalg.norm(actual[:, :3] - target[:, :3], axis=1) * 1000
        desired = Rotation.from_quat(target[:, 3:], scalar_first=True)
        measured = Rotation.from_quat(actual[:, 3:], scalar_first=True)
        deg = np.rad2deg((desired.inv() * measured).magnitude())
        row.update(ik_status=status, ik_qpos=joints, eef_after=actual,
                   eef_error_mm=mm, eef_error_deg=deg)
        for i, name in enumerate(names):
            if status[i] != 1 or mm[i] > 5 or deg[i] > 3:
                state = {-1: "NOT_CALLED", 0: "FAIL", 1: "OK"}[status[i]]
                print(f"[IK] seed={env.env_seeds[0]} step={len(env.samples)-1} "
                      f"phase={row['phase']} {name} solve={state} "
                      f"after={mm[i]:.2f}mm/{deg[i]:.2f}deg", flush=True)
        return value

    manager.solve_ik = solve_ik
    env.take_action = take_action


def summarize_ik(data, names):
    summary = {}
    for i, name in enumerate(names):
        status = data["ik_status"][:, i]
        mm, deg = data["eef_error_mm"][:, i], data["eef_error_deg"][:, i]
        failures = np.flatnonzero(status == 0)
        summary[name] = dict(
            failed=len(failures), not_called=int((status == -1).sum()),
            first_fail_step=int(data["index"][failures[0]]) if failures.size else None,
            solved_large_error=int(((status == 1) & ((mm > 5) | (deg > 3))).sum()),
            max_mm=float(mm.max()), max_deg=float(deg.max()),
        )
    return summary
