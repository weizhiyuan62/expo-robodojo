"""Privileged X5 handoff. World from link6, metres, scalar-first quaternion."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def matrix(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:], scalar_first=True).as_matrix()
    T[:3, 3] = p[:3]
    return T


def shift(T, xyz):
    out = T.copy()
    out[:3, 3] += xyz
    return out


def viewing_wrist(hole, mount, pitch=30):
    # OpenGL camera looks along -Z, with +Y up. Approach from left/front.
    a, b = np.deg2rad([pitch, 18])
    forward = np.array([np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), -np.sin(a)])
    right = np.array([np.sin(b), -np.cos(b), 0.])
    camera = np.eye(4)
    camera[:3, :3] = np.column_stack((right, np.cross(right, forward), -forward))
    camera[:3, 3] = hole - .30 * forward
    return camera @ np.linalg.inv(mount)


def rollout(env, record, pitch=30):
    robot = env.robot_manager
    layout = env.scene_manager.layout_manager
    arms = sorted((a for a in robot.robot_list if a.type == "target"), key=lambda a: a.arm_name)
    assert [a.arm_name for a in arms] == ["left_arm", "right_arm"]
    cam = env.camera_manager
    ci = list(cam.camera_names[0]).index("cam_left_wrist")

    def wrist(i):
        return matrix(robot.get_real_endpose(arms[i], is_relative=False)[0])

    def obj(label):
        p, q = layout.get_instance_pose(env_idx=0, label=label, relative=False)
        return matrix(np.r_[p, q])

    home = [wrist(0), wrist(1)]
    mount = np.linalg.solve(home[0], cam.get_camera_extrinsics(ci, 0))
    start_plug = obj("charger")
    meta = layout.get_instance_metadata
    insert = matrix(meta(env_idx=0, label="charger")["active"]["functional"]["insert"]["frame"][0])
    # Middle socket, 180 degree option keeps the right wrist near its expert orientation.
    center = matrix(meta(env_idx=0, label="socket")["passive"]["support"]["socket/1"]["center"][1])
    targets, grip = home.copy(), [1., 1.]

    def move(phase, steps, left=None, right=None, lg=None, rg=None):
        # Interpolate from the last command. A holding arm never chases measured noise.
        ends = [targets[0] if left is None else left, targets[1] if right is None else right]
        openings = [grip[0] if lg is None else lg, grip[1] if rg is None else rg]
        rotations = [Slerp([0, 1], Rotation.from_matrix([a[:3,:3], b[:3,:3]]))
                     for a, b in zip(targets, ends)]
        for u in np.arange(1, steps + 1) / steps:
            if env.end_flag[0]:
                return
            t = u*u*(3 - 2*u)
            action = {}
            for i, side in enumerate(("left", "right")):
                pos = (1-t)*targets[i][:3,3] + t*ends[i][:3,3]
                action[side+"_ee_pose"] = np.r_[pos, rotations[i](t).as_quat(scalar_first=True)]
                action[robot.process_name(arms[i].gripper_name)] = [(1-t)*grip[i] + t*openings[i]]
            obs = env.get_obs()
            record(env, arms, "both", phase, obs, action)
            row = env.samples[-1]
            hole = matrix(row["socket"]) @ center
            tip = matrix(row["charger"]) @ insert
            row["tip_in_hole_m"] = np.linalg.solve(hole, tip)[:3, 3]
            camera = row["camera_to_world"][ci]
            ray = np.linalg.solve(camera, hole[:,3])[:3] * [1, -1, -1]
            pixel = row["K"][ci] @ ray
            row["hole_uv_depth"] = np.r_[pixel[:2] / max(ray[2], 1e-8), ray[2]]
            row["left_pitch_deg"] = np.degrees(np.arcsin(np.clip(camera[2,2], -1, 1)))
            env.take_action(action)
        targets[:], grip[:] = ends, openings
        print(phase, "tip offset mm", np.round(row["tip_in_hole_m"]*1000, 2),
              "hole uv,z", np.round(row["hole_uv_depth"], 3), flush=True)

    # Link6 offsets estimated from demo 27. Left pinches the housing at an angle.
    grasp = start_plug @ matrix([0, -.066, .1381, *Rotation.from_euler(
        "ZY", [90, 60], degrees=True).as_quat(scalar_first=True)])
    move("approach", 23, left=shift(grasp, -.08*grasp[:3,0]))
    move("lower", 15, left=grasp)
    move("grasp", 10, lg=.36)
    move("lift", 20, left=shift(grasp, [0,0,.106]))
    if obj("charger")[2,3] - start_plug[2,3] < .035:
        print("Failed left lift", flush=True)
        return
    handoff = matrix([-.1531,-.10,1.024, .92388,0,.38268,0])
    move("present", 34, left=handoff)
    move("settle", 4)
    receive = obj("charger") @ matrix([0,.1837,-.0006, .707107,0,0,-.707107])
    move("approach_right", 26, right=shift(receive, -.06*receive[:3,0]))
    move("receive", 12, right=receive)
    move("close_right", 10, rg=.36)
    move("open_left", 10, lg=1.)
    clear = shift(handoff, [-.045,0,.045])
    move("clear", 10, left=clear)
    move("separate", 10, right=shift(receive, [.055,0,.02]))
    if np.linalg.norm((obj("charger") @ np.array([0,.1837,-.0006,1]))[:3] - wrist(1)[:3,3]) > .025:
        print("Failed handoff", flush=True)
        return

    def insertion_goal():
        wrist_to_tip = np.linalg.solve(wrist(1), obj("charger") @ insert)
        return obj("socket") @ center @ np.linalg.inv(wrist_to_tip)

    goal = insertion_goal()
    move("transport", 37, right=shift(goal, [0,0,.09]))
    if obj("charger")[2,3] - start_plug[2,3] < .045:
        print("Dropped during transport", flush=True)
        return
    view = viewing_wrist((obj("socket") @ center)[:3,3], mount, pitch)
    move("observe", 26, left=view)
    move("steady", 5)
    # Re-estimate slip once in free space. Never chase noisy contacts.
    goal = insertion_goal()
    move("align", 30, right=shift(goal, [0,0,.022]))
    move("insert", 28, right=goal)
    move("seat", 6)
    move("release", 11, rg=1.)
    move("retract", 20, right=shift(goal, [0,0,.085]), left=clear)
    move("return", 38, left=home[0], right=home[1])
    move("home", 5)
