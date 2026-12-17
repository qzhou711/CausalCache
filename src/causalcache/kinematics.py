"""Forward kinematics of the RoboTwin ALOHA-AgileX arms, from commanded joint actions."""
from pathlib import Path

import numpy as np
import sapien
import yaml

ROBOT = Path("third_party/RoboTwin/assets/embodiments/aloha-agilex")


class Kinematics:
    def __init__(self, robot=ROBOT):
        robot = Path(robot)
        if not (robot / "config.yml").is_file():
            raise FileNotFoundError(f"{robot}/config.yml: download the RoboTwin assets first")
        self.cfg = yaml.safe_load((robot / "config.yml").read_text())
        self.scene = sapien.Scene()
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        self.robot = loader.load(str(robot / self.cfg["urdf_path"]))
        self.pin = self.robot.create_pinocchio_model()
        names = [j.name for j in self.robot.get_active_joints()]
        self.arm_indices = [[names.index(n) for n in side] for side in self.cfg["arm_joints_name"]]
        self.grip_indices = [[names.index(g["base"])] + [names.index(m[0]) for m in g["mimic"]]
                             for g in self.cfg["gripper_name"]]
        joints = [self.robot.find_joint_by_name(n) for n in self.cfg["ee_joints"]]
        links = self.robot.get_links()
        self.ee = [(links.index(j.get_child_link()), j.get_pose_in_child()) for j in joints]
        root = self.cfg["robot_pose"][0]
        quat = np.asarray(root[3:], float)
        self.root = sapien.Pose(root[:3], quat / np.linalg.norm(quat))
        self.tool = (np.asarray(self.cfg["global_trans_matrix"]) @ np.asarray(self.cfg["delta_matrix"])
                     @ np.array([self.cfg["gripper_bias"], 0, 0]))

    def tcp_poses(self, action, world=False):
        """Both commanded TCP poses: positions (2, 3) and rotation matrices (2, 3, 3)."""
        q = np.zeros(self.robot.dof)
        lo, hi = self.cfg["gripper_scale"]
        for arm, offset in enumerate((0, 7)):
            q[self.arm_indices[arm]] = action[offset:offset + 6]
            q[self.grip_indices[arm]] = lo + (hi - lo) * np.clip(action[offset + 6], 0, 1)
        self.pin.compute_forward_kinematics(q)
        positions, rotations = [], []
        for index, local in self.ee:
            pose = self.pin.get_link_pose(index) * local
            if world:
                pose = self.root * pose
            rotation = pose.to_transformation_matrix()[:3, :3]
            positions.append(pose.p + rotation @ self.tool)
            rotations.append(rotation)
        return np.asarray(positions), np.asarray(rotations)

    def gripper_apertures(self, action):
        lo, hi = self.cfg["gripper_scale"]
        return 2 * (hi - lo) * np.clip(np.asarray(action)[[6, 13]], 0, 1)
