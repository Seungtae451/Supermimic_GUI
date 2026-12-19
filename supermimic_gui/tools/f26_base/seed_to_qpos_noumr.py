"""SOMA seed CSV -> UMR-layout qpos NPZ without a UMR reference: joint names from the v10 MJCF hinge order.
Usage: seed_to_qpos_noumr.py ROBOT_XML SEED.csv OUT.npz"""
import csv
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

xml, seed, out = sys.argv[1:4]
model = mujoco.MjModel.from_xml_path(xml)
names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
rows = list(csv.reader(open(seed)))
header, v = rows[0], np.array(rows[1:], float)
assert set(header[7:]) == set(names) and len(names) == 26 and np.array_equal(v[:, 0], np.arange(len(v)))
q = np.zeros((len(v), 33))
q[:, :3] = v[:, 1:4] / 100
q[:, 3:7] = Rotation.from_euler("xyz", v[:, 4:7], degrees=True).as_quat(scalar_first=True)
q[:, 7:] = np.radians(v[:, [header.index(n) for n in names]])
assert np.isfinite(q).all()
np.savez_compressed(out, qpos=q.astype(np.float32), fps=np.array([30.], np.float32), frame_ids=np.arange(len(v), dtype=np.int32),
                    robot_xml=np.asarray(xml), robot_name=np.asarray("humanoid_v10"), robot_joint_names=np.asarray(names, dtype=object),
                    soma_seed_csv=np.asarray(seed))
