"""C0 gait statistics of a play.py dump, context/quadruped_copt_gait_improvement.md section 7.1.

Usage: python3 c0_stats.py <replay dir holding data/42_<cond>/dump.npy> <cond> <design MJCF>

Foot positions are recovered in the trunk frame by MuJoCo forward kinematics of the replayed design's own MJCF
from the logged joint angles, the dump carrying no foot position channel. Contact is the foot contact force norm
above 1 N. Steps within 1 s after any reset and environments that terminate are excluded.
"""
import sys, json
import numpy as np, mujoco

ddir, cond, xml = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(f"{ddir}/data/42_{cond}/dump.npy", allow_pickle=True).item()
dt = d["step_dt"]
q = d["joint_positions"]                       # (T, N, 12)
T, N, J = q.shape
jn = d["joint_names"]
q0 = np.array(d["default_joint_pos"])
q0 = q0[0] if q0.ndim == 2 else q0

m = mujoco.MjModel.from_xml_path(xml); md = mujoco.MjData(m)
legs = ["FR", "FL", "RR", "RL"]
qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in jn]
fid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"foot_{l}_Link") for l in legs]
tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
# foot order of the dump's contact channels
fnames = d["feet_names"]
forder = [fnames.index(f"foot_{l}_Link") for l in legs]

# valid mask, a step at least 1 s after the last reset, in an environment that never terminates
dones = d["episode_dones"].astype(bool)
term = d["episode_terminated"].astype(bool)
valid = np.ones((T, N), bool)
since = np.full(N, 0)
for t in range(T):
    since = np.where(dones[t], 0, since + 1)
    valid[t] = since * dt >= 1.0
valid[: int(1.0 / dt)] = False
good_env = ~term.any(axis=0)
valid &= good_env[None]

# forward kinematics, subsample every 2nd step for speed
idx = np.arange(0, T, 2)
pos = np.zeros((len(idx), N, 4, 3))
for a, t in enumerate(idx):
    for e in range(N):
        md.qpos[:] = 0; md.qpos[3] = 1.0  # free root at origin, identity
        for k in range(J):
            md.qpos[qadr[k]] = q[t, e, k]
        mujoco.mj_kinematics(m, md)
        R = md.xmat[tid].reshape(3, 3)
        pos[a, e] = (md.xpos[fid] - md.xpos[tid]) @ R
v = valid[idx]
front_w = pos[:, :, 1, 1] - pos[:, :, 0, 1]   # FL y - FR y
rear_w = pos[:, :, 3, 1] - pos[:, :, 2, 1]
# nominal width at default pose
md.qpos[:] = 0; md.qpos[3] = 1.0
for k in range(J):
    md.qpos[qadr[k]] = q0[k]
mujoco.mj_kinematics(m, md)
R = md.xmat[tid].reshape(3, 3)
nom = (md.xpos[fid] - md.xpos[tid]) @ R
# abduction axis lateral positions, the torque free width
ax = []
for l in legs:
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_hip_joint")
    ax.append(md.xanchor[j][1] - md.xpos[tid][1])

# signed abduction deviation, positive outward, from the lateral foot motion it produces
ab = [jn.index(f"{l}_hip_joint") for l in legs]
dev = q[:, :, ab] - q0[ab]
# determine sign empirically: d(lateral offset outward)/d(q) per leg by finite difference at default
sgn = []
for i, l in enumerate(legs):
    md.qpos[:] = 0; md.qpos[3] = 1.0
    for k in range(J):
        md.qpos[qadr[k]] = q0[k]
    md.qpos[qadr[ab[i]]] += 0.01
    mujoco.mj_kinematics(m, md)
    y = (md.xpos[fid[i]] - md.xpos[tid]) @ md.xmat[tid].reshape(3, 3)
    sgn.append(np.sign((y[1] - nom[i, 1]) * np.sign(nom[i, 1])))
out_dev = dev * np.array(sgn)

# contact, cadence, swing, duty factor
F = np.linalg.norm(d["feet_contact_forces"], axis=-1)[:, :, forder]  # (T, N, 4)
c = F > 1.0
td = (~c[:-1]) & c[1:]
lo = c[:-1] & (~c[1:])
vv = valid[1:]
secs = vv.sum() * dt  # env-seconds
td_rate = (td & vv[..., None]).sum(axis=(0, 1)) / secs
duty = (c[1:] & vv[..., None]).sum(axis=(0, 1)) / vv.sum()
swings = []
for e in range(N):
    for f in range(4):
        start = None
        for t in range(1, T):
            if lo[t - 1, e, f]:
                start = t
            elif td[t - 1, e, f] and start is not None:
                if valid[start, e]:
                    swings.append((t - start) * dt)
                start = None
swings = np.array(swings)
nfeet = c.sum(-1)
fv = valid
vel = d["base_linear_velocity"]
out = {
    "cond": cond, "envs_kept": int(good_env.sum()), "env_seconds": round(float(secs), 1),
    "nominal_width_front": round(float(nom[1, 1] - nom[0, 1]), 4),
    "nominal_width_rear": round(float(nom[3, 1] - nom[2, 1]), 4),
    "torque_free_width": round(float(ax[1] - ax[0]), 4),
    "front_width_mean": round(float(front_w[v].mean()), 4), "front_width_p5": round(float(np.percentile(front_w[v], 5)), 4),
    "rear_width_mean": round(float(rear_w[v].mean()), 4), "rear_width_p5": round(float(np.percentile(rear_w[v], 5)), 4),
    "abad_outward_dev_mean_per_leg": [round(float(out_dev[..., i][valid].mean()), 4) for i in range(4)],
    "abad_abs_dev_mean_per_leg": round(float(np.abs(dev)[valid].mean()), 4),
    "touchdowns_per_s_per_foot": [round(float(x), 3) for x in td_rate],
    "duty_factor": [round(float(x), 3) for x in duty],
    "swing_s_median": round(float(np.median(swings)), 4) if len(swings) else None,
    "swing_s_p10_p90": [round(float(np.percentile(swings, 10)), 4), round(float(np.percentile(swings, 90)), 4)] if len(swings) else None,
    "swings_below_0.15s": round(float((swings < 0.15).mean()), 3) if len(swings) else None,
    "frac_steps_all4_air": round(float(((nfeet == 0) & fv).sum() / fv.sum()), 4),
    "frac_steps_2_loaded": round(float(((nfeet == 2) & fv).sum() / fv.sum()), 4),
    "fwd_speed_mean": round(float(vel[..., 0][valid].mean()), 4),
    "lat_speed_rms": round(float(np.sqrt((vel[..., 1][valid] ** 2).mean())), 4),
    "roll_pitch_rate_rms": round(float(np.sqrt((d["base_angular_velocity"][..., :2][valid] ** 2).sum(-1).mean())), 4),
    "tilt_rms_deg": round(float(np.degrees(np.arcsin(np.sqrt((d["base_projected_gravity"][..., :2][valid] ** 2).sum(-1).mean())))), 3),
    "abs_power_W": round(float(np.abs(d["joint_powers"]).sum(-1)[valid].mean()), 2),
}
print(json.dumps(out, indent=1))
