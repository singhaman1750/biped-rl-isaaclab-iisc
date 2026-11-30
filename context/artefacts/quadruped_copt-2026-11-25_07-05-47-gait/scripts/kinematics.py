"""Abduction geometry of every generation 6 design of run quadruped_copt/2026-11-25_07-05-47 at q = 0, MuJoCo FK.
dy: lateral offset of the RL foot outboard of its abduction axis, h: its depth below the axis, theta_free: inward
abduction placing the foot beneath the axis, width_free: the stance width there, tau_static: quarter weight times dy,
price_per_cm: L1 price at weight 0.5 of one centimetre of inward foot travel. Needs pandas (PYTHONPATH=/ws/scratch/pylib)."""
import glob, mujoco, numpy as np, pandas as pd
R = '/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-11-25_07-05-47'
df = pd.read_csv(R + '/designs/design_parameters_2399.csv')
rows = []
for i, x in enumerate(sorted(glob.glob(R + '/copt_usds/gen_0006/individual_*.xml'))):
    m = mujoco.MjModel.from_xml_path(x); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    a = d.xanchor[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'RL_hip_joint')]
    f = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'foot_RL_Link')]
    dy, h = f[1] - a[1], a[2] - f[2]; M = m.body_subtreemass[1]
    rows.append(dict(i=i, L=df.spec_thigh_length[i] + df.spec_shank_length[i], h=h, dy=dy, width0=2 * f[1],
                     width_free=2 * a[1], theta_free=np.arctan2(dy, h), mass=M, tau_static=M * 9.81 / 4 * dy,
                     price_per_cm=0.5 * 0.01 / np.hypot(dy, h)))
t = pd.DataFrame(rows); t.to_csv('kin_gen6.csv', index=False)
print(t.describe().loc[['mean', 'std', 'min', 'max']].round(4).to_string())
for a_, b_ in [('L', 'h'), ('L', 'theta_free'), ('h', 'theta_free'), ('dy', 'theta_free'), ('mass', 'tau_static')]:
    print('corr', a_, b_, round(np.corrcoef(t[a_], t[b_])[0, 1], 3))
q = t.sort_values('L')
for lab, s in [('shortest decile', q.head(10)), ('longest decile', q.tail(10))]:
    print(lab, s[['L', 'h', 'theta_free', 'price_per_cm', 'mass', 'tau_static']].mean().round(4).to_dict())
