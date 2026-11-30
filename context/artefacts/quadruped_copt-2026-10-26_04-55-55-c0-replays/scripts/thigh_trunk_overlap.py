"""Trunk distance to every non-abduction body over 800 logged poses of the invalid replay A, on the regenerated
MJCF of today's builder against the run's own generation 44 document. Shows that today's builder brings the front
thighs of quadruped_copt/2026-10-26_04-55-55's best design into its trunk. Needs the dump data/42_A_flat06, which
is the invalid replay and may since have been deleted."""
import mujoco, numpy as np
L = '/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-10-26_04-55-55'
d0 = np.load(L + '/best_design/model_18000/data/42_A_flat06/dump.npy', allow_pickle=True).item()
q, jn = d0['joint_positions'], d0['joint_names']
for lab, x in [('replay', L + '/best_design/model_18000/copt_usds/gen_0046/individual_0000.xml'),
               ('train', L + '/copt_usds/gen_0044/individual_0000.xml')]:
    m = mujoco.MjModel.from_xml_path(x); d = mujoco.MjData(m)
    gb = m.geom_bodyid; bn = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'trunk')
    tg = [g for g in range(m.ngeom) if gb[g] == trunk and m.geom_contype[g]]
    og = [g for g in range(m.ngeom) if gb[g] not in (0, trunk) and not bn(gb[g]).startswith('abad') and m.geom_contype[g]]
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in jn]
    hits, mins = 0, []
    for t in range(0, 1000, 10):
        for e in range(0, 32, 4):
            d.qpos[:] = 0; d.qpos[2] = 1; d.qpos[3] = 1
            for k, a in enumerate(adr): d.qpos[a] = q[t, e, k]
            mujoco.mj_kinematics(m, d)
            best = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None) for g1 in tg for g2 in og)
            mins.append(best); hits += best <= 0
    print(lab, 'poses', len(mins), 'overlapping', hits, 'min', round(min(mins), 4), 'median', round(float(np.median(mins)), 4))
