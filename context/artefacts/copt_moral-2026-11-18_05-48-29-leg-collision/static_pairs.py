import sys, glob, collections, mujoco, numpy as np
d0, N = sys.argv[1], int(sys.argv[2]); amp=float(sys.argv[3])
rng = np.random.default_rng(0)
def norm(n): return n.replace("_R_", "_S_").replace("_L_", "_S_")
def side(n): return "R" if "_R_" in n else ("L" if "_L_" in n else "B")
term=("thigh","shank","abad","hip","knee")
pairs=collections.Counter(); perdesign=[]; anyd=collections.Counter()
files=sorted(glob.glob(d0+"/individual_*.xml"))
for f in files:
    m=mujoco.MjModel.from_xml_path(f); d=mujoco.MjData(m)
    col=[g for g in range(m.ngeom) if m.geom_group[g]==3]
    bn=lambda g:m.body(m.geom_bodyid[g]).name
    cand=[(a,b) for i,a in enumerate(col) for b in col[i+1:]
      if m.geom_bodyid[a]!=m.geom_bodyid[b] and m.body_parentid[m.geom_bodyid[a]]!=m.geom_bodyid[b] and m.body_parentid[m.geom_bodyid[b]]!=m.geom_bodyid[a]]
    hinge=[j for j in range(m.njnt) if m.jnt_type[j]==3]
    hit=0;seen=set()
    for s in range(N):
        d.qpos[:]=m.qpos0; d.qpos[m.jnt_qposadr[hinge]]=rng.uniform(-amp,amp,len(hinge)); mujoco.mj_kinematics(m,d)
        bad=False
        for a,b in cand:
            if mujoco.mj_geomDistance(m,d,a,b,0.01,None)<-1e-3:
                na,nb=bn(a),bn(b)
                if not (na.startswith(term) or nb.startswith(term)): continue
                if na.startswith("ankle") and nb.startswith("ankle"): continue
                k=tuple(sorted((norm(na),norm(nb))))+("cross" if side(na)!=side(nb) else "same",)
                pairs[k]+=1; seen.add(k); bad=True
        hit+=bad
    for k in seen: anyd[k]+=1
    perdesign.append(hit/N)
print(d0,"designs",len(files),"mean sample collision share",np.mean(perdesign),"max",np.max(perdesign))
print("designs having each pair:",anyd.most_common(12))
print("pair counts:",pairs.most_common(12))
