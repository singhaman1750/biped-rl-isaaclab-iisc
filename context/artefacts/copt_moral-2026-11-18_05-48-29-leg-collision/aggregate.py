import json,sys,collections
import numpy as np
d=json.load(open(sys.argv[1]))
L=d['leg_list'];B=d['bodies']
norm=lambda n:n.replace('_R_','_S_').replace('_L_','_S_')
term=np.array(d['terminations']);ep=np.array(d['episodes'])
ta=np.array(d['term_active']);tg=np.array(d['term_ground']);tp=np.array(d['term_pair'])
sa=np.array(d['steps_active']);sg=np.array(d['steps_ground']);sp=np.array(d['steps_pair'])
n=len(term);print("designs",n,"steps",d['steps'],"terminations",term.sum(),"episodes",ep.sum(),"designs with >=1 leg_contact termination",(term>0).sum())
print("terminations per design: mean %.2f median %.1f max %d"%(term.mean(),np.median(term),term.max()))
# body share of terminations (an episode may involve several bodies)
print("\nBODY participation in terminating steps (share of leg_contact terminations in which the body was above threshold)")
tot=term.sum()
byb=collections.defaultdict(float);byg=collections.defaultdict(float)
for i,b in enumerate(L):byb[norm(b)]+=ta[:,i].sum();byg[norm(b)]+=tg[:,i].sum()
for k,v in sorted(byb.items(),key=lambda x:-x[1]):print(f"  {k:18s} {v/tot:6.3f}  of which on terrain only {byg[k]/max(v,1):5.2f}")
print("\nPAIR participation in terminating steps")
pc=collections.Counter()
for i,b in enumerate(L):
    for j,o in enumerate(B):
        v=tp[:,i,j].sum()
        if v>0:pc[tuple(sorted((norm(b),norm(o))))+("cross" if (('_R_' in b)!=('_R_' in o) and o!='base_Link') else "same",)]+=v
for k,v in pc.most_common(14):print(f"  {k}  {v/2:.0f}")   # each pair counted from both sensors when both in list
print("\nterrain-only terminations (no pair above threshold at the terminating step):",(tg.sum(1)>0).sum() if False else None)
no_pair=((ta.sum(1)>0)&(tp.sum((1,2))==0))
print("  total steps flagged with a leg body and no pair, as share of terminations",tg.sum()/tot)
# only-body sets
print("\nterminations only shank (shank is the sole active body type):")
idx={b:i for i,b in enumerate(L)}
only_shank=0
# per design correlation with params
rows=d['designs']
def col(k):return np.array([float(r[k]) for r in rows])
for k in ['thigh_length_scale','shank_length_scale','thigh_bend_offset','knee_bend_offset','spec_trunk_length','nominal_height','total_mass','spec_body_height']:
    if k in rows[0]:
        print(f"  corr(term, {k}) = {np.corrcoef(col(k),term)[0,1]:+.2f}")
for g in ['abad','hip','knee','ankle']:
    c=collections.defaultdict(list)
    for r,t in zip(rows,term):c[r[g]].append(t)
    print(" ",g,{k:round(float(np.mean(v)),1) for k,v in c.items()},{k:len(v) for k,v in c.items()})
for g in ['abad','hip','knee','ankle']:
    for k in ['diameter','length']:
        key=f'{g}_actuator_{k}'
        if key in rows[0]:print(f"  corr(term,{key}) {np.corrcoef(col(key),term)[0,1]:+.2f}")
lv=d.get('terrain_levels')
if lv:
    lv=np.array(lv);print("terrain level corr",np.corrcoef(lv,term)[0,1])
