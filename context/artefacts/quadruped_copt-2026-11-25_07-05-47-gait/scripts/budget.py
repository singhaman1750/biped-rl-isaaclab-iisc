"""Per second reward budget of run quadruped_copt/2026-11-25_07-05-47, 10 iteration means, from tb_dump.py CSVs.
Usage: python3 budget.py <tb_dump_dir>"""
import csv, glob, os, sys
src = sys.argv[1]
pts = [100, 390, 800, 1200, 1600, 2000, 2390]
print('tag,' + ','.join(map(str, pts)))
for f in sorted(glob.glob(os.path.join(src, '*.csv'))):
    tag = os.path.basename(f)[:-4]
    if not tag.startswith(('Episode_Reward', 'Episode_Termination', 'Metrics', 'Policy', 'Train__mean_episode_length', 'Curriculum')) or tag.endswith('time'):
        continue
    d = {int(s): float(v) for s, v in csv.reader(open(f))}
    row = []
    for p in pts:
        w = [v for k, v in d.items() if p - 10 < k <= p]
        row.append(f'{sum(w)/len(w):.5g}' if w else '')
    print(tag + ',' + ','.join(row))
