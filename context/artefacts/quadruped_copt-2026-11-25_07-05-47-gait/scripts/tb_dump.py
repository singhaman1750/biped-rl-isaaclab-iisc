"""Dump every scalar of a run's event file to <out>/<tag>.npy style CSV (step,value)."""
import sys, os, glob, csv
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ev = sorted(glob.glob(os.path.join(run, 'events.out.tfevents.*')))
for e in ev:
    acc = EventAccumulator(e, size_guidance={'scalars': 0}); acc.Reload()
    for tag in acc.Tags()['scalars']:
        fn = os.path.join(out, tag.replace('/', '__') + '.csv')
        with open(fn, 'a') as f:
            w = csv.writer(f)
            for s in acc.Scalars(tag): w.writerow([s.step, s.value])
print('done', run)
