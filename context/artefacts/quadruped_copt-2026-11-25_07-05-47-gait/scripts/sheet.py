import sys; sys.path.insert(0,'/ws/scratch/tron1_ft/pylib')
import cv2, numpy as np
src, out, t0, n, dt = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); N = cap.get(cv2.CAP_PROP_FRAME_COUNT)
frames = []
for i in range(n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((t0 + i*dt)*fps)))
    ok, f = cap.read()
    if not ok: break
    h, w = f.shape[:2]
    f = f[int(h*0.15):int(h*0.85), int(w*0.25):int(w*0.75)]  # central crop about the tracked robot
    f = cv2.resize(f, (f.shape[1]*360//f.shape[0], 360))
    cv2.putText(f, f'{t0+i*dt:.2f}s', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    frames.append(f)
cols = 4; rows = (len(frames)+cols-1)//cols
while len(frames) < rows*cols: frames.append(np.zeros_like(frames[0]))
grid = np.vstack([np.hstack(frames[r*cols:(r+1)*cols]) for r in range(rows)])
cv2.imwrite(out, grid); print(out, fps, N, grid.shape)
