import cv2, glob, os, numpy as np
W = [[3,2,872,873,38.046,488,84,570,152],[3,111,11772,11773,483.405,1119,86,1280,218],[3,124,13775,13783,566.991,4,183,418,399],[3,152,17593,17599,723.558,262,101,404,177],[3,154,17605,17610,723.988,0,127,1157,403],[3,155,17635,17636,725.035,61,143,235,229],[3,158,17986,18003,739.593,466,128,925,275],[3,159,20080,20099,822.71,199,45,561,170],[6,2,3758,3777,149.166,276,236,1277,403],[6,15,8918,8924,352.988,222,230,1280,403],[6,17,8969,9013,356.661,163,232,1204,403],[6,64,17415,17421,702.334,97,78,1228,359],[9,1,418,487,20.59,675,0,1280,398],[9,3,1105,1107,45.14,761,0,1280,268],[9,107,13835,13836,643.869,0,107,348,222],[9,9,4300,4341,171.966,254,129,868,403],[9,72,7676,7678,316.358,0,165,562,401],[9,74,7721,7790,320.909,240,101,1160,403]]
V = {d: [p for p in glob.glob('/kaggle/input/**/video_environment.mp4', recursive=True) if p.split('/')[-2].replace(' ', '') == f'PVS{d}'][0] for d in (3, 6, 9)}
need = {d: {w[3] + o for w in W if w[0] == d for o in (-24, -12, 0, 12)} for d in V}
F = {}
for d in need: c = cv2.VideoCapture(V[d]); F.update({(d, n): (c.get(cv2.CAP_PROP_POS_MSEC) / 1000, c.retrieve()[1]) for n in range(max(need[d]) + 1) if c.grab() and n in need[d]})
print('pictures', len(F), 'of', sum(map(len, need.values())), 'largest time difference', max(abs(F[(w[0], w[3])][0] - w[4]) for w in W))
os.makedirs('/kaggle/working/62b', exist_ok=True)
box = lambda im, w: cv2.rectangle(im.copy(), (w[5], w[6] + 100), (w[7], w[8] + 100), (0, 0, 255), 2)
page = lambda w: np.hstack([box(F[(w[0], w[3])][1], w), np.vstack([cv2.resize(F[(w[0], w[3] + o)][1], (427, 240)) for o in (-24, -12, 12)])])
name = lambda w: f'/kaggle/working/62b/drive{w[0]}_track{w[1]}.jpg'
print(all(cv2.imwrite(name(w), page(w)) for w in W))
