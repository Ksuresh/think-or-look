"""Paper Fig. (ENV-B): head and side renders per family; target circled for the reader (not shown to the model).
    MUJOCO_GL=egl python scripts/render_gallery_envb.py 41 paper/figs/fig_envb.pdf
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from pathlib import Path
from tol.scenarios import make_episode
from tol.world import capture
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
cache = Path('data/frames'); seed = int(sys.argv[1]); out = sys.argv[2]
fams = ['B1','B2','B3','B4','B5','B9']
fig, ax = plt.subplots(2, 6, figsize=(12, 4.6))
for j, s in enumerate(fams):
    ep = make_episode(s, seed)
    frames = [capture(ep, 'top', 0.0, cache, memory=ep.stale_top), capture(ep, 'side', 2.0, cache)]
    for i, (tf, lab) in enumerate(zip(frames, ['head camera, t=0', 'side camera, t=2 s'])):
        im = Image.open(tf.raw_path); ax[i, j].imshow(im); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if ep.target in tf.centers:
            u, v = tf.centers[ep.target]; ax[i, j].add_patch(Circle((u, v), im.size[0] * 0.05, fill=False, ec='yellow', lw=1.2))
        if j == 0: ax[i, j].set_ylabel(lab, fontsize=8)
    name = ep.instruction.replace('Pick up the ', '').rstrip('.').replace(' on the belt', '')
    ax[0, j].set_title(f'{s}: {name}' + (' (memory)' if ep.stale_top else ''), fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=200)
