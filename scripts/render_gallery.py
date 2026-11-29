"""Paper Fig.: one overhead (decision) frame and one side frame per scenario family, with tags drawn.

    MUJOCO_GL=egl python scripts/render_gallery.py [--seed 0] [--out paper_figs/gallery.png]
"""
import argparse
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from tol.scenarios import SCENARIO_ORDER, make_episode
from tol.world import CLEAN, Perception, initial_frames, look_frame

CACHE = Path("data/frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="paper_figs/gallery.png")
    a = ap.parse_args()
    perc = Perception(CLEAN, CACHE)
    fams = SCENARIO_ORDER
    fig, ax = plt.subplots(2, len(fams), figsize=(2.0 * len(fams), 4.3))
    for j, s in enumerate(fams):
        ep = make_episode(s, a.seed)
        _, f0 = initial_frames(ep, perc, CACHE)
        side = look_frame(ep, perc, 2.0, f0, CACHE)
        for i, (fr, lab) in enumerate([(f0, "overhead" + (" (memory)" if f0.memory else "")), (side, "side, t=2 s")]):
            ax[i, j].imshow(Image.open(fr.path))
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(lab, fontsize=7)
        ax[0, j].set_title(s, fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print(a.out)


if __name__ == "__main__":
    main()
