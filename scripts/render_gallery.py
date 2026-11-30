"""Paper Fig.: one overhead (decision) frame and one side frame per scenario family, with tags drawn.

    MUJOCO_GL=egl python scripts/render_gallery.py [--seed 0] [--cols N] [--out paper_figs/gallery.png]

--cols N wraps the families into bands of N columns (each band: overhead row, then side row).
Paper Fig. 1: --seed 3 --cols 6 --out paper/figs/fig_scenarios.pdf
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
    ap.add_argument("--cols", type=int, default=0, help="families per band (0: all in one band)")
    ap.add_argument("--out", default="paper_figs/gallery.png")
    a = ap.parse_args()
    perc = Perception(CLEAN, CACHE)
    fams = SCENARIO_ORDER
    cols = a.cols or len(fams)
    bands = -(-len(fams) // cols)
    fig, ax = plt.subplots(2 * bands, cols, figsize=(2.0 * cols, 2.15 * 2 * bands), squeeze=False)
    for k, s in enumerate(fams):
        b, j = divmod(k, cols)
        ep = make_episode(s, a.seed)
        _, f0 = initial_frames(ep, perc, CACHE)
        side = look_frame(ep, perc, 2.0, f0, CACHE)
        for i, (fr, lab) in enumerate([(f0, "overhead" + (" (memory)" if f0.memory else "")), (side, "side, t=2 s")]):
            r = 2 * b + i
            ax[r, j].imshow(Image.open(fr.path))
            ax[r, j].set_xticks([]), ax[r, j].set_yticks([])
            if j == 0:
                ax[r, j].set_ylabel(lab, fontsize=7)
        ax[2 * b, j].set_title(s.replace("S5D", "S5-D").replace("S5S", "S5-S"), fontsize=8)
    for k in range(len(fams), bands * cols):
        b, j = divmod(k, cols)
        ax[2 * b, j].axis("off"), ax[2 * b + 1, j].axis("off")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print(a.out)


if __name__ == "__main__":
    main()
