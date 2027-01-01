"""Cover image (1120 x 560): every receiver's dagger rep, one highlighted. cover.py PARQUET_DIR OUT.png"""
import sys
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1:3]
d = pl.read_parquet(f"{src}/combine_tracking.parquet").filter((pl.col("entity_type") == "PLAYER") & (pl.col("drill_name") == "DAGGER_ROUTE_LEFT") & (pl.col("drill_type") == "SKILL_DRILLS_WR")).sort("event_id", "time")
name = pl.read_parquet(f"{src}/players.parquet").filter(pl.col("display_name") == "Michael Wilson")["nfl_id"][0]
fig = plt.figure(figsize=(5.6, 2.8), facecolor="white")
ax = fig.add_axes([0.56, 0.04, 0.42, 0.92])
for (_,), q in d.group_by("event_id", maintain_order=True):
    x, y = q["x"].to_numpy(), q["y"].to_numpy()
    s = np.sign(x[min(20, len(x) - 1)] - x[0]) or 1
    me = q["nfl_id"][0] == name
    ax.plot((y - y[0]) * -s, (x - x[0]) * s, color="#257de0" if me else "#9a9a9a", lw=2.6 if me else 0.6, alpha=1 if me else 0.45, zorder=3 if me else 1, solid_capstyle="round")
ax.set_xlim(-4, 26)
ax.set_ylim(-1, 33)
ax.axis("off")
fig.text(0.05, 0.60, "One Rep\nIs a Rumor", fontsize=23, fontweight="bold", color="#191919", va="center", linespacing=1.05)
fig.text(0.05, 0.27, "How much of a receiver's Combine\nworkout can you trust?", fontsize=9.5, color="#666666", va="center", linespacing=1.3)
fig.savefig(out, dpi=200)
