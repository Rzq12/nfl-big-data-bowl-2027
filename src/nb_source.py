# %% [markdown]
# # One Rep Is a Rumor
# ### How much of a receiver's Combine workout can you trust, and for how long?
#
# Companion notebook for our NFL Big Data Bowl 2027 writeup. It rebuilds every number and figure in the writeup from the competition CSVs.
#
# 1. Setup and data
# 2. Four movement traits, measured the same way at the Combine and in games
# 3. One drill against the whole workout: reliability
# 4. Why the "best" drill is usually luck
# 5. Does the pooled workout show up on Sundays?
# 6. How many NFL routes until the workout is out of date?
# 7. The scout's card
# 8. What we tried that did not work
#
# CPU only, no internet, about six minutes on Kaggle.

# %%
import glob, json, os
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from scipy.stats import rankdata

hits = glob.glob("/kaggle/input/**/players.csv", recursive=True)
DATA = os.path.dirname(hits[0]) if hits else os.environ["BDB_DATA"]
OUT = "/kaggle/working" if hits else os.environ.get("BDB_OUT", ".")
SEED = 2027
NUM = {}                      # every number quoted in the writeup ends up here

TRAITS = ["speed", "burst", "brake", "bend"]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight"})

def read(name, **kw):
    return pl.scan_csv(f"{DATA}/{name}.csv", null_values=["", "NA"], infer_schema_length=100_000, **kw)

def headline(fig, title, sub, pad=0):
    """Title and subtitle a fixed number of points above the figure, so they never touch."""
    up = lambda pts: fig.transFigure + ScaledTranslation(0, pts / 72, fig.dpi_scale_trans)
    fig.text(0.01, 1, title, fontsize=15, fontweight="bold", color=INK, ha="left", transform=up(24 + pad))
    fig.text(0.01, 1, sub, fontsize=11, color=MUTED, ha="left", transform=up(4 + pad))

# %% [markdown]
# ## 1. Data
# Wide receivers only (Combine position `WR`). Regular-season routes only, penalties that wiped out the play removed.

# %%
combine = read("combine_results").filter(pl.col("combine_position") == "WR").collect()
players = read("players").select("nfl_id", "display_name", pl.col("draft_overall_pick").fill_null(260).alias("pick")).collect()
games = read("games").filter(pl.col("season_type") == "REG").select("game_id", "season")
wr = combine.select("nfl_id", "draft_year", "combine_weight", "combine_height", "forty").join(players, on="nfl_id")
wr_ids = wr.select("nfl_id").lazy()
NUM["wr_combine"] = wr.height
print(wr.group_by("draft_year").len().sort("draft_year"))

# %% [markdown]
# ## 2. Four traits, one ruler
# The same function reads a Combine rep and an NFL route. Positions are smoothed over three frames (0.3 s), then differenced twice.
# Acceleration is split into the part along the path (gaining or losing speed) and the part across it (turning).
#
# | trait | plain meaning | per rep |
# |---|---|---|
# | speed | top speed | maximum |
# | burst | gaining speed | 95th percentile of forward acceleration |
# | brake | losing speed | 95th percentile of deceleration |
# | bend | turning at speed | 95th percentile of sideways acceleration |
#
# We do not use the supplied `a` (an unsigned magnitude) or the Combine `dis` (recorded in metres, as a forum post showed).

# %%
def traits(lf, keys):
    o = lambda e: e.over(keys)
    d = lambda c: o((pl.col(c).shift(-1) - pl.col(c).shift(1)) * 5)
    lf = lf.with_columns(o(pl.col("x").rolling_mean(3, center=True)).alias("xs"), o(pl.col("y").rolling_mean(3, center=True)).alias("ys"))
    lf = lf.with_columns(d("xs").alias("vx"), d("ys").alias("vy"))
    lf = lf.with_columns(d("vx").alias("ax"), d("vy").alias("ay"), (pl.col("vx") ** 2 + pl.col("vy") ** 2).sqrt().alias("v"))
    lf = lf.filter(pl.col("v").is_between(0.5, 13)).with_columns(
        ((pl.col("vx") * pl.col("ax") + pl.col("vy") * pl.col("ay")) / pl.col("v")).alias("along"),
        ((pl.col("vx") * pl.col("ay") - pl.col("vy") * pl.col("ax")).abs() / pl.col("v")).alias("across"))
    lf = lf.filter((pl.col("along").abs() < 15) & (pl.col("across") < 15))          # position glitches
    return lf.group_by(keys).agg(pl.len().alias("frames"), pl.col("v").max().alias("speed"), pl.col("along").quantile(0.95).alias("burst"),
                                 (-pl.col("along").quantile(0.05)).alias("brake"), pl.col("across").quantile(0.95).alias("bend"))

key = ["nfl_id", "draft_year", "drill_name", "event_id"]
raw_reps = (read("combine_tracking").filter((pl.col("entity_type") == "PLAYER") & (pl.col("drill_type") == "SKILL_DRILLS_WR"))
            .join(wr_ids, on="nfl_id", how="semi").with_columns(pl.col("drill_name").replace({"SPEED_OUT_LEFT": "SPEED_OUT_ROUTE_LEFT"})).sort(key + ["time"]))
reps = traits(raw_reps, key).filter(pl.col("frames") >= 10).collect()
NUM["reps"], NUM["drills"] = reps.height, reps["drill_name"].n_unique()

# A drill-year is dropped when its clips are cut short: median length under 70% of the same drill in other years.
# (Rule taken from the public notebook "The Combine Can't See the Cut".)
length = reps.group_by("drill_name", "draft_year").agg(pl.col("frames").median().alias("m"))
short = [(d, y) for d, y, m in length.iter_rows()
         if (o := length.filter((pl.col("drill_name") == d) & (pl.col("draft_year") != y))["m"].median()) and m < 0.7 * o]
print("dropped drill-years:", short)
for d, y in short:
    reps = reps.filter(~((pl.col("drill_name") == d) & (pl.col("draft_year") == y)))

# Score every rep against the same drill in the same draft class, in standard deviations.
g = ["drill_name", "draft_year"]
reps = reps.with_columns(*[((pl.col(t) - pl.col(t).median().over(g)) / pl.col(t).std().over(g)).clip(-3, 3) for t in TRAITS])
drill = reps.sort("event_id").group_by("nfl_id", "drill_name").agg(*[pl.col(t).mean() for t in TRAITS]).sort("nfl_id", "drill_name")   # sorted: same numbers on every run
workout = drill.group_by("nfl_id").agg(pl.len().alias("n_drills"), *[pl.col(t).mean() for t in TRAITS]).filter(pl.col("n_drills") >= 8).sort("nfl_id")
NUM["workout_players"], NUM["median_drills"] = workout.height, workout["n_drills"].median()
print({k: NUM[k] for k in ("reps", "drills", "workout_players", "median_drills")})

# %% [markdown]
# **NFL side.** Each route runs from the snap until the ball arrives, the play ends, or 4.5 seconds. Every route is compared with the
# average for the same route type in the same season, so a receiver is not rewarded for being sent on more in-breaking routes.

# %%
k = ["nfl_id", "game_id", "play_id"]
STOP = ["pass_arrived", "pass_outcome_caught", "pass_outcome_incomplete", "qb_sack", "tackle", "out_of_bounds"]
parts = []
for year in (2023, 2024, 2025):
    f = (read(f"game_tracking_{year}").select(k + ["time", "x", "y", "event"]).join(wr_ids, on="nfl_id", how="semi")
         .join(games, on="game_id", how="semi").sort(k + ["time"]))
    f = f.with_columns((pl.col("event") == "ball_snap").fill_null(False).cum_sum().over(k).alias("snapped"),
                       pl.col("event").is_in(STOP).fill_null(False).cum_sum().over(k).alias("ended"))
    f = f.filter((pl.col("snapped") > 0) & (pl.col("ended") == 0)).with_columns(pl.int_range(pl.len()).over(k).alias("i")).filter(pl.col("i") <= 45)
    parts.append(traits(f, k).filter(pl.col("frames") >= 12))
info = (read("player_play").select(k + ["route_ran", "separation_at_pass_forward", "team_coverage_man_zone", "rec_yards", "play_nullified_by_penalty"])
        .join(wr_ids, on="nfl_id", how="semi").join(games, on="game_id").collect())
routes = (pl.concat(pl.collect_all(parts)).join(info, on=k)
          .filter(pl.col("route_ran").is_not_null() & ~pl.col("route_ran").is_in(["SCREEN", "FLAT", "ANGLE", "WHEEL"]) & (pl.col("play_nullified_by_penalty") != "Y")))
cell = ["route_ran", "season"]
routes = routes.with_columns(*[(pl.col(t) - pl.col(t).mean().over(cell)).alias("adj_" + t) for t in TRAITS],
                             (pl.col("separation_at_pass_forward") - pl.col("separation_at_pass_forward").mean().over(cell + ["team_coverage_man_zone"])).alias("adj_sep"),
                             pl.col("rec_yards").fill_null(0).alias("yards")).sort("nfl_id", "game_id", "play_id")
nfl = (routes.group_by("nfl_id").agg(pl.len().alias("n_routes"), *[pl.col("adj_" + t).mean().alias("nfl_" + t) for t in TRAITS],
                                     *[pl.col(t).quantile(0.9).alias("raw_" + t) for t in TRAITS],
                                     pl.col("adj_sep").mean().alias("separation"), pl.col("yards").mean().alias("yards_per_route")).filter(pl.col("n_routes") >= 100))
both = workout.join(nfl, on="nfl_id").join(wr, on="nfl_id").sort("nfl_id")
NUM["routes"], NUM["linked_players"] = routes.height, both.height
print("NFL routes", routes.height, "| receivers with a workout score and 100+ routes", both.height)

# %% [markdown]
# ## 3. One drill against the whole workout
# If a drill reading describes the *player*, two different drills should agree about him. We draw `k` drills at random for one score and
# `k` different drills for a second score, and correlate the two across receivers. The line extends this to larger `k` with the
# Spearman-Brown formula.

# %%
rng = np.random.default_rng(SEED)
DRILLS = sorted(drill["drill_name"].unique())
W = {t: workout.select("nfl_id").join(drill, on="nfl_id").pivot("drill_name", index="nfl_id", values=t).sort("nfl_id").select(DRILLS).to_numpy().astype(float) for t in TRAITS}

def pair_r(M):
    """Average correlation between two different drills, over pairs with 30+ shared receivers."""
    out = []
    for i in range(M.shape[1]):
        for j in range(i):
            ok = ~np.isnan(M[:, i] + M[:, j])
            if ok.sum() >= 30:
                out.append(np.corrcoef(M[ok, i], M[ok, j])[0, 1])
    return float(np.mean(out))

def split_r(M, kk, n=200):
    out = []
    for _ in range(n):
        p = rng.permutation(M.shape[1]); A, B = M[:, p[:kk]], M[:, p[kk:2 * kk]]
        ok = (~np.isnan(A)).any(1) & (~np.isnan(B)).any(1)
        if ok.sum() < 30:            # the two drills were never run by the same class
            continue
        out.append(np.corrcoef(np.nanmean(A[ok], 1), np.nanmean(B[ok], 1))[0, 1])
    return float(np.mean(out))

sb = lambda r, m: m * r / (1 + (m - 1) * r)
size = workout.select("nfl_id").join(wr, on="nfl_id").sort("nfl_id").select("combine_weight", "combine_height").to_numpy().astype(float)
def without_size(M):
    X = np.column_stack([np.ones(len(size)), size]); R = np.full_like(M, np.nan)
    for j in range(M.shape[1]):
        ok = ~np.isnan(M[:, j]); R[ok, j] = M[ok, j] - X[ok] @ np.linalg.lstsq(X[ok], M[ok, j], rcond=None)[0]
    return R

n_full = int(NUM["median_drills"])
rel = {}
for t in TRAITS:
    M = W[t]; half = M.shape[1] // 2; r1 = pair_r(M); pts = [split_r(M, kk, 2000 if kk == half else 200) for kk in range(1, half + 1)]
    full = sb(pts[-1], n_full / half); boot = []          # a typical workout: 13 drills
    for _ in range(200):
        b = M[rng.integers(0, len(M), len(M))]; boot.append(sb(split_r(b, half, 3), n_full / half))
    need = next((m for m in range(1, 61) if sb(pts[-1], m / half) >= 0.5), None)
    rel[t] = dict(single=r1, pts=pts, full=full, lo=float(np.quantile(boot, 0.025)), hi=float(np.quantile(boot, 0.975)), need50=need, nosize=sb(split_r(without_size(M), half, 1000), n_full / half))
    print(f"{t:6} one drill {r1:.2f} | whole workout {full:.2f} [{rel[t]['lo']:.2f}, {rel[t]['hi']:.2f}] | drills for 0.50: {need} | workout, size removed {rel[t]['nosize']:.2f}")
NUM["reliability"] = rel

# %%
# Figure 1: one receiver. Chosen by rule: most drills, then most NFL routes.
star = both.sort(["n_drills", "n_routes"], descending=True).row(0, named=True)
mine = drill.filter(pl.col("nfl_id") == star["nfl_id"]).sort("drill_name")
pct = {t: [float((drill.filter(pl.col("drill_name") == d)[t] <= v).mean() * 100) for d, v in zip(mine["drill_name"], mine[t])] for t in TRAITS}
pooled = {t: float((workout[t] <= star[t]).mean() * 100) for t in TRAITS}
NUM["example"] = dict(name=star["display_name"], drills=star["n_drills"], low={t: min(pct[t]) for t in TRAITS}, high={t: max(pct[t]) for t in TRAITS}, pooled=pooled)
fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.7]})
p = raw_reps.filter((pl.col("nfl_id") == star["nfl_id"]) & pl.col("drill_name").str.contains("ROUTE")).select("event_id", "drill_name", "x", "y").collect()
for (_,), q in p.group_by("event_id", maintain_order=True):
    x, y = q["x"].to_numpy(), q["y"].to_numpy(); s = np.sign(x[min(20, len(x) - 1)] - x[0]) or 1
    dag = q["drill_name"][0] == "DAGGER_ROUTE_LEFT"
    a0.plot((y - y[0]) * -s, (x - x[0]) * s, color=BLUE if dag else "#b9b9b9", lw=2.4 if dag else 1.3, zorder=3 if dag else 2)
    if dag:
        e = int(np.argmax((y - y[0]) * -s * np.sign(((y - y[0]) * -s)[-1]))); a0.annotate("dagger", ((y - y[0])[-1] * -s, (x - x[0])[-1] * s), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=10)
a0.set_ylim(-3, 42); a0.set_aspect("equal"); a0.set_xlabel("yards across"); a0.set_ylabel("yards downfield"); a0.set_title("His route drills", loc="left", fontsize=11, color=INK)
for i, t in enumerate(TRAITS[::-1]):
    a1.plot([0, 100], [i, i], color=GRID, lw=1, zorder=1)
    a1.scatter(pct[t], np.full(len(pct[t]), i), s=55, color="#b9b9b9", edgecolor="white", lw=1.2, zorder=3, label="one drill" if i == 0 else None)
    a1.scatter(pooled[t], i, s=170, color=BLUE, edgecolor="white", lw=2, zorder=4, label="whole workout" if i == 0 else None)
a1.set_yticks(range(4), [t.capitalize() for t in TRAITS[::-1]], color=INK, fontsize=12); a1.set_xlim(-2, 102); a1.set_ylim(-0.6, 3.6)
a1.set_xticks([0, 25, 50, 75, 100]); a1.grid(axis="y", visible=False); a1.set_xlabel("percentile among receivers"); a1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
headline(fig, f"One receiver, one workout, {star['n_drills']} different grades", f"{star['display_name']}. Each grey dot is his rank in one Combine drill. The blue dot is his rank once all drills are averaged.")
fig.savefig(f"{OUT}/fig1_one_receiver.png"); plt.show()

# %%
# Figure 2: reliability by number of drills
fig, ax = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
for a, t in zip(ax, TRAITS):
    m = np.arange(1, n_full + 1); h = len(rel[t]["pts"]); a.plot(m, [sb(rel[t]["pts"][-1], q / h) for q in m], color=BLUE, lw=2)
    a.scatter(range(1, h + 1), rel[t]["pts"], s=34, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
    a.axhline(0.5, color=MUTED, lw=1.5, dashes=(4, 3)); a.set_title(t.capitalize(), loc="left", fontsize=12, color=INK); a.set_xticks([1, 4, 7, 10, 13]); a.set_ylim(-0.03, 0.8)
    a.annotate(f"{rel[t]['pts'][0]:.2f}", (1, rel[t]["pts"][0]), xytext=(4, -14), textcoords="offset points", fontsize=10)
    e = sb(rel[t]["pts"][-1], n_full / h); a.annotate(f"{e:.2f}", (n_full, e), xytext=(-4, 7), textcoords="offset points", ha="right", fontsize=10)
ax[0].set_ylabel("agreement with a second\nset of drills (r)"); ax[2].text(1, 0.515, "0.50: half signal", fontsize=9, color=MUTED); fig.supxlabel("drills averaged", fontsize=11, color=MUTED, y=-0.06)
headline(fig, "One drill says almost nothing. A full workout says something, except about braking", "Dots: measured with random, non-overlapping sets of drills. Line: Spearman-Brown projection.")
fig.savefig(f"{OUT}/fig2_reliability.png"); plt.show()

# %% [markdown]
# ## 4. Why the "best" drill is usually luck
# We first went looking for a single drill that predicts NFL movement. The dagger route stood out for bend. Before believing it we asked
# what a search like ours finds on its own: split the receivers in half, pick the best of all drill-trait pairs in one half, and check
# that same pair in the other half. Repeat 400 times.
#
# Links here are partial rank correlations: both sides are ranked, then weight, draft slot and draft class are removed.

# %%
def residual(v, ctrl, year):
    Z = np.column_stack([np.ones(len(v))] + [rankdata(c) for c in ctrl] + [(year == y).astype(float) for y in np.unique(year)[1:]])
    r = rankdata(v).astype(float); return r - Z @ np.linalg.solve(Z.T @ Z, Z.T @ r)

def link(d, a, b, idx=None, ctrl=("combine_weight", "pick")):
    c = {z: d[z].to_numpy().astype(float) for z in (a, b, *ctrl)}; y = d["draft_year"].to_numpy(); i = np.arange(d.height) if idx is None else idx
    C = [c[z][i] for z in ctrl]; return float(np.corrcoef(residual(c[a][i], C, y[i]), residual(c[b][i], C, y[i]))[0, 1])

def interval(d, a, b, n=1000, **kw):
    r = np.random.default_rng(SEED); s = [link(d, a, b, r.integers(0, d.height, d.height), **kw) for _ in range(n)]
    return link(d, a, b, **kw), float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))

base = nfl.join(wr, on="nfl_id").sort("nfl_id")
pairs = []
for d in sorted(drill["drill_name"].unique()):
    s = base.join(drill.filter(pl.col("drill_name") == d).drop("drill_name"), on="nfl_id").sort("nfl_id")
    if s.height >= 45:
        pairs += [(d, t, s) for t in TRAITS]
full_links = sorted(((link(s, t, "nfl_" + t), d, t, s.height) for d, t, s in pairs), key=lambda z: -z[0])
NUM["n_pairs"] = len(pairs); print("drill-trait pairs tested:", len(pairs)); [print(f"  {r:+.2f} {d} {t} n={n}") for r, d, t, n in full_links[:5]]

dag = next(s for d, t, s in pairs if d == "DAGGER_ROUTE_LEFT" and t == "bend")
NUM["dagger"] = dict(raw=link(dag, "bend", "raw_bend"), adjusted=interval(dag, "bend", "nfl_bend"), n=dag.height,
                     by_class={int(y): (dag.filter(pl.col("draft_year") == y).height, link(dag.filter(pl.col("draft_year") == y), "bend", "nfl_bend")) for y in (2023, 2024, 2025)})
print("dagger bend:", NUM["dagger"])

ids, year = base["nfl_id"].to_numpy(), base["draft_year"].to_numpy(); arr = []
for d, t, s in pairs:
    arr.append([s[c].to_numpy().astype(float) for c in (t, "nfl_" + t, "combine_weight", "pick")] + [s["draft_year"].to_numpy(), np.searchsorted(ids, s["nfl_id"].to_numpy())])
def half_link(v, keep):
    i = keep[v[5]]; C = [v[2][i], v[3][i]]; return np.corrcoef(residual(v[0][i], C, v[4][i]), residual(v[1][i], C, v[4][i]))[0, 1]
found, again = [], []
for _ in range(400):
    keep = np.zeros(len(ids), bool)
    for y in np.unique(year):
        q = rng.permutation(np.where(year == y)[0]); keep[q[:len(q) // 2]] = True
    r = [half_link(v, keep) for v in arr]; b = int(np.argmax(r)); found.append(r[b]); again.append(half_link(arr[b], ~keep))
NUM["search"] = dict(found=float(np.median(found)), again=float(np.median(again)), again_neg=float(np.mean(np.array(again) < 0)))
print(NUM["search"])

# %%
fig, a = plt.subplots(figsize=(9, 3.6)); bins = np.arange(-0.7, 0.96, 0.05)
for v, c, lab in ((again, ORANGE, "the same drill, other half of receivers"), (found, BLUE, "best drill found in the first half")):
    a.hist(v, bins=bins, color=c, rwidth=0.9, label=lab)
    top = np.histogram(v, bins)[0].max(); a.annotate(f"median {np.median(v):.2f}", (np.median(v), top), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=11, bbox=dict(fc="white", ec="none", pad=1.5))
a.axvline(0, color=MUTED, lw=1); a.set_xlabel("link between drill and NFL trait (partial rank correlation)"); a.set_ylabel("searches (of 400)"); a.grid(axis="x", visible=False); a.margins(y=0.18)
a.set_xlim(-0.65, 0.85); a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, reverse=True); headline(fig, "Search enough drills and one will look great. It rarely looks great twice", f"Best of {len(pairs)} drill-trait pairs in a random half of receivers, then re-checked in the other half.", pad=20)
fig.savefig(f"{OUT}/fig3_best_drill.png"); plt.show()

# %% [markdown]
# ## 5. Does the pooled workout show up on Sundays?
# Four tests, one per trait, with no drill picked by hand. The p-value is corrected for all four: receivers' workouts are shuffled
# inside each draft class 10,000 times and the largest of the four links is kept each time.

# %%
res = {t: interval(both, t, "nfl_" + t) for t in TRAITS}
C = [both["combine_weight"].to_numpy(), both["pick"].to_numpy()]; Y = both["draft_year"].to_numpy(); unit = lambda v: (v - v.mean()) / np.linalg.norm(v - v.mean())
A = np.column_stack([unit(residual(both[t].to_numpy(), C, Y)) for t in TRAITS]); B = np.column_stack([unit(residual(both["nfl_" + t].to_numpy(), C, Y)) for t in TRAITS]); mx = []
for _ in range(10_000):
    i = np.arange(len(Y))
    for y in np.unique(Y):
        w = np.where(Y == y)[0]; i[w] = rng.permutation(w)
    mx.append(np.abs((A[i] * B).sum(0)).max())
pfam = {t: float((1 + np.sum(np.array(mx) >= abs(res[t][0]))) / 10_001) for t in TRAITS}
timed = both.drop_nulls("forty").with_columns((-pl.col("forty")).alias("fast40")); forty = interval(timed, "fast40", "nfl_speed")
pay = {(t, o): interval(both.drop_nulls(o), t, o) for t in TRAITS for o in ("separation", "yards_per_route")}
halves = routes.join(both.select("nfl_id"), on="nfl_id", how="semi").with_columns((pl.col("game_id").rank("dense").over("nfl_id") % 2).alias("h")).group_by("nfl_id", "h").agg(*[pl.col("adj_" + t).mean().alias(t) for t in TRAITS])
hh = halves.filter(pl.col("h") == 0).join(halves.filter(pl.col("h") == 1), on="nfl_id", suffix="_b"); game_rel = {t: float(sb(np.corrcoef(hh[t], hh[t + "_b"])[0, 1], 2)) for t in TRAITS}
for t in TRAITS: print(f"{t:6} workout -> NFL {res[t][0]:+.2f} [{res[t][1]:+.2f}, {res[t][2]:+.2f}] family p={pfam[t]:.3f} | NFL trait reliability {game_rel[t]:.2f} | separation {pay[t,'separation'][0]:+.2f} [{pay[t,'separation'][1]:+.2f}, {pay[t,'separation'][2]:+.2f}] | yards/route {pay[t,'yards_per_route'][0]:+.2f} [{pay[t,'yards_per_route'][1]:+.2f}, {pay[t,'yards_per_route'][2]:+.2f}]")
n = both.height; detect = float(np.tanh((1.96 + 0.84) / np.sqrt(n - 4 - 3)))
print(f"forty -> NFL speed {forty[0]:+.2f} [{forty[1]:+.2f}, {forty[2]:+.2f}] n={timed.height} | smallest link we could reliably detect with n={n}: {detect:.2f}")
NUM.update(transfer=res, p_family=pfam, forty=forty, forty_n=timed.height, payoff={f"{a}|{b}": v for (a, b), v in pay.items()}, game_reliability=game_rel, detectable=detect)

# %%
fig, a = plt.subplots(figsize=(10, 3.6)); fig.subplots_adjust(left=0.24); rows = [("40-yard time → NFL speed", forty, "#8a8a8a")] + [(f"Workout {t} → NFL {t}", res[t], BLUE) for t in TRAITS[::-1]]
for i, (lab, (r, lo, hi), c) in enumerate(rows):
    a.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round"); a.scatter(r, i, s=90, color=c, edgecolor="white", lw=2, zorder=3); a.annotate(f"{r:+.2f}".replace("-", "\u2212"), (r, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10)
a.axvline(0, color=MUTED, lw=1); a.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK, fontsize=11); a.grid(axis="y", visible=False); a.set_xlim(-0.6, 0.75); a.set_ylim(-0.5, 4.7)
a.set_xlabel("partial rank correlation, weight, draft slot and class removed (bar: 95% interval)"); headline(fig, "Even the whole workout travels only faintly to NFL routes", f"{both.height} receivers with a workout score and 100+ regular-season routes.")
fig.savefig(f"{OUT}/fig4_transfer.png"); plt.show()

# %% [markdown]
# ## 6. When is the workout out of date?
# For receivers with 200+ regular-season routes, the target is how they move on every route **after** their first 100. We ask which
# predicts it better: the Combine, or the first 10, 20, 30... routes they ran as pros.

# %%
long = routes.with_columns(pl.int_range(pl.len()).over("nfl_id").alias("i"), pl.len().over("nfl_id").alias("tot"), pl.col("game_id").rank("dense").over("nfl_id").alias("game_no")).filter(pl.col("tot") >= 200).join(workout.select("nfl_id"), on="nfl_id", how="semi")
later = long.filter(pl.col("i") >= 100).group_by("nfl_id").agg(*[pl.col("adj_" + t).mean().alias("later_" + t) for t in TRAITS])
KS = [5, 10, 20, 30, 40, 50, 75, 100]; T = later.join(workout, on="nfl_id").join(wr, on="nfl_id")
for kk in KS: T = T.join(long.filter(pl.col("i") < kk).group_by("nfl_id").agg(*[pl.col("adj_" + t).mean().alias(f"{t}_{kk}") for t in TRAITS]), on="nfl_id")
T = T.sort("nfl_id"); sp = lambda x, y: float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]); curve = {}
for t in TRAITS:
    y = T["later_" + t].to_numpy(); wk = T[t].to_numpy(); E = np.column_stack([T[f"{t}_{kk}"].to_numpy() for kk in KS]); c = [sp(E[:, j], y) for j in range(len(KS))]; ww = sp(wk, y); bs = []; zs = lambda v: (v - v.mean()) / v.std(); mix = [sp(zs(E[:, j]) + zs(wk), y) for j in range(len(KS))]
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y)); bs.append([sp(E[i, j], y[i]) for j in range(len(KS))] + [sp(wk[i], y[i])])
    bs = np.array(bs); ahead = (bs[:, :-1] > bs[:, -1:]).mean(0)
    curve[t] = dict(routes=c, mix=mix, lo=np.quantile(bs, .025, 0).tolist(), hi=np.quantile(bs, .975, 0).tolist(), workout=ww, ahead=ahead.tolist(), cross=next((kk for kk, v in zip(KS, c) if v > ww), None), sure=next((kk for kk, v in zip(KS, ahead) if v >= 0.9), None))
    print(f"{t:6} workout {ww:+.2f} [{curve[t]['lo'][-1]:+.2f}, {curve[t]['hi'][-1]:+.2f}] | first k routes:", {kk: round(v, 2) for kk, v in zip(KS, c)}, "| chance routes beat workout:", {kk: round(float(v), 2) for kk, v in zip(KS, ahead)})
pace = {kk: float(long.filter(pl.col("i") == kk - 1)["game_no"].median()) for kk in KS}; print("receivers", T.height, "| median game in which route k is run:", pace)
for t in TRAITS: print(f"{t:6} half NFL routes, half workout:", {kk: round(v, 2) for kk, v in zip(KS, curve[t]["mix"])})
NUM.update(curve=curve, curve_n=T.height, pace=pace, ks=KS)

# %%
fig, ax = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True); AQUA = "#00b894"
for a, t in zip(ax, TRAITS):
    c = curve[t]; a.fill_between(KS, c["lo"][:-1], c["hi"][:-1], color=ORANGE, alpha=0.12, lw=0); a.axhline(c["workout"], color=BLUE, lw=2, label="whole Combine workout")
    a.plot(KS, c["routes"], color=ORANGE, lw=2, marker="o", ms=5, mec="white", label="first NFL routes"); a.plot(KS, c["mix"], color=AQUA, lw=2, marker="s", ms=5, mec="white", label="half and half")
    a.axhline(0, color=MUTED, lw=0.8); a.set_title(t.capitalize(), loc="left", fontsize=12, color=INK); a.set_xticks([5, 25, 50, 75, 100]); a.set_ylim(-0.42, 1)
ax[0].set_ylabel("link to later NFL routes\n(rank correlation)"); fig.supxlabel("NFL routes seen so far", fontsize=11, color=MUTED, y=-0.05); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="lower left", ncol=3, bbox_to_anchor=(0.0, 0.96))
headline(fig, "NFL routes overtake the workout within two games, except on bend", f"{T.height} receivers with 200+ routes. Target: how they move after route 100. Orange band: 95% interval.", pad=20)
fig.savefig(f"{OUT}/fig5_expiry.png"); plt.show()

# %% [markdown]
# **Is the bend result real?** It was not our prediction, so we leaned on it: other cut-offs, each class alone, the dagger removed, size and draft
# slot removed, and the receiver's own early NFL routes removed. The last one asks the useful question: does the workout still add something
# once he has played? The p-value is corrected for the four traits.

# %%
def after(mn, cut):
    D = routes.with_columns(pl.int_range(pl.len()).over("nfl_id").alias("i"), pl.len().over("nfl_id").alias("tot")).filter(pl.col("tot") >= mn)
    pick = lambda q, pre: D.filter(q).group_by("nfl_id").agg(*[pl.col("adj_" + t).mean().alias(pre + t) for t in TRAITS])
    return pick(pl.col("i") >= cut, "later_").join(pick(pl.col("i") < cut, "early_"), on="nfl_id").join(workout, on="nfl_id").join(wr, on="nfl_id").sort("nfl_id")
checks = []
for mn, cut in ((200, 100), (150, 75), (150, 50), (120, 20), (300, 100)):
    D = after(mn, cut)
    for t in TRAITS: checks.append(dict(trait=t, min_routes=mn, after_route=cut, n=D.height, workout=sp(D[t].to_numpy(), D["later_" + t].to_numpy()), size_draft_removed=link(D, t, "later_" + t), early_routes_removed_too=link(D, t, "later_" + t, ctrl=("combine_weight", "pick", "early_" + t))))
checks = pl.DataFrame(checks); print(checks.filter(pl.col("trait") == "bend").with_columns(pl.selectors.float().round(2)))
D = after(200, 100); Y = D["draft_year"].to_numpy(); base_c = [D["combine_weight"].to_numpy(), D["pick"].to_numpy()]
A = np.column_stack([unit(residual(D[t].to_numpy(), base_c + [D["early_" + t].to_numpy()], Y)) for t in TRAITS]); B = np.column_stack([unit(residual(D["later_" + t].to_numpy(), base_c + [D["early_" + t].to_numpy()], Y)) for t in TRAITS]); obs = (A * B).sum(0); mx = []
for _ in range(10_000):
    i = np.arange(len(Y))
    for y in np.unique(Y):
        w = np.where(Y == y)[0]; i[w] = rng.permutation(w)
    mx.append(np.abs((A[i] * B).sum(0)).max())
mx = np.array(mx); add = {t: (float(o), float((1 + np.sum(mx >= abs(o))) / 10_001)) for t, o in zip(TRAITS, obs)}
nodag = drill.filter(pl.col("drill_name") != "DAGGER_ROUTE_LEFT").group_by("nfl_id").agg(pl.col("bend").mean().alias("bend_nodag")); Dn = D.join(nodag, on="nfl_id")
by = {int(y): (int((Y == y).sum()), sp(D["bend"].to_numpy()[Y == y], D["later_bend"].to_numpy()[Y == y])) for y in np.unique(Y)}
NUM["bend"] = dict(checks=checks.filter(pl.col("trait") == "bend").to_dicts(), adds_beyond_film=add, by_class=by, without_dagger=sp(Dn["bend_nodag"].to_numpy(), Dn["later_bend"].to_numpy()), separation_later=interval(both, "bend", "separation"))
print("adds beyond early NFL routes (partial r, family p):", {t: (round(v[0], 2), round(v[1], 3)) for t, v in add.items()}); print("bend by class:", by, "| without the dagger:", round(NUM["bend"]["without_dagger"], 2))

# %% [markdown]
# ## 7. The scout's card
# `gap` is how far apart two receivers must be, in standard deviations of the score, before the higher one is truly better about 80% of the time:
# $0.84\sqrt{2(1-R)/R}$, with $R$ the reliability. Most receivers in a class sit within two standard deviations of each other, so a gap above 3 almost never occurs.

# %%
gap = lambda R: 0.84 * np.sqrt(2 * (1 - R) / R)
card = pl.DataFrame([dict(trait=t, one_drill=round(rel[t]["single"], 2), full_workout=round(rel[t]["full"], 2), drills_for_050=rel[t]["need50"], gap_one_drill=round(gap(max(rel[t]["single"], 0.01)), 2), gap_workout=round(gap(rel[t]["full"]), 2), link_to_nfl=round(res[t][0], 2), routes_to_replace_it=curve[t]["sure"]) for t in TRAITS])
NUM["card"] = card.to_dicts(); card

# %% [markdown]
# A lookup for any receiver: pooled percentile with the range it could plausibly be (about 80%), after pulling the score toward average by its reliability.

# %%
from math import erf
phi = lambda z: 50 * (1 + erf(z / 2 ** 0.5))
def lookup(name):
    r = workout.join(wr, on="nfl_id").filter(pl.col("display_name") == name).row(0, named=True); out = []
    for t in TRAITS:
        R = rel[t]["full"]; z = (r[t] - workout[t].mean()) / workout[t].std() * np.sqrt(R); s = np.sqrt(1 - R); out.append(dict(trait=t, percentile=round(phi(z)), low=round(phi(z - 1.28 * s)), high=round(phi(z + 1.28 * s))))
    return pl.DataFrame(out)
print(star["display_name"]); lookup(star["display_name"])

# %% [markdown]
# ## 8. What we tried that did not work
# This analysis was exploratory and the order matters, so here is the full list. The dropped ideas were run in separate scripts and are not repeated here.
#
# | idea | what happened |
# |---|---|
# | One drill predicts one NFL trait, five position groups | The dagger bend looked best. It shrank once route type was removed and nearly vanished in the 2025 class (section 4). |
# | Receivers give away stop routes by starting slower | True on average, but not a stable player trait (split-half near zero), and already covered by other entrants. |
# | Short rest and long games slow receivers down | Effects under 0.1 yd/s; already covered by other entrants. |
# | Starting fast buys separation against man coverage | Our pre-set test on in and out routes missed its bar, and early speed was tied to how close the defender stood before the snap. |
# | Pool the workout | Kept. This notebook. |
#
# **Related public work.** "Grade the Workout, Not the Rep" (wonholee97) pools drills for several positions and reaches a similar view of reliability.
# "GRIP" (kaushikkaushik) argues for tiers and minimum gaps. "The Combine Can't See the Cut" (candiceevawilliams) supplied the short-clip rule used in section 2.
#
# *Data: NFL and Next Gen Stats via Kaggle, CC BY-NC 4.0. An AI coding assistant helped write and check this code.*

# %%
json.dump(NUM, open(f"{OUT}/numbers.json", "w"), indent=1, default=float); print("done")
