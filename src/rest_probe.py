"""Does a WR slow down with short rest / accumulated running? NFL (within player) and Combine (rep order)."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from scipy.stats import rankdata
from wr_lib import meta
P=sys.argv[1]+"/"; M=meta(P); pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(170)
g=pl.scan_parquet(P+"games.parquet").filter(pl.col("season_type")=="REG").select("game_id","season"); wr=pl.scan_parquet(P+"combine_results.parquet").filter(pl.col("combine_position")=="WR").select("nfl_id")
k=["nfl_id","game_id","play_id"]; o=[]
for y in (2023,2024,2025):
    f=pl.scan_parquet(P+f"game_tracking_{y}.parquet").join(wr,on="nfl_id",how="semi").join(g,on="game_id",how="semi").select(k+["time","x","y","s","event"]).with_columns(pl.col("time").str.to_datetime(strict=False)).sort(k+["time"])
    f=f.with_columns((pl.col("event")=="ball_snap").fill_null(False).cum_sum().over(k).alias("post")).filter(pl.col("post")>0)
    o.append(f.group_by(k).agg(pl.col("time").first().alias("t0"),pl.col("time").last().alias("t1"),pl.len().alias("fr"),(pl.col("s").clip(0,13)*.1).sum().alias("yds"),(pl.col("s").clip(0,13)*.1).filter(pl.col("s")>7).sum().alias("hi"),pl.col("s").max().alias("vmax")).collect())
L=pl.concat(o).sort("nfl_id","game_id","t0")
ov=lambda e:e.over("nfl_id","game_id")
L=L.with_columns((pl.col("t0")-ov(pl.col("t1").shift(1))).dt.total_milliseconds().truediv(1000).alias("rest"),ov(pl.col("yds").shift(1)).alias("prev_yds"),ov(pl.col("hi").shift(1)).alias("prev_hi"),(ov(pl.col("yds").cum_sum())-pl.col("yds")).alias("cum_yds"),ov(pl.int_range(pl.len())).alias("snap"))
S=pl.read_parquet(P+"../stem_nfl.parquet").select(k+["season","route_ran","s3","s5","s7","maxdep","s0","cushion","in_motion_at_ball_snap","team_coverage_man_zone","separation_at_pass_forward","down","yards_to_go"])
d=S.join(L,on=k).filter(pl.col("route_ran").is_in(["GO","POST","CORNER","CROSS","IN","OUT","HITCH"])&(pl.col("s0")<1)&~pl.col("in_motion_at_ball_snap").fill_null(False)).drop_nulls("s5").with_columns(pl.col("cushion").fill_null(pl.col("cushion").median()).alias("cu"))
print("rest quantiles",[round(d["rest"].quantile(q),1) for q in (.05,.25,.5,.75,.95)],"plays",d.height)
# residual speed at 5 yd: player x route effects, cushion, season handled by player x season
y=d["s5"].to_numpy(); e=d.with_columns((pl.col("s5")-pl.col("s5").mean().over("route_ran")).alias("r")).with_columns((pl.col("r")-pl.col("r").mean().over("nfl_id","season")).alias("r"))
X=np.column_stack([np.ones(e.height),e["cu"],e["cu"]**2]); e=e.with_columns(pl.Series("r",e["r"].to_numpy()-X@np.linalg.lstsq(X,e["r"].to_numpy(),rcond=None)[0]))
e=e.with_columns(pl.when(pl.col("rest").is_null()).then(pl.lit("first")).when(pl.col("rest")<25).then(pl.lit("a <25s")).when(pl.col("rest")<35).then(pl.lit("b 25-35")).when(pl.col("rest")<50).then(pl.lit("c 35-50")).when(pl.col("rest")<90).then(pl.lit("d 50-90")).when(pl.col("rest")<240).then(pl.lit("e 90-240")).otherwise(pl.lit("f >240")).alias("rb"),pl.when(pl.col("prev_yds")>=25).then(pl.lit("long")).otherwise(pl.lit("short")).alias("pv"))
print(e.group_by("rb","pv").agg(pl.len(),pl.col("r").mean().round(3),(pl.col("r").std()/pl.len().sqrt()).round(3).alias("se")).sort("rb","pv"))
print("by cumulative route yards",e.with_columns((pl.col("cum_yds")//150).clip(0,5).alias("c")).group_by("c").agg(pl.len(),pl.col("r").mean().round(3),(pl.col("r").std()/pl.len().sqrt()).round(3).alias("se")).sort("c"))
# player-level slope reliability: short-rest (<40s) minus long-rest (>90 s) stem speed
e=e.with_columns((pl.col("game_id").rank("dense").over("nfl_id")%2).alias("half"))
def drop(df,by,m): return df.group_by(by).agg((pl.col("r").filter(pl.col("rest")<40).mean()-pl.col("r").filter(pl.col("rest")>=90).mean()).alias("drop"),(pl.col("rest")<40).sum().alias("ns"),(pl.col("rest")>=90).sum().alias("nl")).filter((pl.col("ns")>=m)&(pl.col("nl")>=m))
h=drop(e,["nfl_id","half"],20); j=h.filter(pl.col("half")==0).join(h.filter(pl.col("half")==1),on="nfl_id",suffix="_b"); sp=lambda a,b: float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
t=drop(e,["nfl_id"],40); print(f"player drop: n={t.height} mean {t['drop'].mean():.3f} sd {t['drop'].std():.3f}; split-half n={j.height} {sp(j['drop'],j['drop_b']):.2f}")
# Combine: order, rest and residual speed
c=pl.scan_parquet(P+"combine_tracking.parquet").filter((pl.col("entity_type")=="PLAYER")&(pl.col("drill_type")=="SKILL_DRILLS_WR")).with_columns(pl.col("time").str.to_datetime(strict=False)).group_by("nfl_id","draft_year","drill_name","event_id").agg(pl.col("time").min().alias("t0"),pl.col("time").max().alias("t1"),pl.col("s").max().alias("vmax"),pl.col("s").filter(pl.int_range(pl.len())<=20).last().alias("s2")).collect().sort("nfl_id","t0")
c=c.with_columns((pl.col("t0")-pl.col("t1").shift(1).over("nfl_id")).dt.total_milliseconds().truediv(1000).alias("rest"),pl.int_range(pl.len()).over("nfl_id").alias("ord"),(pl.col("vmax")-pl.col("vmax").median().over("drill_name","draft_year")).alias("z"))
print("Combine rest s quantiles",[round(c["rest"].drop_nulls().quantile(q)) for q in (.05,.25,.5,.75,.95)],"reps/player",c.group_by("nfl_id").len()["len"].median())
sl=c.group_by("nfl_id").agg(pl.corr("ord","z").alias("rho"),(pl.cov("ord","z")/pl.col("ord").var()).alias("slope"),pl.len()).filter(pl.col("len")>=10)
ho=c.with_columns((pl.col("ord")%2).alias("h")).group_by("nfl_id","h").agg((pl.cov("ord","z")/pl.col("ord").var()).alias("slope"),pl.len()).filter(pl.col("len")>=5); jj=ho.filter(pl.col("h")==0).join(ho.filter(pl.col("h")==1),on="nfl_id",suffix="_b")
print(f"Combine fade slope n={sl.height} sd {sl['slope'].std():.3f} yd/s per rep; odd/even reps reliability {sp(jj['slope'],jj['slope_b']):.2f} n={jj.height}")
u=sl.join(t,on="nfl_id"); print(f"Combine fade -> NFL short-rest drop: n={u.height} rho={sp(u['slope'],u['drop']):+.2f}")
