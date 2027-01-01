import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from wr_lib import *
P=sys.argv[1]+"/"; pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(190)
D=[2,3,4,5,6]
def depth(lf,keys):
    """Add depth gained along the field axis since first frame, and lateral drift; direction = sign of the first 2 s of movement."""
    lf=lf.with_columns(pl.int_range(pl.len()).over(keys).alias("fr"))
    lf=lf.with_columns(pl.col("x").first().over(keys).alias("x0"),pl.col("y").first().over(keys).alias("y0"),(pl.col("x").filter(pl.col("fr")<=20).last()-pl.col("x").first()).sign().over(keys).alias("dr"))
    return lf.with_columns(((pl.col("x")-pl.col("x0"))*pl.col("dr")).alias("dep"),(pl.col("y")-pl.col("y0")).abs().alias("lat"))
def at(lf,keys):
    return lf.group_by(keys).agg(pl.len().alias("n"),pl.col("dep").max().alias("maxdep"),pl.col("s").first().alias("s0"),*[pl.col("s").filter(pl.col("dep")>=d).first().alias(f"s{d}") for d in D],*[pl.col("fr").filter(pl.col("dep")>=d).first().alias(f"t{d}") for d in D],pl.col("lat").filter(pl.col("dep")>=5).first().alias("lat5"),
        (pl.col("s").filter(pl.col("dep")>=7).first()).alias("s7"))
k=["nfl_id","draft_year","drill_name","event_id"]
c=at(depth(pl.scan_parquet(P+"combine_tracking.parquet").filter((pl.col("entity_type")=="PLAYER")&(pl.col("drill_type")=="SKILL_DRILLS_WR")).with_columns(pl.col("drill_name").replace(ALI)).sort(k+["time"]),k),k).collect()
print(c.group_by("drill_name","draft_year").agg(pl.len(),*[pl.col(z).median().round(2) for z in ("s0","maxdep","s3","s5","s7","t5","lat5")]).sort("drill_name","draft_year").filter(pl.col("drill_name").str.contains("GO_|CURL|COME|DAGG|SAIL|POST|STRIKE|OUT_R")))
c.write_parquet(P+"../stem_combine.parquet")
g=pl.scan_parquet(P+"games.parquet").filter(pl.col("season_type")=="REG").select("game_id","season","week"); wr=pl.scan_parquet(P+"combine_results.parquet").filter(pl.col("combine_position")=="WR").select("nfl_id")
k=["nfl_id","game_id","play_id"]; o=[]
for y in (2023,2024,2025):
    f=pl.scan_parquet(P+f"game_tracking_{y}.parquet").join(wr,on="nfl_id",how="semi").join(g,on="game_id",how="semi").select(k+["time","x","y","s","event"]).sort(k+["time"])
    f=f.with_columns((pl.col("event")=="ball_snap").fill_null(False).cum_sum().over(k).alias("post"),pl.col("event").is_in(["pass_forward","qb_sack","tackle","out_of_bounds","pass_arrived"]).fill_null(False).cum_sum().over(k).alias("end")).filter((pl.col("post")>0)&(pl.col("end")==0))
    o.append(at(depth(f,k),k).collect())
n=pl.concat(o).join(g.collect(),on="game_id").join(pl.read_parquet(P+"player_play.parquet",columns=["game_id","play_id","nfl_id","route_ran","separation_at_pass_forward","cushion","team_coverage_man_zone","team_coverage_type","target","pass_length","play_nullified_by_penalty","in_motion_at_ball_snap","down","yards_to_go","dropback_duration","lined_up_position","expected_points_added","pass_result","rec_yards"]),on=["game_id","play_id","nfl_id"])
n=n.filter(pl.col("play_nullified_by_penalty")!="Y"); n.write_parquet(P+"../stem_nfl.parquet")
print(n.group_by("route_ran").agg(pl.len(),*[pl.col(z).median().round(2) for z in ("s0","maxdep","s3","s4","s5","s7","t5","cushion","separation_at_pass_forward")],pl.col("separation_at_pass_forward").count().alias("nsep"),(pl.col("maxdep")>=8).mean().round(2).alias("ge8")).sort("len",descending=True))
