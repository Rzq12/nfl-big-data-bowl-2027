"""Shared WR kinematics: one pipeline for Combine reps and NFL routes."""
import numpy as np, polars as pl
ALI={"SPEED_OUT_LEFT":"SPEED_OUT_ROUTE_LEFT"}
def kin(lf,keys,extra=()):
    """3-frame smoothed x/y -> speed, tangential and lateral acceleration, per frame."""
    o=lambda e:e.over(keys)
    lf=lf.with_columns(o(pl.col("x").rolling_mean(3,center=True)).alias("xs"),o(pl.col("y").rolling_mean(3,center=True)).alias("ys"))
    lf=lf.with_columns(o((pl.col("xs").shift(-1)-pl.col("xs").shift(1))*5).alias("vx"),o((pl.col("ys").shift(-1)-pl.col("ys").shift(1))*5).alias("vy"))
    lf=lf.with_columns(o((pl.col("vx").shift(-1)-pl.col("vx").shift(1))*5).alias("ax"),o((pl.col("vy").shift(-1)-pl.col("vy").shift(1))*5).alias("ay"),(pl.col("vx")**2+pl.col("vy")**2).sqrt().alias("v"))
    return lf.filter(pl.col("v").is_between(0.5,13)).with_columns(((pl.col("vx")*pl.col("ax")+pl.col("vy")*pl.col("ay"))/pl.col("v")).alias("at"),((pl.col("vx")*pl.col("ay")-pl.col("vy")*pl.col("ax")).abs()/pl.col("v")).alias("al")).filter((pl.col("at").abs()<15)&(pl.col("al")<15))
def summ(lf,keys):
    return lf.group_by(keys).agg(pl.len().alias("n"),pl.col("v").max().alias("speed"),pl.col("at").quantile(.95).alias("burst"),(-pl.col("at").quantile(.05)).alias("brake"),
      pl.col("al").quantile(.95).alias("bend"),pl.col("al").quantile(.90).alias("bend90"),pl.col("al").max().alias("bendmax"),pl.col("al").mean().alias("bendmean"))
def combine(P):
    k=["nfl_id","draft_year","drill_type","drill_name","event_id"]
    f=pl.scan_parquet(P+"combine_tracking.parquet").filter((pl.col("entity_type")=="PLAYER")&pl.col("drill_type").is_in(["SKILL_DRILLS_WR","FORTY_YARD_DASH","SHORT_SHUTTLE","THREE_CONE_DRILL"])).with_columns(pl.col("drill_name").replace(ALI)).sort(k+["time"])
    return summ(kin(f,k),k).filter(pl.col("n")>=10).collect()
def nfl(P):
    """Regular-season WR plays: snap to first of catch/incompletion/tackle or 4.5 s, joined to the route label."""
    g=pl.scan_parquet(P+"games.parquet").filter(pl.col("season_type")=="REG").select("game_id","season")
    wr=pl.scan_parquet(P+"combine_results.parquet").filter(pl.col("combine_position")=="WR").select("nfl_id")
    k=["nfl_id","game_id","play_id"]; out=[]
    for y in (2023,2024,2025):
        f=pl.scan_parquet(P+f"game_tracking_{y}.parquet").join(wr,on="nfl_id",how="semi").join(g,on="game_id",how="semi").select(k+["time","x","y","event"]).sort(k+["time"])
        f=f.with_columns((pl.col("event")=="ball_snap").fill_null(False).cum_sum().over(k).alias("post"),pl.col("event").is_in(["pass_arrived","pass_outcome_caught","pass_outcome_incomplete","qb_sack","tackle","out_of_bounds"]).fill_null(False).cum_sum().over(k).alias("end"))
        f=f.filter((pl.col("post")>0)&(pl.col("end")==0)).with_columns(pl.int_range(pl.len()).over(k).alias("fr")).filter(pl.col("fr")<=45)
        out.append(summ(kin(f,k),k).filter(pl.col("n")>=12).collect().with_columns(pl.lit(y).alias("season")))
    pp=pl.read_parquet(P+"player_play.parquet",columns=["game_id","play_id","nfl_id","route_ran","separation_at_pass_forward","cushion","team_coverage_man_zone","target","rec_yards","play_nullified_by_penalty","pass_result","yards_after_catch","expected_yards_after_catch","receiver_alignment"])
    return pl.concat(out).join(pp,on=["game_id","play_id","nfl_id"],how="left")
def meta(P):
    return pl.read_parquet(P+"combine_results.parquet").filter(pl.col("combine_position")=="WR").select("nfl_id","draft_year","combine_height","combine_weight","forty","ten_yd_split","three_cone","short_shuttle","ngs_athleticism_score").join(pl.read_parquet(P+"players.parquet").select("nfl_id","display_name",pl.col("draft_overall_pick").fill_null(260).alias("pick")),on="nfl_id")
