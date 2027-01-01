import sys, polars as pl
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_cols(30); pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_hide_dataframe_shape(True); pl.Config.set_tbl_width_chars(200)
P=sys.argv[1]+"/"
R=lambda n: pl.read_parquet(P+n+".parquet")
pl_,cr,ct,cs=R("players"),R("combine_results"),R("combine_tracking"),R("player_career_successes")
print(cr.group_by("combine_position","draft_year").len().pivot("draft_year",index="combine_position",values="len").sort("combine_position"))
print(cr.null_count().transpose(include_header=True).filter(pl.col("column_0")>0))
d=ct.filter(pl.col("entity_type")=="PLAYER").group_by("event_id","nfl_id","draft_year","drill_type","drill_name","attempt").agg(pl.len().alias("fr"),pl.col("s").max().alias("vmax"))
print(d.group_by("drill_type","drill_name").agg(pl.col("nfl_id").n_unique().alias("players"),pl.len().alias("reps"),
   *[pl.col("nfl_id").filter(pl.col("draft_year")==y).n_unique().alias(f"p{y}") for y in (2023,2024,2025)],pl.col("fr").median().alias("med_frames"),pl.col("vmax").median().round(2)).sort("drill_type","players",descending=[False,True]))
pp=pl.scan_parquet(P+"player_play.parquet"); g=pl.scan_parquet(P+"games.parquet")
x=pp.join(g.select("game_id","season","season_type"),on="game_id").filter(pl.col("season_type")=="REG")
pc=x.group_by("nfl_id").len().collect().join(cr.select("nfl_id","combine_position","draft_year"),on="nfl_id")
print(pc.group_by("combine_position").agg(pl.len().alias("players"),pl.col("len").median().alias("med_plays"),(pl.col("len")>=200).sum().alias("ge200")).sort("combine_position"))
print(x.select(pl.col("blitzing").cast(pl.Int64).sum().alias("pass_rush_snaps"),pl.col("time_to_pressure").is_not_null().sum().alias("pressures"),pl.col("pressure_allowed").cast(pl.Int64).sum(),pl.col("target").cast(pl.Int64).sum(),pl.col("separation_at_pass_forward").is_not_null().sum().alias("sep"),pl.col("coverage_assignment").is_not_null().sum().alias("cov"),pl.col("player_get_off").is_not_null().sum().alias("getoff")).collect())
