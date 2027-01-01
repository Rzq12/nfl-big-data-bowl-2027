"""Feasibility: 'release tax' = early speed lost when a defender lines up tight, with the Combine rep as the on-air reference."""
import sys,numpy as np,polars as pl
from scipy.stats import rankdata
P=sys.argv[1]+"/"; n=pl.read_parquet(P+"../stem_nfl.parquet"); V=["GO","POST","CORNER","IN","OUT","HITCH"]; rng=np.random.default_rng(5)
b=n.filter(pl.col("route_ran").is_in(V)&(pl.col("maxdep")>=7)&(pl.col("s0")<1)&~pl.col("in_motion_at_ball_snap").fill_null(False)&pl.col("cushion").is_not_null()).drop_nulls(["s3","s5"]).with_columns(pl.when(pl.col("cushion")<3).then(pl.lit("1 tight <3")).when(pl.col("cushion")<5).then(pl.lit("2 3-5")).when(pl.col("cushion")<7).then(pl.lit("3 5-7")).otherwise(pl.lit("4 off 7+")).alias("c"),(pl.col("team_coverage_man_zone")=="MAN_COVERAGE").alias("man"),pl.col("separation_at_pass_forward").alias("sep"),(pl.col("s5")-pl.col("s5").mean().over("route_ran","season")).alias("r"))
print(b.group_by("c","man").agg(pl.len(),pl.col("nfl_id").n_unique().alias("players"),pl.col("s3").mean().round(2),pl.col("s5").mean().round(2),pl.col("t5").mean().round(1),pl.col("sep").mean().round(2)).sort("c","man"))
def fe(d,x,y,ctrl):
    d=d.drop_nulls([x,y]).with_columns(pl.concat_str(["nfl_id","route_ran","season","man"],separator="_",ignore_nulls=True).alias("g")).filter(pl.len().over("g")>=2); D=d.select(*[(pl.col(v).cast(pl.Float64)-pl.col(v).cast(pl.Float64).mean().over("g")).alias(v) for v in [x,*ctrl,y]]); X=D.select(x,*ctrl).to_numpy(); Y=D[y].to_numpy(); u,inv=np.unique(d["nfl_id"].to_numpy(),return_inverse=True); A=np.linalg.pinv(X.T@X); be=A@X.T@Y; G=np.zeros((len(u),X.shape[1])); np.add.at(G,inv,X*(Y-X@be)[:,None]); s=(A@(G.T@G)@A*len(u)/(len(u)-1))[0,0]**.5; return f"{be[0]:+.3f} [{be[0]-1.96*s:+.3f},{be[0]+1.96*s:+.3f}] plays {len(Y)} players {len(u)}"
C=("cushion","maxdep","n","yards_to_go")
for c in ("1 tight <3","2 3-5","3 5-7","4 off 7+"):
    for m in (True,False): print(f"  {c:11} {'man ' if m else 'zone'} speed->separation",fe(b.filter((pl.col("c")==c)&(pl.col("man")==m)),"s5","sep",C))
b=b.with_columns((pl.col("cushion")<5).alias("pr"),(pl.col("game_id").rank("dense").over("nfl_id")%2).alias("h"))
def tax(d,by,k): return d.group_by(by).agg(pl.col("r").filter(pl.col("pr")).mean().alias("P"),pl.col("r").filter(pl.col("cushion")>=7).mean().alias("O"),pl.col("pr").sum().alias("np"),(pl.col("cushion")>=7).sum().alias("no")).filter((pl.col("np")>=k)&(pl.col("no")>=k)).with_columns((pl.col("O")-pl.col("P")).alias("tax"))
h=tax(b,["nfl_id","h"],15); j=h.filter(pl.col("h")==0).join(h.filter(pl.col("h")==1),on="nfl_id",suffix="_b"); sp=lambda a,c: float(np.corrcoef(rankdata(a),rankdata(c))[0,1])
t=tax(b,["nfl_id"],25); print(f"release tax: n={t.height} mean {t['tax'].mean():.2f} sd {t['tax'].std():.2f}; split-half n={j.height}: tax {sp(j['tax'],j['tax_b']):.2f}, pressed speed {sp(j['P'],j['P_b']):.2f}, off speed {sp(j['O'],j['O_b']):.2f}")
me=pl.read_parquet(P+"combine_results.parquet").select("nfl_id","draft_year","combine_weight","ten_yd_split","arm_length","vertical").join(pl.read_parquet(P+"players.parquet").select("nfl_id",pl.col("draft_overall_pick").fill_null(260).alias("pick")),on="nfl_id")
DR=["GO_ROUTE_RIGHT","CURL_ROUTE_RIGHT","COMEBACK_ROUTE_RIGHT","DAGGER_ROUTE_LEFT","SPEED_OUT_ROUTE_LEFT"]; c=pl.read_parquet(P+"../stem_combine.parquet").filter(pl.col("drill_name").is_in(DR)&(pl.col("lat5")<2)).drop_nulls("s5").with_columns((pl.col("s5")-pl.col("s5").median().over("drill_name","draft_year")).alias("z")).filter(pl.col("z").abs()<2).group_by("nfl_id").agg(pl.col("z").mean().alias("air"),pl.len().alias("k")).filter(pl.col("k")>=3)
u=t.join(me,on="nfl_id").join(c,on="nfl_id")
for x in ("air","ten_yd_split","combine_weight","arm_length"):
    s=u.drop_nulls(x); print(f"  {x:14} n={s.height} -> pressed speed {sp(s[x],s['P']):+.2f} | off speed {sp(s[x],s['O']):+.2f} | tax {sp(s[x],s['tax']):+.2f}")
print("cushion missing share",round(n["cushion"].null_count()/n.height,2))
