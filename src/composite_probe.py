"""Pool every WR drill rep into one workout score per trait. Is it more repeatable, and does it transfer?"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from scipy.stats import rankdata
from wr_lib import meta
P=sys.argv[1]+"/"; C=pl.read_parquet(P+"../wr_combine.parquet").filter(pl.col("drill_type")=="SKILL_DRILLS_WR"); N=pl.read_parquet(P+"../wr_plays.parquet"); M=meta(P)
T=["speed","burst","brake","bend"]; rng=np.random.default_rng(7); sp=lambda a,b: float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
# z-score inside drill x class, clipped; rep-length screen: drop drill-years under 70% of the drill's other-year median length
ln=C.group_by("drill_name","draft_year").agg(pl.col("n").median().alias("m")); bad=[(a,b) for a,b,m in ln.iter_rows() for o in [ln.filter((pl.col("drill_name")==a)&(pl.col("draft_year")!=b))["m"].median()] if o and m<.7*o]; print("truncated drill-years dropped:",bad)
C=C.filter(~pl.struct("drill_name","draft_year").map_elements(lambda s:(s["drill_name"],s["draft_year"]) in bad,return_dtype=pl.Boolean))
C=C.with_columns(*[((pl.col(t)-pl.col(t).median().over("drill_name","draft_year"))/pl.col(t).std().over("drill_name","draft_year")).clip(-3,3).alias(t) for t in T])
D=C.group_by("nfl_id","drill_name").agg(*[pl.col(t).mean() for t in T]); comp=D.group_by("nfl_id").agg(pl.len().alias("nd"),*[pl.col(t).mean() for t in T]).filter(pl.col("nd")>=8)
print("players with >=8 drills",comp.height,"median drills",comp["nd"].median())
print("\nWorkout-score reliability (random halves of drills, Spearman-Brown, 300 splits) vs mean single drill-to-drill r")
for t in T:
    W=D.join(comp.select("nfl_id"),on="nfl_id").pivot("drill_name",index="nfl_id",values=t).drop("nfl_id").to_numpy().astype(float); r=[]
    for _ in range(300):
        p=rng.permutation(W.shape[1]); a=np.nanmean(W[:,p[:W.shape[1]//2]],1); b=np.nanmean(W[:,p[W.shape[1]//2:]],1); ok=~np.isnan(a+b); q=np.corrcoef(a[ok],b[ok])[0,1]; r.append(2*q/(1+q))
    prs=[np.corrcoef(W[k,i],W[k,j])[0,1] for i in range(W.shape[1]) for j in range(i) for k in [~np.isnan(W[:,i]+W[:,j])] if k.sum()>30]
    print(f"  {t:6} single {np.mean(prs):.2f}  workout {np.mean(r):.2f}")
n=N.filter(pl.col("route_ran").is_not_null()&~pl.col("route_ran").is_in(["SCREEN","FLAT","ANGLE","WHEEL"])&(pl.col("play_nullified_by_penalty")!="Y"))
adj=lambda df,c,by: df.with_columns((pl.col(c)-pl.col(c).mean().over(by)).alias("a_"+c))
for t in T: n=adj(n,t,["route_ran","season"])
n=n.with_columns(pl.col("rec_yards").fill_null(0).alias("ry"))
n=adj(n,"separation_at_pass_forward",["route_ran","season","team_coverage_man_zone"]); man=pl.col("team_coverage_man_zone")=="MAN_COVERAGE"
pn=n.group_by("nfl_id").agg(pl.len().alias("plays"),*[pl.col("a_"+t).mean().alias("N_"+t) for t in T],pl.col("a_separation_at_pass_forward").mean().alias("sep"),pl.col("a_separation_at_pass_forward").filter(man).mean().alias("sep_man"),pl.col("a_separation_at_pass_forward").filter(man).count().alias("nman"),pl.col("ry").mean().alias("yprr")).filter(pl.col("plays")>=100)
U=comp.join(pn,on="nfl_id").join(M,on="nfl_id")
def part(s,a,b,ctrl=("combine_weight","pick")):
    Z=np.column_stack([np.ones(s.height)]+[rankdata(s[z].to_numpy()) for z in ctrl]+[(s["draft_year"]==y).to_numpy().astype(float) for y in (2024,2025)]); r=lambda v:(lambda q:q-Z@np.linalg.lstsq(Z,q,rcond=None)[0])(rankdata(v)); return float(np.corrcoef(r(s[a].to_numpy()),r(s[b].to_numpy()))[0,1])
def ci(s,a,b,**k): x=[part(s[rng.integers(0,s.height,s.height).tolist()],a,b,**k) for _ in range(1000)]; return f"{part(s,a,b,**k):+.2f} [{np.quantile(x,.025):+.2f},{np.quantile(x,.975):+.2f}]"
print("\nWorkout score -> NFL, partial rank r | weight, pick, class. n =",U.height)
for t in T: print(f"  {t:6} same trait {ci(U,t,'N_'+t)} | separation {ci(U,t,'sep')} | sep vs man {ci(U.filter(pl.col('nman')>=25),t,'sep_man')} | yards/route {ci(U,t,'yprr')}  by class same-trait:",{y:round(float(np.corrcoef(rankdata(s[t]),rankdata(s['N_'+t]))[0,1]),2) for y in (2023,2024,2025) for s in [U.filter(pl.col('draft_year')==y)]})
V=U.drop_nulls("forty"); print("\nSpeed: n with 40 time",V.height,"| 40 time -> NFL speed",ci(V,"forty","N_speed"),"| workout speed -> NFL speed, also | 40 time",ci(V,"speed","N_speed",ctrl=("combine_weight","pick","forty")))
print("Cross-trait map (row = workout score, col = NFL trait)"); print(pl.DataFrame([[t]+[round(part(U,t,"N_"+z),2) for z in T] for t in T],schema=["workout"]+T,orient="row"))
print("NFL trait -> sep vs man:",{t:ci(U.filter(pl.col("nman")>=25),"N_"+t,"sep_man") for t in T})
U.write_parquet(P+"../wr_players.parquet")
