import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from scipy.stats import rankdata
from wr_lib import *
P=sys.argv[1]+"/"
C=combine(P); N=nfl(P); M=meta(P)
N.write_parquet(P+"../wr_plays.parquet"); C.write_parquet(P+"../wr_combine.parquet")
print("NFL WR plays",N.height,"players",N["nfl_id"].n_unique()); print(N.group_by("route_ran").agg(pl.len(),pl.col("bend").mean().round(2),pl.col("brake").mean().round(2),pl.col("speed").mean().round(2)).sort("len",descending=True))
T=["speed","burst","brake","bend","bend90","bendmax","bendmean"]
N=N.filter(pl.col("route_ran").is_not_null()&(pl.col("play_nullified_by_penalty")!="Y"))
# three versions of the NFL trait: raw p90 (scan), raw mean, route x season adjusted mean
A=N.with_columns(*[(pl.col(t)-pl.col(t).mean().over("route_ran","season")).alias(t+"_adj") for t in T])
pl_=A.group_by("nfl_id").agg(pl.len().alias("plays"),*[pl.col(t).quantile(.9).alias(t+"_p90") for t in T],*[pl.col(t).mean().alias(t+"_mean") for t in T],*[pl.col(t+"_adj").mean() for t in T]).filter(pl.col("plays")>=100)
c=C.with_columns(*[(pl.col(t)-pl.col(t).median().over("drill_name","draft_year")).alias(t) for t in T]).group_by("nfl_id","drill_name").agg(*[pl.col(t).mean() for t in T])
def part(s,a,b,ctrl):
    Z=np.column_stack([np.ones(s.height)]+[rankdata(s[z].to_numpy()) for z in ctrl]+[(s["draft_year"]==y).to_numpy().astype(float) for y in (2024,2025) if 0<(s["draft_year"]==y).sum()<s.height])
    r=lambda v:(lambda q:q-Z@np.linalg.lstsq(Z,q,rcond=None)[0])(rankdata(v)); return np.corrcoef(r(s[a].to_numpy()),r(s[b].to_numpy()))[0,1]
D=c.filter(pl.col("drill_name")=="DAGGER_ROUTE_LEFT").join(pl_,on="nfl_id").join(M,on="nfl_id"); W=["combine_weight","pick"]
print("\nDAGGER, n=",D.height)
for bt in ("bend","bend90","bendmax","bendmean"): print(f"  combine {bt:9}",{k:round(float(part(D,bt,bt+'_'+k,W)),2) for k in ("p90","mean","adj")})
rng=np.random.default_rng(1)
for tgt in ("bend_p90","bend_adj"):
    b=[part(D[rng.integers(0,D.height,D.height).tolist()],"bend",tgt,W) for _ in range(2000)]; print(f"  {tgt}: r={part(D,'bend',tgt,W):.2f} 95% CI [{np.quantile(b,.025):.2f},{np.quantile(b,.975):.2f}]")
    print("   per class:",{y:(s.height,round(float(part(s,"bend",tgt,W)),2)) for y in (2023,2024,2025) for s in [D.filter(pl.col("draft_year")==y)]},"| leave-one-class-out:",{y:round(float(part(D.filter(pl.col("draft_year")!=y),"bend",tgt,W)),2) for y in (2023,2024,2025)})
    E_=D.drop_nulls("forty"); F=c.filter(pl.col("drill_name")=="FORTY_YARD_DASH").select("nfl_id",pl.col("speed").alias("v40")); E2=D.join(F,on="nfl_id"); print("   + control tracked 40 speed: n",E2.height,round(float(part(E2,"bend",tgt,W+["v40"])),2),"(without, same n:",round(float(part(E2,"bend",tgt,W)),2),")")
for k in ("p90","adj"):
    print(f"\nAll WR drills x trait, NFL trait version = {k}"); rows=[]
    for (dn,),s in c.group_by("drill_name"):
        s=s.join(pl_,on="nfl_id").join(M,on="nfl_id")
        if s.height>=35: rows.append((dn,s.height,*[round(float(part(s,t,t+"_"+k,W)),2) for t in T[:4]]))
    print(pl.DataFrame(rows,schema=["drill","n"]+T[:4],orient="row").sort("bend",descending=True))
