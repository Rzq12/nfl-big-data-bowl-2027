import re,os,sys,numpy as np,polars as pl
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"nb_source.py")).read(); cells=re.split(r"(?m)^# %%",src)[1:]
code=[c.partition("\n")[2] for c in cells if "[markdown]" not in c.partition("\n")[0]]
import matplotlib; matplotlib.use("Agg")
for c in code[:4]: exec(c)          # setup, data, combine traits, NFL traits
from scipy.stats import rankdata
def residual(v,ctrl,year):
    Z=np.column_stack([np.ones(len(v))]+[rankdata(c) for c in ctrl]+[(year==y).astype(float) for y in np.unique(year)[1:]]); r=rankdata(v).astype(float); return r-Z@np.linalg.lstsq(Z,r,rcond=None)[0]
rng=np.random.default_rng(3); sp=lambda a,b: float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
L=routes.with_columns(pl.int_range(pl.len()).over("nfl_id").alias("i"),pl.len().over("nfl_id").alias("tot"),pl.col("game_id").rank("dense").over("nfl_id").alias("g")).join(workout.select("nfl_id"),on="nfl_id",how="semi")
for mn,cut in ((200,100),(150,50),(150,75),(300,100),(120,20)):
    D=L.filter(pl.col("tot")>=mn); T=D.filter(pl.col("i")>=cut).group_by("nfl_id").agg(*[pl.col("adj_"+t).mean().alias("L_"+t) for t in TRAITS]).join(D.filter(pl.col("i")<cut).group_by("nfl_id").agg(*[pl.col("adj_"+t).mean().alias("E_"+t) for t in TRAITS]),on="nfl_id").join(workout,on="nfl_id").join(wr,on="nfl_id").sort("nfl_id")
    y=T["draft_year"].to_numpy(); C=[T["combine_weight"].to_numpy(),T["pick"].to_numpy()]; o=[]
    for t in TRAITS:
        a,l,e=(T[c].to_numpy() for c in (t,"L_"+t,"E_"+t)); p=np.corrcoef(residual(a,C,y),residual(l,C,y))[0,1]; pe=np.corrcoef(residual(a,C+[e],y),residual(l,C+[e],y))[0,1]
        bs=[(lambda i: sp(a[i],l[i]))(rng.integers(0,len(a),len(a))) for _ in range(400)]
        o.append(f"{t}: workout {sp(a,l):+.2f}[{np.quantile(bs,.025):+.2f},{np.quantile(bs,.975):+.2f}] partial {p:+.2f} | given early routes {pe:+.2f} | early {sp(e,l):+.2f}")
    print(f"min {mn}, target after route {cut}, n={T.height}"); [print("   ",z) for z in o]
D=L.filter(pl.col("tot")>=200); T=D.filter(pl.col("i")>=100).group_by("nfl_id").agg(pl.col("adj_bend").mean().alias("l")).join(workout.select("nfl_id","bend"),on="nfl_id").join(wr,on="nfl_id")
print("bend by class:",{y:(s.height,round(sp(s["bend"],s["l"]),2)) for y in (2023,2024,2025) for s in [T.filter(pl.col("draft_year")==y)]})
E1=D.filter(pl.col("i")<100).with_columns((pl.col("i")%2).alias("h")).group_by("nfl_id","h").agg(pl.col("adj_bend").mean()).pivot("h",index="nfl_id",values="adj_bend"); print("bend odd/even inside first 100 routes",round(sp(E1["0"],E1["1"]),2))
# without dagger: is the pooled bend just the dagger again?
w2=drill.filter(pl.col("drill_name")!="DAGGER_ROUTE_LEFT").group_by("nfl_id").agg(pl.col("bend").mean().alias("b2")); U=T.join(w2,on="nfl_id"); print("pooled bend without dagger -> later",round(sp(U["b2"],U["l"]),2))
brk=["DAGGER_ROUTE_LEFT","SLANT_ROUTE_LEFT","CURL_ROUTE_RIGHT","COMEBACK_ROUTE_RIGHT","SLOT_STRIKE_ROUTE_LEFT","SLOT_SAIL_ROUTE_RIGHT","SPEED_OUT_ROUTE_LEFT","POST_CORNER_ROUTE_RIGHT","POST_CORNER_ROUTE_LEFT"]
