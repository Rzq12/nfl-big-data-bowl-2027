"""Exploratory: early speed vs man across all vertical-stem routes, man-zone contrast, falsification, Combine link."""
import sys,numpy as np,polars as pl
from scipy.stats import rankdata
P=sys.argv[1]+"/"; n=pl.read_parquet(P+"../stem_nfl.parquet"); rng=np.random.default_rng(11)
V=["GO","POST","CORNER","IN","OUT","HITCH"]
b=n.filter(pl.col("route_ran").is_in(V)&(pl.col("maxdep")>=7)&(pl.col("lat5")<2)&(pl.col("s0")<1)&~pl.col("in_motion_at_ball_snap").fill_null(False)&pl.col("separation_at_pass_forward").is_not_null()&pl.col("cushion").is_not_null()&pl.col("team_coverage_man_zone").is_in(["MAN_COVERAGE","ZONE_COVERAGE"])).drop_nulls(["s3","s5","t5"])
b=b.with_columns((pl.col("team_coverage_man_zone")=="MAN_COVERAGE").alias("man"),pl.col("cushion").alias("cu"),(pl.col("cushion")**2).alias("cu2"),pl.col("separation_at_pass_forward").alias("sep"),pl.col("target").cast(pl.Float64).alias("tg"))
def prep(d,xs,y): 
    d=d.with_columns(pl.concat_str(["nfl_id","route_ran","season","man"],separator="_").alias("g")).filter(pl.len().over("g")>=2)
    D=d.select(*[(pl.col(v).cast(pl.Float64)-pl.col(v).cast(pl.Float64).mean().over("g")).alias(v) for v in [*xs,y]]); return d,D
def fit(d,x="s5",y="sep",ctrl=("cu","cu2","maxdep","n","yards_to_go")):
    d,D=prep(d,[x,*ctrl],y); X=D.select(x,*ctrl).to_numpy(); Y=D[y].to_numpy(); u,inv=np.unique(d["nfl_id"].to_numpy(),return_inverse=True)
    A=np.linalg.pinv(X.T@X); be=A@X.T@Y; G=np.zeros((len(u),X.shape[1])); np.add.at(G,inv,X*(Y-X@be)[:,None]); k=len(u); return be[0],(A@(G.T@G)@A*k/(k-1))[0,0]**.5,len(Y),k,X[:,0].std()
def show(l,*a,**k): r=fit(*a,**k); print(f"{l:44} {r[0]:+.3f} [{r[0]-1.96*r[1]:+.3f},{r[0]+1.96*r[1]:+.3f}] z={r[0]/r[1]:+.1f} plays {r[2]} players {r[3]} within-sd {r[4]:.2f}"); return r
M=pl.col("man"); m=show("six routes, man",b.filter(M)); z=show("six routes, zone",b.filter(~M)); d=m[0]-z[0]; se=(m[1]**2+z[1]**2)**.5; print(f"  man - zone {d:+.3f} z={d/se:.1f}")
for s in (2023,2024,2025): show(f"  man, {s}",b.filter(M&(pl.col("season")==s)))
show("  man, cushion >=7 (no jam possible)",b.filter(M&(pl.col("cushion")>=7))); show("  man, first 3 yd",b.filter(M),x="s3"); show("  man, no controls but cushion",b.filter(M),ctrl=("cu","cu2")); show("  man, targeted only",b.filter(M&(pl.col("tg")==1))); show("  man, depth control only",b.filter(M),ctrl=("cu","cu2","maxdep"))
print("falsification / secondary"); show("  outcome = cushion, man (should be ~0)",b.filter(M),y="cu",ctrl=("maxdep","n","yards_to_go")); show("  outcome = targeted, man",b.filter(M),y="tg")
# permutation: shuffle stem speed inside player x route x season x coverage
D0,D=prep(b.filter(M),["s5","cu","cu2","maxdep","n","yards_to_go"],"sep"); C=D.select("cu","cu2","maxdep","n","yards_to_go").to_numpy(); H=np.linalg.pinv(C); ry=(lambda y:y-C@(H@y))(D["sep"].to_numpy()); gi=np.unique(D0["g"].to_numpy(),return_inverse=True)[1]; s=D["s5"].to_numpy(); o0=np.argsort(gi,kind="stable")
def slope(x): x=x-C@(H@x); return x@ry/(x@x)
ob=slope(s); nul=[]
for _ in range(4000): p=np.lexsort((rng.random(len(s)),gi)); q=np.empty_like(s); q[o0]=s[p]; nul.append(slope(q))
print(f"  permutation p={(1+np.sum(np.abs(nul)>=abs(ob)))/4001:.5f}")
# Combine link: on-air early speed (route drills with a straight stem) vs NFL early speed, and share of it used
DR=["GO_ROUTE_RIGHT","CURL_ROUTE_RIGHT","COMEBACK_ROUTE_RIGHT","DAGGER_ROUTE_LEFT","SPEED_OUT_ROUTE_LEFT"]
c=pl.read_parquet(P+"../stem_combine.parquet").filter(pl.col("drill_name").is_in(DR)).drop_nulls("s5").filter(pl.col("lat5")<2); c=c.with_columns((pl.col("s5")-pl.col("s5").median().over("drill_name","draft_year")).alias("z")).filter(pl.col("z").abs()<2)
W=c.group_by("nfl_id","drill_name").agg(pl.col("z").mean(),pl.col("s5").mean()); w=W.pivot("drill_name",index="nfl_id",values="z"); Q=w.select(DR).to_numpy().astype(float); R=[np.corrcoef(Q[k,i],Q[k,j])[0,1] for i in range(5) for j in range(i) for k in [~np.isnan(Q[:,i]+Q[:,j])]]; rb=np.mean(R); print(f"\nCombine early speed: mean drill-to-drill r {rb:.2f}; 5-drill reliability {5*rb/(1+4*rb):.2f}; players {w.height}")
pc=W.group_by("nfl_id").agg(pl.len().alias("nd"),pl.col("z").mean().alias("cz"),pl.col("s5").median().alias("c5")).filter(pl.col("nd")>=3)
a=n.filter(pl.col("route_ran").is_in(V)&(pl.col("maxdep")>=7)&(pl.col("lat5")<2)&(pl.col("s0")<1)&~pl.col("in_motion_at_ball_snap").fill_null(False)).drop_nulls("s5").with_columns((pl.col("s5")-pl.col("s5").mean().over("route_ran","season")).alias("r"),(pl.col("game_id").rank("dense").over("nfl_id")%2).alias("h"))
h=a.group_by("nfl_id","h").agg(pl.col("r").mean(),pl.len()).filter(pl.col("len")>=25).pivot("h",index="nfl_id",values="r").drop_nulls(); q=np.corrcoef(h["0"],h["1"])[0,1]; print(f"NFL early speed split-half r {q:.2f}, full {2*q/(1+q):.2f} n={h.height}")
me=pl.read_parquet(P+"combine_results.parquet").select("nfl_id","draft_year","combine_weight","ten_yd_split","forty").join(pl.read_parquet(P+"players.parquet").select("nfl_id","display_name",pl.col("draft_overall_pick").fill_null(260).alias("pick")),on="nfl_id")
g=a.group_by("nfl_id").agg(pl.col("r").mean().alias("nr"),pl.col("s5").median().alias("n5"),pl.len().alias("stems")).filter(pl.col("stems")>=50).join(pc,on="nfl_id").join(me,on="nfl_id").with_columns((pl.col("n5")/pl.col("c5")*100).alias("share"))
def part(s,x,y,ct):
    Z=np.column_stack([np.ones(s.height)]+[rankdata(s[t].to_numpy()) for t in ct]+[(s["draft_year"]==t).to_numpy().astype(float) for t in (2024,2025)]); r=lambda v:(lambda q:q-Z@np.linalg.lstsq(Z,q,rcond=None)[0])(rankdata(v)); return np.corrcoef(r(s[x].to_numpy()),r(s[y].to_numpy()))[0,1]
g1=g.drop_nulls("ten_yd_split"); print(f"n={g.height}: Combine on-air early speed -> NFL early speed r={part(g,'cz','nr',['combine_weight','pick']):+.2f}; 10-yd split -> {part(g1,'ten_yd_split','nr',['combine_weight','pick']):+.2f} (n={g1.height}); share of Combine speed used: median {g['share'].median():.0f}% range {g['share'].min():.0f}-{g['share'].max():.0f}")
