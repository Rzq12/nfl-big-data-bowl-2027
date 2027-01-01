"""Confirmatory check, rule fixed beforehand.
Primary: IN+OUT routes vs man (not looked at before). Within player x route x season; controls cushion, cushion^2, final depth, time to throw, yards to go.
Support = positive, cluster-robust 95% CI above 0; then must keep sign by season, with cushion>=5 only (no press), and be weaker on GO (placebo)."""
import sys,numpy as np,polars as pl
P=sys.argv[1]+"/"; n=pl.read_parquet(P+"../stem_nfl.parquet")
b=n.filter((pl.col("maxdep")>=7)&(pl.col("lat5")<2)&(pl.col("s0")<1)&~pl.col("in_motion_at_ball_snap").fill_null(False)&pl.col("separation_at_pass_forward").is_not_null()&pl.col("cushion").is_not_null()&pl.col("team_coverage_man_zone").is_in(["MAN_COVERAGE","ZONE_COVERAGE"])).drop_nulls(["s5","t5"])
print(b.group_by("route_ran","team_coverage_man_zone").len().pivot("team_coverage_man_zone",index="route_ran",values="len").sort("route_ran"))
def fe(d,x="s5",y="separation_at_pass_forward",ctrl=("cu","cu2","maxdep","n","yards_to_go")):
    d=d.with_columns(pl.col("cushion").alias("cu"),(pl.col("cushion")**2).alias("cu2"),pl.concat_str(["nfl_id","route_ran","season"],separator="_").alias("g")).filter(pl.len().over("g")>=2)
    c=[x,*ctrl]; D=d.select(*[(pl.col(v).cast(pl.Float64)-pl.col(v).cast(pl.Float64).mean().over("g")).alias(v) for v in [*c,y]]); X=D.select(c).to_numpy(); Y=D[y].to_numpy(); u,inv=np.unique(d["nfl_id"].to_numpy(),return_inverse=True)
    A=np.linalg.pinv(X.T@X); be=A@X.T@Y; e=Y-X@be; G=np.zeros((len(u),len(c))); np.add.at(G,inv,X*e[:,None]); k=len(u); V=A@(G.T@G)@A*k/(k-1); s=V[0,0]**.5
    return be[0],s,len(Y),k
def show(l,d,**k): r=fe(d,**k); print(f"{l:46} {r[0]:+.3f} [{r[0]-1.96*r[1]:+.3f},{r[0]+1.96*r[1]:+.3f}] plays {r[2]} players {r[3]}")
M=pl.col("team_coverage_man_zone")=="MAN_COVERAGE"; R=lambda *r: pl.col("route_ran").is_in(r)
print("\nEffect of +1 yd/s stem speed (5 yd downfield) on separation at throw, yards")
show("PRIMARY  IN+OUT, man",b.filter(R("IN","OUT")&M))
show("HITCH, man (seen before)",b.filter(R("HITCH")&M)); show("IN, man",b.filter(R("IN")&M)); show("OUT, man",b.filter(R("OUT")&M))
A3=b.filter(R("IN","OUT","HITCH")); show("all three, man",A3.filter(M)); show("all three, zone",A3.filter(~M))
for s in (2023,2024,2025): show(f"  all three, man, season {s}",A3.filter(M&(pl.col("season")==s)))
show("  cushion >=5 only, man",A3.filter(M&(pl.col("cushion")>=5))); show("  cushion <5, man",A3.filter(M&(pl.col("cushion")<5)))
show("PLACEBO GO, man",b.filter(R("GO")&M)); show("POST+CORNER, man",b.filter(R("POST","CORNER")&M)); show("CROSS, man",b.filter(R("CROSS")&M))
for d in ("s3","s4","s7"): show(f"  all three, man, speed at {d[1]} yd",A3.filter(M).drop_nulls(d),x=d)
show("  no depth/time controls",A3.filter(M),ctrl=("cu","cu2"))
