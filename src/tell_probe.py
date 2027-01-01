"""Stem tell = how much slower a WR runs the first yards of a stop route than of a vertical route."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, polars as pl
from scipy.stats import rankdata
from wr_lib import meta
P=sys.argv[1]+"/"; c=pl.read_parquet(P+"../stem_combine.parquet"); n=pl.read_parquet(P+"../stem_nfl.parquet"); M=meta(P)
rng=np.random.default_rng(0); sp=lambda a,b: float(np.corrcoef(rankdata(a),rankdata(b))[0,1])
def part(a,b,Z):
    Z=np.column_stack([np.ones(len(a))]+[rankdata(z) for z in Z]); r=lambda v:(lambda q:q-Z@np.linalg.lstsq(Z,q,rcond=None)[0])(rankdata(v)); return float(np.corrcoef(r(a),r(b))[0,1])
VERT=["GO","POST","CORNER"]; STOP=["HITCH"]; BRK=["IN","OUT"]
n=n.with_columns(pl.when(pl.col("route_ran").is_in(VERT)).then(pl.lit("V")).when(pl.col("route_ran")=="HITCH").then(pl.lit("H")).when(pl.col("route_ran").is_in(BRK)).then(pl.lit("B")).otherwise(pl.lit("x")).alias("fam"),(pl.col("game_id").rank("dense").over("nfl_id")%2).alias("half"),pl.col("cushion").fill_null(pl.col("cushion").median()).alias("cu"))
# stems only: no pre-snap motion, nearly straight, got past 7 yd; residualise speed-at-depth on cushion and season
base=n.filter((pl.col("fam")!="x")&(pl.col("maxdep")>=7)&(pl.col("lat5")<2)&(pl.col("s0")<1.0)&~pl.col("in_motion_at_ball_snap").fill_null(False))
print("stems",base.height,base["fam"].value_counts().to_dict(as_series=False))
for d in ("s3","s4","s5"):
    b=base.drop_nulls(d); y=b[d].to_numpy(); X=np.column_stack([np.ones(b.height),b["cu"],b["cu"]**2]+[(b["season"]==s).to_numpy() for s in (2024,2025)]); b=b.with_columns(pl.Series("r",y-X@np.linalg.lstsq(X,y,rcond=None)[0]))
    def tell(df,by,mn): 
        t=df.group_by(by).agg(*[pl.col("r").filter(pl.col("fam")==f).mean().alias(f) for f in "VHB"],*[(pl.col("fam")==f).sum().alias("n"+f) for f in "VHB"]); return t.with_columns((pl.col("V")-pl.col("H")).alias("tH"),(pl.col("V")-pl.col("B")).alias("tB")).filter((pl.col("nV")>=mn)&(pl.col("nH")>=mn))
    h=tell(b,["nfl_id","half"],12); j=h.filter(pl.col("half")==0).join(h.filter(pl.col("half")==1),on="nfl_id",suffix="_b"); t=tell(b,["nfl_id"],20)
    print(f"\n{d}: players {t.height}, tell V-H mean {t['tH'].mean():.2f} sd {t['tH'].std():.2f} range {t['tH'].min():.2f}..{t['tH'].max():.2f}; V-B mean {t['tB'].mean():.2f} | split-half n={j.height}: V {sp(j['V'],j['V_b']):.2f} H {sp(j['H'],j['H_b']):.2f} tell(V-H) {sp(j['tH'],j['tH_b']):.2f}")
    cc=c.drop_nulls(d).with_columns((pl.col(d)-pl.col(d).median().over("drill_name","draft_year")).alias("z")).filter(pl.col("z").abs()<2.5)
    w=cc.group_by("nfl_id","drill_name").agg(pl.col("z").mean()).pivot("drill_name",index="nfl_id",values="z")
    w=w.with_columns((pl.col("GO_ROUTE_RIGHT")-pl.mean_horizontal("CURL_ROUTE_RIGHT","COMEBACK_ROUTE_RIGHT")).alias("ctell"),pl.mean_horizontal("GO_ROUTE_RIGHT","CURL_ROUTE_RIGHT","COMEBACK_ROUTE_RIGHT","DAGGER_ROUTE_LEFT").alias("cstem"),(pl.col("GO_ROUTE_RIGHT")-pl.col("CURL_ROUTE_RIGHT")).alias("g_c"),(pl.col("GO_ROUTE_RIGHT")-pl.col("COMEBACK_ROUTE_RIGHT")).alias("g_k"))
    q=w.drop_nulls(["g_c","g_k"]); print(f"  Combine: n={q.height}; GO-CURL vs GO-COMEBACK share GO so inflated {sp(q['g_c'],q['g_k']):.2f}; CURL vs COMEBACK stem {sp(q['CURL_ROUTE_RIGHT'],q['COMEBACK_ROUTE_RIGHT']):.2f}, GO vs CURL {sp(q['GO_ROUTE_RIGHT'],q['CURL_ROUTE_RIGHT']):.2f}")
    u=t.join(w,on="nfl_id").join(M,on="nfl_id")
    for a,bb in (("ctell","tH"),("cstem","V"),("cstem","H"),("CURL_ROUTE_RIGHT","H"),("GO_ROUTE_RIGHT","V")):
        s=u.drop_nulls([a,bb]); print(f"  Combine {a:17}-> NFL {bb}: n={s.height} partial r={part(s[a],s[bb],[s['combine_weight'],s['pick']]):+.2f}")
# play-level, within player: does a stem closer to own vertical pace buy separation on stop routes?
b=base.filter((pl.col("fam")=="H")&pl.col("separation_at_pass_forward").is_not_null()).drop_nulls("s5")
own=base.filter(pl.col("fam")=="V").group_by("nfl_id").agg(pl.col("s5").mean().alias("ownV"),pl.len().alias("nv")).filter(pl.col("nv")>=20)
b=b.join(own,on="nfl_id").with_columns((pl.col("s5")-pl.col("ownV")).alias("gap"),(pl.col("team_coverage_man_zone")=="MAN_COVERAGE").alias("man"))
for nm,s in (("all",b),("man",b.filter(pl.col("man"))),("zone",b.filter(~pl.col("man")))):
    X=s.select("gap","cu","maxdep","yards_to_go",pl.col("man").cast(pl.Float64),"n").with_columns((pl.col("cu")**2).alias("cu2")).to_numpy().astype(float); y=s["separation_at_pass_forward"].to_numpy(); ids=s["nfl_id"].to_numpy(); uq,inv=np.unique(ids,return_inverse=True)
    dm=lambda v:v-(np.bincount(inv,v)/np.bincount(inv))[inv]; Xd=np.column_stack([dm(X[:,i]) for i in range(X.shape[1])]); Xd=Xd[:,Xd.std(0)>1e-9]; yd=dm(y); beta=np.linalg.lstsq(Xd,yd,rcond=None)[0]; A=np.linalg.pinv(Xd.T@Xd); e=yd-Xd@beta; S=np.zeros_like(A)
    for i in range(len(uq)): g=Xd[inv==i].T@e[inv==i]; S+=np.outer(g,g)
    print(f"HITCH {nm}: plays {len(y)} players {len(uq)}; +1 yd/s stem speed at 5 yd -> {beta[0]:+.3f} yd separation (cluster se {np.sqrt((A@S@A)[0,0]):.3f})")
