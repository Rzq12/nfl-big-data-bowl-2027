"""Feasibility scan: same kinematics on Combine reps and NFL snaps; reliability, then links per position."""
import sys, numpy as np, polars as pl
from scipy.stats import rankdata
P=sys.argv[1]+"/"; R=lambda n: pl.scan_parquet(P+n+".parquet")
cr=R("combine_results").collect(); g=R("games").select("game_id","season","season_type")
pp=R("player_play").join(g,on="game_id",how="left")
print(pp.group_by("season_type").agg(pl.len(),pl.col("nfl_id").n_unique().alias("players")).collect())
print("players, any snap:",pp.select(pl.col("nfl_id").n_unique()).collect().item())
car=R("player_career_successes").collect(); regp=pp.filter(pl.col("season_type")=="REG").select("nfl_id").unique().collect()
z=car.join(regp,on="nfl_id",how="anti").with_columns((pl.col("career_offensive_snaps")+pl.col("career_defensive_snaps")).alias("sn"))
print("no REG rows:",z.height,"| career off+def snaps among them: median",z["sn"].median(),"max",z["sn"].max(),"| n with >50:",(z["sn"]>50).sum())

def kin(lf,keys):
    """Smoothed x/y -> speed, tangential accel, lateral accel; one row per rep/play."""
    o=lambda e:e.over(keys)
    lf=lf.with_columns(o(pl.col("x").rolling_mean(3,center=True)).alias("xs"),o(pl.col("y").rolling_mean(3,center=True)).alias("ys"))
    lf=lf.with_columns(o((pl.col("xs").shift(-1)-pl.col("xs").shift(1))*5).alias("vx"),o((pl.col("ys").shift(-1)-pl.col("ys").shift(1))*5).alias("vy"))
    lf=lf.with_columns(o((pl.col("vx").shift(-1)-pl.col("vx").shift(1))*5).alias("ax"),o((pl.col("vy").shift(-1)-pl.col("vy").shift(1))*5).alias("ay"),(pl.col("vx")**2+pl.col("vy")**2).sqrt().alias("v"))
    lf=lf.filter(pl.col("v").is_between(0.5,13)).with_columns(((pl.col("vx")*pl.col("ax")+pl.col("vy")*pl.col("ay"))/pl.col("v")).alias("at"),((pl.col("vx")*pl.col("ay")-pl.col("vy")*pl.col("ax")).abs()/pl.col("v")).alias("al"))
    return lf.filter((pl.col("at").abs()<15)&(pl.col("al")<15)).group_by(keys).agg(pl.len().alias("n"),pl.col("v").max().alias("speed"),pl.col("at").quantile(.95).alias("burst"),(-pl.col("at").quantile(.05)).alias("brake"),pl.col("al").quantile(.95).alias("bend"))
T=["speed","burst","brake","bend"]
ck=["nfl_id","draft_year","drill_type","drill_name","event_id"]
ali={"LINE":"LINE_DRILL","PASS_PRO_MIRROR_DRILL":"PASS_PRO-MIRROR_DRILL","SPEED_OUT_LEFT":"SPEED_OUT_ROUTE_LEFT","OVER_THE_SHOULDER_ADJUST":"OVER_SHOULDER_ADJUST"}
c=kin(R("combine_tracking").filter(pl.col("entity_type")=="PLAYER").sort(ck+["time"]),ck).filter(pl.col("n")>=10).collect().with_columns(pl.col("drill_name").replace(ali))
gk=["nfl_id","game_id","play_id"]; gs=[]
for y in (2023,2024,2025):
    f=R(f"game_tracking_{y}").join(g.filter(pl.col("season_type")=="REG"),on="game_id",how="semi").select(gk+["time","x","y","event"]).sort(gk+["time"])
    f=f.with_columns((pl.col("event")=="ball_snap").fill_null(False).cum_sum().over(gk).alias("post")).filter(pl.col("post")>0)
    gs.append(kin(f,gk).filter(pl.col("n")>=15).collect())
G=pl.concat(gs).with_columns((pl.col("game_id").rank("dense").over("nfl_id")%2).alias("half"))
q=lambda d,by: d.group_by(by).agg(pl.len().alias("plays"),*[pl.col(t).quantile(.9) for t in T])
gp=q(G,["nfl_id"]).filter(pl.col("plays")>=100); h=q(G,["nfl_id","half"]).filter(pl.col("plays")>=50)
pos=cr.select("nfl_id","draft_year",pl.col("combine_position").alias("pos"),"forty","combine_weight").join(R("players").select("nfl_id",pl.col("draft_overall_pick").fill_null(260).alias("pick")).collect(),on="nfl_id")
def rs(a,b): return np.corrcoef(rankdata(a),rankdata(b))[0,1]
print("\nNFL split-half (odd/even games) Spearman")
m=h.filter(pl.col("half")==0).join(h.filter(pl.col("half")==1),on="nfl_id",suffix="_b").join(pos,on="nfl_id")
for p in ("WR","TE","DB","OL","DL"):
    s=m.filter(pl.col("pos")==p); print(p,s.height,{t:round(float(rs(s[t],s[t+"_b"])),2) for t in T})
# performance outcomes, regular season, non-nullified plays
x=pp.filter((pl.col("season_type")=="REG")&(pl.col("play_nullified_by_penalty")!="Y"))
perf={"DL":("pressure_rate",x.filter(pl.col("blitzing")==True).group_by("nfl_id").agg(pl.len().alias("d"),pl.col("time_to_pressure").is_not_null().mean().alias("o")).filter(pl.col("d")>=75).collect()),
 "OL":("pressure_allowed",x.filter(pl.col("pass_rushers_encountered")>0).group_by("nfl_id").agg(pl.len().alias("d"),pl.col("pressure_allowed").cast(pl.Float64).mean().alias("o")).filter(pl.col("d")>=100).collect()),
 "WR":("separation",x.group_by("nfl_id").agg(pl.col("separation_at_pass_forward").count().alias("d"),pl.col("separation_at_pass_forward").mean().alias("o")).filter(pl.col("d")>=100).collect())}
perf["TE"]=perf["WR"]
c2=c.with_columns(*[(pl.col(t)-pl.col(t).median().over("drill_name","draft_year")).alias(t) for t in T])   # centre by drill x class
print("\nCombine rep-to-rep Spearman within drill and class (players with 2+ reps)")
e=c2.sort("event_id").with_columns(pl.int_range(pl.len()).over("nfl_id","drill_name").alias("k")); r=e.filter(pl.col("k")==0).join(e.filter(pl.col("k")==1),on=["nfl_id","drill_name"],suffix="_b")
for (dn,dt),s in sorted(r.group_by("drill_name","drill_type"),key=lambda z:-z[1].height):
    if s.height>=40: print(f"{dt[:16]:16} {dn[:45]:45} n={s.height:3}",{t:round(rs(s[t],s[t+'_b']),2) for t in T})
def part(a,b,Z):
    Z=np.column_stack([np.ones(len(a))]+[rankdata(z) for z in Z]); res=lambda v:(lambda r:r-Z@np.linalg.lstsq(Z,r,rcond=None)[0])(rankdata(v)); return res(a),res(b)
best=c2.group_by("nfl_id","drill_name").agg(*[pl.col(t).mean() for t in T]); rng=np.random.default_rng(0)
print("\nPartial Spearman | weight, draft pick, class. FWER p = max-|r| permutation within position x outcome type")
for p in ("WR","TE","DB","OL","DL"):
    for kind in ("same trait in NFL","performance"):
        if kind=="performance" and p not in perf: continue
        rows=[]; tests=[]
        for (dn,),s in best.group_by("drill_name"):
            s=s.join(pos.filter(pl.col("pos")==p),on="nfl_id").sort("nfl_id")
            s=s.join(gp.rename({t:"g_"+t for t in T}),on="nfl_id") if kind!="performance" else s.join(perf[p][1],on="nfl_id")
            if s.height<35: continue
            yr=[(s["draft_year"]==y).cast(pl.Int8).to_numpy() for y in (2024,2025)]
            for t in T:
                a,b=part(s[t].to_numpy(),s["g_"+t if kind!="performance" else "o"].to_numpy(),[s["combine_weight"].to_numpy(),s["pick"].to_numpy()]+yr)
                rows.append((np.corrcoef(a,b)[0,1],s.height,dn,t)); tests.append((a/np.linalg.norm(a-a.mean()),b-b.mean(),s["nfl_id"].to_numpy()))
        if not rows: print(f'\n{p}: fewer than 35 usable players, skipped'); continue
        ids=np.unique(np.concatenate([t[2] for t in tests])); idx=[np.searchsorted(ids,t[2]) for t in tests]; mx=[]
        for _ in range(500):
            u=rng.random(len(ids)); mx.append(max(abs(np.dot(a,(lambda bb:bb/np.linalg.norm(bb))(b[np.argsort(u[i])]))) for (a,b,_i),i in zip(tests,idx)))
        mx=np.array(mx); print(f"\n{p} -> {perf[p][0] if kind=='performance' else kind}: {len(rows)} tests, 5% FWER |r| >= {np.quantile(mx,.95):.2f}")
        for r_,n,dn,t in sorted(rows,key=lambda z:-abs(z[0]))[:5]: print(f"   {r_:+.2f} n={n:3} pFWER={np.mean(mx>=abs(r_)):.3f} {dn[:44]:44} {t}")
