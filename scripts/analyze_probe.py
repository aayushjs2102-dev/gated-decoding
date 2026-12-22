"""Does visual evidence add to entropy for flagging invented objects? (CPU only)

    pip install scikit-learn
    python scripts/analyze_probe.py results/probe200/probe.jsonl

Fits logistic regressions on per-object-word features with 5-fold cross-validation
grouped by image, reports out-of-sample AUROC for each feature set, evidence AUROC
within entropy quintiles, and image-level bootstrap CIs for the gains.
"""
import json, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
R=[json.loads(l) for l in open(sys.argv[1])]
rows=[]
for r in R:
    for m in r["mentions"]:
        rows.append((r["image_id"], m["hallucinated"], m["entropy"], m["top1_prob"], m["step"],
                     m["evidence"]["text_only"], m["evidence"]["black"], m["evidence"]["gray"], m["evidence"]["vcd_noise"],
                     m["blank_rank"]["text_only"]==0))
A=np.array(rows, dtype=float); g=A[:,0]; y=A[:,1]
names=["entropy","top1","step","ev_text","ev_black","ev_gray","ev_noise","text_agrees"]
X=A[:,2:]
def cv(cols, reps=5):
    aucs=[]
    for seed in range(reps):
        rng=np.random.default_rng(seed); ug=np.unique(g); perm=dict(zip(ug,rng.permutation(len(ug))))
        gg=np.array([perm[v] for v in g])
        pred=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(X,y,gg):
            Z=X[:,cols]; mu,sd=Z[tr].mean(0),Z[tr].std(0)+1e-9
            clf=LogisticRegression(max_iter=1000).fit((Z[tr]-mu)/sd,y[tr]); pred[te]=clf.predict_proba((Z[te]-mu)/sd)[:,1]
        aucs.append(roc_auc_score(y,pred))
    return np.mean(aucs), np.std(aucs)
I={n:i for i,n in enumerate(names)}
sets={"entropy":["entropy"],"entropy+top1":["entropy","top1"],"entropy+ev_text":["entropy","ev_text"],
      "entropy+ev_black":["entropy","ev_black"],"entropy+ev_gray":["entropy","ev_gray"],
      "entropy+all_evidence":["entropy","ev_text","ev_black","ev_gray","ev_noise"],
      "entropy+top1+step":["entropy","top1","step"],
      "entropy+top1+step+all_ev":["entropy","top1","step","ev_text","ev_black","ev_gray","ev_noise","text_agrees"],
      "all_evidence_only":["ev_text","ev_black","ev_gray","ev_noise"]}
for k,v in sets.items():
    m,s=cv([I[c] for c in v]); print(f"{k:28s} AUROC {m:.3f} ± {s:.3f}")
# within entropy quintiles, evidence AUROC
q=np.quantile(X[:,0],[0,.2,.4,.6,.8,1])
for i in range(5):
    sel=(X[:,0]>=q[i])&(X[:,0]<=q[i+1])
    yy=y[sel]
    if 0<yy.sum()<len(yy):
        print(f"entropy bin {i}: n={sel.sum()} hal={int(yy.sum())} AUROC(-ev_black)={roc_auc_score(yy,-X[sel,I['ev_black']]):.3f} AUROC(-ev_text)={roc_auc_score(yy,-X[sel,I['ev_text']]):.3f} AUROC(+ev_noise)={roc_auc_score(yy,X[sel,I['ev_noise']]):.3f}")
# bootstrap CI for single-signal AUROCs (image-level)
rng=np.random.default_rng(0); ug=np.unique(g); idx={u:np.where(g==u)[0] for u in ug}
for nm,sc in [("entropy",X[:,0]),("-ev_black",-X[:,I['ev_black']]),("-ev_text",-X[:,I['ev_text']])]:
    bs=[]
    for _ in range(500):
        ii=np.concatenate([idx[u] for u in rng.choice(ug,len(ug))]); bs.append(roc_auc_score(y[ii],sc[ii]))
    print(nm, f"{roc_auc_score(y,sc):.3f} 95%CI [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")

def cvpred(cols, seed=0):
    rng=np.random.default_rng(seed); ug=np.unique(g); perm=dict(zip(ug,rng.permutation(len(ug)))); gg=np.array([perm[v] for v in g])
    pred=np.zeros(len(y))
    for tr,te in GroupKFold(5).split(X,y,gg):
        Z=X[:,cols]; mu,sd=Z[tr].mean(0),Z[tr].std(0)+1e-9
        clf=LogisticRegression(max_iter=1000).fit((Z[tr]-mu)/sd,y[tr]); pred[te]=clf.predict_proba((Z[te]-mu)/sd)[:,1]
    return pred
for a,b in [(["entropy"],["entropy","ev_text","ev_black","ev_gray","ev_noise"]),(["entropy","top1","step"],["entropy","top1","step","ev_text","ev_black","ev_gray","ev_noise","text_agrees"]),(["entropy"],["entropy","ev_black"])]:
    pa,pb=cvpred([I[c] for c in a]),cvpred([I[c] for c in b]); d=[]
    for _ in range(1000):
        ii=np.concatenate([idx[u] for u in rng.choice(ug,len(ug))]); d.append(roc_auc_score(y[ii],pb[ii])-roc_auc_score(y[ii],pa[ii]))
    print(f"gain {'+'.join(b)} over {'+'.join(a)}: {roc_auc_score(y,pb)-roc_auc_score(y,pa):+.3f} 95%CI [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]")
