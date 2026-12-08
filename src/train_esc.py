import numpy as np, torch, torch.nn.functional as F, sys, time, json
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, "src"); from models import build
arch = sys.argv[1]; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 30
d = np.load("data/esc_feats.npz"); X, y, fold = torch.tensor(d["X"]), d["y"], d["fold"]
lr = 1e-4 if arch in ("vgg16", "resnet50") else 1e-3
def predict(m, Xs):
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(Xs), 256): o.append(m(Xs[i:i+256].cuda()).softmax(1)[:, 1].cpu())
    return torch.cat(o).numpy()
rows = []
for f in range(1, 6):
    tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
    torch.manual_seed(f); m = build(arch).cuda(); yt = torch.tensor(y[tr]); Xtr = X[tr].cuda()
    w = torch.tensor([1.0, float(((yt==0).sum()/(yt==1).sum()).sqrt())]).cuda()   # damped class weight
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2); t0 = time.time()
    for ep in range(EP):
        m.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i+64]; xb = Xtr[idx].cuda(); yb = yt[idx].cuda()
            loss = F.cross_entropy(m(xb + 0.05*torch.randn_like(xb)), yb, weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    ttrain = time.time() - t0; t1 = time.time(); p = predict(m, X[va]); tpred = (time.time()-t1) / len(va)
    yv = y[va]; pr = p > 0.5
    r = dict(fold=f, auc=roc_auc_score(yv, p), ap=average_precision_score(yv, p),
             sens=float((pr & (yv==1)).sum()/(yv==1).sum()), spec=float((~pr & (yv==0)).sum()/(yv==0).sum()),
             train_s=ttrain, pred_ms=tpred*1000)
    rows.append(r); print(r, flush=True); torch.save(m.state_dict(), f"models/esc_{arch}_f{f}.pt")
s = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0] if k != "fold"}
print("SUMMARY", arch, s); json.dump(dict(folds=rows, summary=s), open(f"results/esc_{arch}.json", "w"), indent=1)
