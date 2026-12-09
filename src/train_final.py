import numpy as np, torch, torch.nn.functional as F, sys
sys.path.insert(0, "src"); from models import build
arch = sys.argv[1]; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 30
d = np.load("data/esc_feats.npz"); X = torch.tensor(d["X"]).cuda(); y = torch.tensor(d["y"]).cuda()
lr = 1e-4 if arch in ("vgg16", "resnet50") else 1e-3
torch.manual_seed(0); m = build(arch).cuda()
w = torch.tensor([1.0, float(((y==0).sum()/(y==1).sum()).sqrt())]).cuda()
opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2)
for ep in range(EP):
    m.train(); perm = torch.randperm(len(X), device="cuda")
    for i in range(0, len(perm), 64):
        idx = perm[i:i+64]; xb = X[idx]
        loss = F.cross_entropy(m(xb + 0.05*torch.randn_like(xb)), y[idx], weight=w)
        opt.zero_grad(); loss.backward(); opt.step()
torch.save(m.state_dict(), f"models/cough_detector_{arch}.pt"); print("saved", arch)
