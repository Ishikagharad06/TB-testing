import numpy as np, torch, sys
sys.path.insert(0, "src")
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from models import build
from audio import N, windows, logmel
dev = "cuda" if torch.cuda.is_available() else "cpu"
det = build("resnet50"); det.load_state_dict(torch.load("models/cough_detector_resnet50.pt", map_location=dev)); det.to(dev).eval()
app = FastAPI()

@app.post("/analyze")
async def analyze(req: Request):
    w = np.frombuffer(await req.body(), dtype=np.float32).copy()          # 16 kHz mono
    if len(w) < N or np.abs(w).max() < 0.02: return {"coughs": 0, "probs": [], "risk": None}
    x = torch.tensor(np.stack([logmel(s) for s in windows(w)]))[:, None].to(dev)
    with torch.no_grad(): p = det(x).softmax(1)[:, 1].cpu().numpy()
    return {"coughs": int((p > 0.5).sum()), "probs": [float(v) for v in p], "risk": None}

@app.get("/", response_class=HTMLResponse)
def home(): return open("app/index.html").read()
