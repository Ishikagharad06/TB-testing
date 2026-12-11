import numpy as np, torch, soundfile as sf, librosa, io, sys, os
sys.path.insert(0, 'src')
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from models import build
from audio import SR, N, windows, logmel

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
def load(arch, path):
    m = build(arch); m.load_state_dict(torch.load(path, map_location=dev)); return m.to(dev).eval()

det = load('resnet50', 'models/cough_detector_resnet50.pt')
TB = os.environ.get('TB_ARCH', 'resnet50')
tb = load(TB, 'models/tb_%s.pt' % TB) if os.path.exists('models/tb_%s.pt' % TB) else None
app = FastAPI()

def infer_wave(w):
    if len(w) < N or np.abs(w).max() < 0.02:
        return {'coughs': 0, 'probs': [], 'risks': [], 'risk': None}
    x = torch.tensor(np.stack([logmel(s) for s in windows(w)]))[:, None].to(dev)
    with torch.no_grad():
        probs = det(x).softmax(1)[:, 1]
        keep = probs > 0.5
        risks = tb(x[keep]).softmax(1)[:, 1].tolist() if (tb is not None and keep.any()) else []
    return {
        'coughs': int(keep.sum()),
        'probs': [float(v) for v in probs.cpu().numpy()],
        'risks': risks,
        'risk': float(np.mean(risks)) if risks else None
    }

@app.get('/health')
def health():
    return {'ok': True, 'tb_model': tb is not None}

@app.post('/analyze')
async def analyze(req: Request):
    w = np.frombuffer(await req.body(), dtype=np.float32).copy()
    return infer_wave(w)

@app.post('/analyze_wav')
async def analyze_wav(file: UploadFile = File(...)):
    data = await file.read()
    w, sr = sf.read(io.BytesIO(data), dtype='float32')
    if w.ndim > 1:
        w = w.mean(1)
    if sr != SR:
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    return infer_wave(w)

@app.get('/', response_class=HTMLResponse)
def home():
    return open('app/index.html').read()
