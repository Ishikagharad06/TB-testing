import numpy as np, pandas as pd, soundfile as sf, librosa
from tqdm import tqdm
ROOT, SR, N, K = "data/ESC-50", 16000, 8000, 3
meta = pd.read_csv(f"{ROOT}/meta/esc50.csv")

def windows(w):
    cs = np.cumsum(np.r_[0, w**2]); e = (cs[N:] - cs[:-N]).copy()   # energy of every 0.5 s window
    out, first = [], None
    for _ in range(K):
        i = int(e.argmax())
        if first is None: first = e[i]
        elif e[i] < 0.05 * first: break                              # skip padded silence
        out.append(w[i:i+N]); e[max(0, i-N):i+N] = -1
    return out

def logmel(x):
    x = x / (np.abs(x).max() + 1e-8)
    m = np.log(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=512, hop_length=128, n_mels=64) + 1e-6)
    return ((m - m.mean()) / (m.std() + 1e-6)).astype("float32")

X, y, fold, clip = [], [], [], []
for _, r in tqdm(meta.iterrows(), total=len(meta)):
    w, sr = sf.read(f"{ROOT}/audio/{r.filename}", dtype="float32")
    if w.ndim > 1: w = w.mean(1)
    w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    if len(w) < N: w = np.pad(w, (0, N - len(w)))
    for seg in windows(w):
        X.append(logmel(seg)); y.append(int(r.category == "coughing")); fold.append(r.fold); clip.append(r.filename)
X = np.stack(X)[:, None]
np.savez("data/esc_feats.npz", X=X, y=np.array(y), fold=np.array(fold), clip=np.array(clip))
print("X", X.shape, "| cough windows:", sum(y), "| non-cough:", len(y) - sum(y))
