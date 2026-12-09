import numpy as np, librosa
SR, N, K = 16000, 8000, 3
def windows(w):
    cs = np.cumsum(np.r_[0, w**2]); e = (cs[N:] - cs[:-N]).copy(); out, first = [], None
    for _ in range(K):
        i = int(e.argmax())
        if first is None: first = e[i]
        elif e[i] < 0.05 * first: break
        out.append(w[i:i+N]); e[max(0, i-N):i+N] = -1
    return out
def logmel(x):
    x = x / (np.abs(x).max() + 1e-8)
    m = np.log(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=512, hop_length=128, n_mels=64) + 1e-6)
    return ((m - m.mean()) / (m.std() + 1e-6)).astype("float32")
