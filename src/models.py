import torch, torch.nn as nn, torch.nn.functional as F, torchvision

def squash(s, dim=-1):
    n2 = (s**2).sum(dim, keepdim=True); return n2/(1+n2) * s/torch.sqrt(n2+1e-8)

class DigitCaps(nn.Module):
    def __init__(s, N, C=2, Di=8, Do=16, it=3):
        super().__init__(); s.W = nn.Parameter(0.01*torch.randn(N, C, Do, Di)); s.it = it
    def forward(s, u):
        uh = torch.einsum("ncoi,bni->bnco", s.W, u)
        b = torch.zeros(uh.shape[:3], device=u.device)
        for i in range(s.it):
            c = b.softmax(2); v = squash((c.unsqueeze(-1)*uh).sum(1))
            if i < s.it-1: b = b + (uh*v.unsqueeze(1)).sum(-1)
        return v

class CapsFCNN(nn.Module):              # input (B,1,64,63)
    def __init__(s):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv2d(1,64,5), nn.ReLU(), nn.Conv2d(64,128,5,stride=2), nn.ReLU())
        s.prim = nn.Conv2d(128, 32*8, 3, stride=2)
        s.digit = DigitCaps(32*13*13)
        s.fc = nn.Sequential(nn.Flatten(), nn.Linear(32,64), nn.ReLU(), nn.Dropout(0.3),
                             nn.Linear(64,32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32,2))
    def forward(s, x):
        p = s.prim(s.conv(x)); B = p.shape[0]
        u = squash(p.view(B, 32, 8, -1).permute(0,1,3,2).reshape(B, -1, 8))
        return s.fc(s.digit(u))

class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        L = lambda i,o: [nn.Conv2d(i,o,3,padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        s.f = nn.Sequential(*L(1,32), *L(32,64), *L(64,128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128,2))
    def forward(s, x): return s.f(x)

class ImgNet(nn.Module):                # 1-channel -> 3-channel, 128x128 for ImageNet models
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(F.interpolate(x.repeat(1,3,1,1), size=(128,128), mode="bilinear", align_corners=False))

def build(arch):
    if arch == "caps": return CapsFCNN()
    if arch == "cnn":  return CNN()
    ctor, W = {"vgg16": (torchvision.models.vgg16, "VGG16_Weights"), "resnet50": (torchvision.models.resnet50, "ResNet50_Weights")}[arch]
    try: m = ctor(weights=getattr(torchvision.models, W).IMAGENET1K_V1)
    except Exception as e: print("ImageNet weights unavailable, training from scratch:", e); m = ctor(weights=None)
    if arch == "vgg16": m.classifier[6] = nn.Linear(4096, 2)
    else: m.fc = nn.Linear(2048, 2)
    return ImgNet(m)
