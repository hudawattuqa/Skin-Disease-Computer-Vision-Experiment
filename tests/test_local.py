"""Small offline checks: preprocessing and the inference contract with fake backbone."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_engine import CLASSES, TRANSFORM, EightClassViT, PanDermPredictor

class DummyBackbone(nn.Module):
    def forward_features(self, x, is_train=False):
        return x.mean(dim=[2,3]).mean(dim=1,keepdim=True).repeat(1,768)

assert CLASSES == (
    'Acne','Actinic Keratosis','Eczema','Psoriasis',
    'Skin Cancer','Tinea','Vitiligo','Warts'
)
wide = Image.new('RGB',(500,200),(255,255,255))
processed = TRANSFORM.transforms[0](wide)
assert processed.size == (224,224)
assert processed.getpixel((112,0)) == (0,0,0)
assert processed.getpixel((112,112)) == (255,255,255)
x = TRANSFORM(wide)
assert x.shape == (3,224,224)

model = EightClassViT(DummyBackbone())
engine = PanDermPredictor(model,torch.device('cpu'),checkpoint_epoch=14)
res = engine.predict(wide)
assert res.class_name in CLASSES
assert len(res.probabilities)==8
assert abs(sum(p for _,p in res.probabilities) - 1.0) < 1e-6
assert 0.0 <= res.model_score <= 1.0
print('PASS: padding, normalisasi, output 8 kelas, jumlah softmax ≈ 1, kontrak inference.')
print('CATATAN: Ini menggunakan dummy backbone. Bobot PanDerm asli belum diuji.')
