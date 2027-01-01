"""PanDerm Base inference for the exact Experiment 12 fine-tuned checkpoint.

The model architecture, image transform, and class index order come directly from
Experiment_12_ViT_panderm_base_PyTorch_Colab_Hasil_Test.ipynb.
No pretrained model download is necessary IF the complete FT checkpoint is present.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import transforms
from PIL import Image

ROOT = Path(__file__).resolve().parent
PANDERM_COMMIT = "fd7a80748ba7fc3e203fed88f909f4689d0d6f24"
CLASSES = (
    "Acne", "Actinic Keratosis", "Eczema", "Psoriasis",
    "Skin Cancer", "Tinea", "Vitiligo", "Warts",
)
IMG_SIZE = 224
# Exact values from Experiment 12 notebook. Note the first STD is 0.228, not 0.229.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.228, 0.224, 0.225]


class ResizeWithPadding:
    """Exact 224x224 resize-and-black-padding transform from Experiment 12."""
    def __init__(self, size: int = IMG_SIZE) -> None:
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        img.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        canvas.paste(img, ((self.size - img.width) // 2, (self.size - img.height) // 2))
        return canvas


TRANSFORM = transforms.Compose([
    ResizeWithPadding(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


class EightClassViT(nn.Module):
    """Same wrapper as Experiment 12. The backbone head is replaced with Identity."""
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(768, 8)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features(x, is_train=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x))


def _load_official_model_module(repo_dir: Path) -> Any:
    model_py = repo_dir / "classification" / "models" / "modeling_finetune.py"
    if not model_py.is_file():
        raise FileNotFoundError(
            f"Kode PanDerm tidak ditemukan di {model_py}. "
            "Jalankan `python setup_panderm.py` terlebih dahulu."
        )
    module_name = "panderm_exp12_official_modeling"
    spec = importlib.util.spec_from_file_location(module_name, model_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Gagal membaca model Python dari {model_py}")
    module = importlib.util.module_from_spec(spec)
    # Needed for timm's register_model decorator (also done in the training notebook).
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_model(repo_dir: str | Path = ROOT / "vendor" / "PanDerm") -> EightClassViT:
    module = _load_official_model_module(Path(repo_dir))
    backbone = module.panderm_base_patch16_224()
    backbone.head = nn.Identity()
    return EightClassViT(backbone)


@dataclass(frozen=True)
class Prediction:
    class_name: str
    class_index: int
    model_score: float
    probabilities: tuple[tuple[str, float], ...]
    inference_seconds: float
    device: str


class PanDermPredictor:
    def __init__(self, model: nn.Module, device: torch.device, checkpoint_epoch: int | None):
        self.model = model.to(device).eval()
        self.device = device
        self.checkpoint_epoch = checkpoint_epoch
        self._lock = threading.Lock()  # shared, cached Streamlit model may see concurrent requests

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path = ROOT / "weights" / "ft_best_state.pt",
        repo_dir: str | Path = ROOT / "vendor" / "PanDerm",
        device: str = "auto",
    ) -> "PanDermPredictor":
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Checkpoint FT tidak ditemukan: {path}. "
                "Salin `ft_best_state.pt` dari MyDrive/SkinDisease_Experiment12_panderm_base/"
            )
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device harus auto, cpu, atau cuda")
        selected_device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto" else torch.device(device)
        )
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA diminta tetapi GPU tidak tersedia")

        # weights_only prevents untrusted Python objects from being unpickled.
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise ValueError(
                "Checkpoint tidak sesuai format Experiment 12 FT: key `model_state_dict` tidak ada. "
                "Jangan gunakan checkpoint PanDerm pretrained asli atau fe_head_best.pt di sini."
            )
        ckpt_classes = tuple(ckpt.get("class_names", ()))
        if ckpt_classes != CLASSES:
            raise ValueError(f"Urutan kelas checkpoint berbeda! {ckpt_classes} != {CLASSES}")
        weights = ckpt["model_state_dict"]
        if "classifier.weight" not in weights or tuple(weights["classifier.weight"].shape) != (8, 768):
            raise ValueError("Classifier checkpoint bukan 8 kelas dengan embedding 768")
        model = build_model(repo_dir)
        # Strict loading: a partial or wrong backbone must fail, not silently predict.
        model.load_state_dict(weights, strict=True)
        return cls(model, selected_device, ckpt.get("epoch"))

    def predict(self, image: Image.Image) -> Prediction:
        image_tensor = TRANSFORM(image).unsqueeze(0).to(self.device)
        with self._lock, torch.inference_mode():
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", enabled=self.device.type == "cuda"):
                logits = self.model(image_tensor)
            if logits.shape != (1, len(CLASSES)):
                raise RuntimeError(f"Output model salah: {tuple(logits.shape)}")
            scores = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
            elapsed = time.perf_counter() - t0
        if not all(torch.isfinite(torch.tensor(scores))):
            raise RuntimeError("Output mengandung nilai tidak valid")
        index = max(range(len(scores)), key=scores.__getitem__)
        # Always return every class in original checkpoint order; caller can sort for display.
        return Prediction(
            class_name=CLASSES[index], class_index=index, model_score=float(scores[index]),
            probabilities=tuple((name, float(value)) for name, value in zip(CLASSES, scores)),
            inference_seconds=elapsed, device=str(self.device),
        )
