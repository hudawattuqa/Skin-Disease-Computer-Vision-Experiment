"""Inspect Experiment 12 FT checkpoint WITHOUT needing PanDerm source code installed."""
import argparse
from pathlib import Path
import torch
from inference_engine import CLASSES

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="weights/ft_best_state.pt")
args = parser.parse_args()
path = Path(args.checkpoint)
if not path.is_file():
    raise SystemExit(f"Checkpoint tidak ditemukan: {path}")
data = torch.load(path, map_location="cpu", weights_only=True)
if "model_state_dict" not in data:
    raise SystemExit("Format tidak cocok: tidak ada model_state_dict")
classes = data.get("class_names")
weight = data["model_state_dict"].get("classifier.weight")
print("Nama file:", path.name)
print("Epoch terbaik:", data.get("epoch"))
print("Urutan kelas:", classes)
print("Bentuk classifier.weight:", tuple(weight.shape) if weight is not None else "tidak ada")
print("Banyak tensor state_dict:", len(data["model_state_dict"]))
print("Val Macro F1:", data.get("val_metrics", {}).get("macro_f1"))
assert tuple(classes) == CLASSES, "Urutan kelas tidak sesuai notebook"
assert weight is not None and tuple(weight.shape) == (8, 768), "Bentuk classifier tidak sesuai"
assert any(k.startswith("backbone.blocks.") for k in data["model_state_dict"]), "Bobot backbone hilang"
print("PEMERIKSAAN DASAR BERHASIL. Lanjutkan load strict pada inference_engine.")
