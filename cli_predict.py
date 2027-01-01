"""CLI single-image inference, without Streamlit. Example:
python cli_predict.py --image path/to/photo.jpg --device auto
"""
import argparse
from PIL import Image, UnidentifiedImageError
from inference_engine import PanDermPredictor

parser = argparse.ArgumentParser(description="PanDerm Experiment 12 inference (8 classes)")
parser.add_argument("--image", required=True, help="Path JPG/PNG/WEBP skin photo")
parser.add_argument("--checkpoint", default="weights/ft_best_state.pt")
parser.add_argument("--repo", default="vendor/PanDerm")
parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
args = parser.parse_args()

predictor = PanDermPredictor.from_checkpoint(args.checkpoint, args.repo, args.device)
try:
    with Image.open(args.image) as src:
        photo = src.copy()
except (UnidentifiedImageError, OSError) as exc:
    raise SystemExit(f"Gambar tidak valid: {exc}")
result = predictor.predict(photo)
print(f"Model: PanDerm Base FT checkpoint epoch {predictor.checkpoint_epoch}")
print(f"Prediksi: {result.class_name} | Skor softmax: {result.model_score:.2%}")
print(f"Inference (hanya forward pass): {result.inference_seconds:.3f} detik pada {result.device}")
for name, probability in sorted(result.probabilities, key=lambda x: -x[1]):
    print(f"  {name:20s}: {probability:7.2%}")
print("Catatan: Skor softmax bukan probabilitas diagnosis medis yang terkalibrasi.")
