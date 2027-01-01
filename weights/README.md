# Model Weights

This directory stores the trained model checkpoint used by
DermaVision for skin disease classification.

## Model Information

| Property | Description |
|---|---|
| Model | PanDerm Base |
| Architecture | Vision Transformer (ViT) |
| Experiment | Experiment 12 |
| Training Method | Feature Extraction and Partial Fine-Tuning |
| Input Size | 224 × 224 |
| Number of Classes | 8 |
| Test Accuracy | 83.68% |
| Test Macro Precision | 84.70% |
| Test Macro Recall | 84.28% |
| Test Macro F1-Score | 84.35% |

## Download Checkpoint

The model checkpoint is hosted on Google Drive due to
GitHub's standard file size limitations.

[Download ft_best_state.pt](https://drive.google.com/file/d/1m2E0GHeAwv4IQLSArfTIbRYBjy5VZnUE/view?usp=sharing)

After downloading, place the checkpoint in this directory
without changing its filename.

The expected directory structure is:

```text
weights/
├── README.md
└── ft_best_state.pt
```

## Verify Checkpoint

From the project root directory, run:

```bash
python check_checkpoint.py
```

Make sure all required dependencies and the PanDerm source
code have been installed before running the verification.

## Run the Application

```bash
streamlit run app.py
```

## Classification Classes

- Acne
- Actinic Keratosis
- Eczema
- Psoriasis
- Skin Cancer
- Tinea
- Vitiligo
- Warts

## Disclaimer

This model was developed for academic and research purposes.
Its predictions are not intended to replace professional
medical diagnosis.

Use and redistribution of the checkpoint must comply with
the original PanDerm licensing and usage terms.
