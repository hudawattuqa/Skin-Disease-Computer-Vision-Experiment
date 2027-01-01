# Third-Party Dependencies

This directory stores the third-party PanDerm source code
required by the DermaVision inference engine.

## About PanDerm

PanDerm is a dermatology foundation model designed to
learn visual representations from dermatological images.

This project uses PanDerm Base as the backbone for
Experiment 12, which is integrated into the DermaVision
skin disease classification application.

## Installation

The PanDerm source code is not directly included in this
repository to avoid duplicating third-party source code.

To prepare the required source code, open a terminal
in the project root directory and run:

```bash
python setup_panderm.py
```

The setup script will prepare the PanDerm source code
required by the inference engine.

## Expected Directory Structure

```text
vendor/
├── README.md
└── PanDerm/
```

## Model Checkpoint

The fine-tuned model checkpoint must be downloaded separately.

See the [Model Weights documentation](../weights/README.md)
for download and installation instructions.

## Usage

After preparing the PanDerm source code and model checkpoint,
run the following commands from the project root directory:

```bash
python check_checkpoint.py
streamlit run app.py
```

## Acknowledgements and License

All credit for the original PanDerm architecture and
pretrained model belongs to the original PanDerm authors
and contributors.

The third-party source code remains subject to its
original license and usage terms.

DermaVision is an academic project that uses PanDerm
for downstream skin disease classification.
