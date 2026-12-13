# DPR-Stego

Code for the paper *Reliable Message Delivery in Distribution-Preserving Diffusion
Steganography via Latent Refinement and Calibrated Soft-Decision Decoding*
(under review).

DPR-Stego hides an encrypted message in the initial noise of Stable Diffusion
2.1-base with a distribution-preserving mapping, as in Gaussian Shading, so a
stego image is generated exactly like an ordinary image from the same prompt.
The work is on the receiver side, which is redesigned to deliver the complete
message:

- latent clean-up with differentiable models of JPEG compression and resizing;
- exact (fixed-point) inversion of the DDIM sampler;
- soft-decision LDPC decoding with calibrated log-likelihood ratios;
- check-verified progressive decoding, which tries the receiver stages in order
  of cost and accepts the first message that passes the parity checks.

## Contents

| File | What it does |
| --- | --- |
| `dprstego/core.py` | Stable Diffusion, DDIM generation and inversion (standard and exact), VAE, latent clean-up |
| `dprstego/stego.py` | Hiding scheme: LDPC and repetition codes, ChaCha20 encryption, interleaver, noise mapping, decoders |
| `dprstego/jpeg.py` | Differentiable model of JPEG compression |
| `dprstego/metrics.py` | Log-likelihood ratios and information per noise value |
| `dprstego/data.py` | MS-COCO 2017 captions used as prompts |
| `check_setup.py` | Checks the GPU, PyTorch, packages and disk space |
| `phase2_pilot.py` | Pilot study on 100 images: sources of extraction errors |
| `phase3_messages.py` | 200 test images with encrypted messages; standard receiver |
| `phase4_tune.py`, `phase4_tune2.py` | Choice of the receiver settings on 10 separate tuning images |
| `phase4_receiver.py` | Improved receiver (clean-up, exact inversion) on the 200 test images |
| `phase4_analysis.py` | Finer message sizes, calibrated decoding, information per noise value, statistical tests |
| `phase5_robustness.py` | Resizing, Gaussian noise, Gaussian blur and median filtering |
| `phase5_selection.py` | Check-verified progressive decoding on all eight channels |
| `phase6_security.py` | Noise-space warden (NS-DSer style) on 2,000 cover/stego pairs and a control |
| `phase6_srnet.py` | Image-domain warden (SRNet) on the same images |
| `phase6_mismatch.py` | Sender-receiver mismatch (precision, TF32, step count, timestep spacing, CPU) |
| `theory_reference.py` | Numbers of the theoretical analysis (Section 3.5) and the Gaussian reference in Table 2 |
| `paper_figures.py` | Redraws Figures 2-5 of the paper from the result files |
| `results/` | Summary files and tables of the runs reported in the paper |

## Where each result appears in the paper

| Paper | Scripts |
| --- | --- |
| Section 3.5, Table 2 (column Gauss.) | `theory_reference.py` |
| Section 4.2, Fig. 2 (dashed lines), Table 2 (rows S) | `phase2_pilot.py`, `phase3_messages.py`, `phase4_analysis.py` |
| Section 4.3, Fig. 2 (solid lines), Tables 2 and 3 | `phase4_tune.py`, `phase4_tune2.py`, `phase4_receiver.py`, `phase4_analysis.py` |
| Section 4.4, Fig. 3, Tables 2 and 3 | `phase5_robustness.py`, `phase5_selection.py` |
| Section 4.5, Table 4 | No separate run: repetition codes from `phase3_messages.py`, the other rows from `phase4_analysis.py` and `phase5_selection.py` |
| Section 4.6, Fig. 4 | `phase6_security.py`, `phase6_srnet.py` |
| Section 4.7, Fig. 5 | `phase6_mismatch.py` |

## Requirements

- An NVIDIA GPU with at least 8 GB of memory. All results in the paper were
  obtained on one NVIDIA RTX 4090 (24 GB).
- About 10 GB of free disk space, plus 2.5 GB for the images saved by
  `phase6_security.py`.
- Python 3.12 and PyTorch with CUDA support. Tested with Ubuntu Linux,
  Python 3.12.3, PyTorch 2.14.1 (CUDA 12.6), diffusers 0.43.0,
  transformers 5.23.0 and cryptography 50.0.2.

The first run downloads the model `sd2-community/stable-diffusion-2-1-base`
(about 5 GB) from Hugging Face. It is a community mirror of Stable Diffusion
2.1-base, because the original repository was withdrawn. The MS-COCO 2017
validation captions (241 MB) are also downloaded automatically.

## Installation

```
python3 -m venv .venv
source .venv/bin/activate
```

Install PyTorch with CUDA support using the command shown at
https://pytorch.org/get-started/locally/ for your system, then:

```
pip install -r requirements.txt
python check_setup.py
```

## Running the experiments

Run the scripts in this order. The times are for an RTX 4090.

| Step | Command | Time |
| --- | --- | --- |
| 1 | `python phase2_pilot.py` | under 1 hour |
| 2 | `python phase3_messages.py` | about 30 minutes |
| 3 | `python phase4_tune.py` | 30-40 minutes |
| 4 | `python phase4_tune2.py` | about 1 hour |
| 5 | `python phase4_receiver.py` | about 12 hours |
| 6 | `python phase4_analysis.py` | 5-30 minutes (CPU only) |
| 7 | `python phase5_robustness.py` | about 10 hours |
| 8 | `python phase5_selection.py` | 5-15 minutes (CPU only) |
| 9 | `python phase6_security.py` | 4-5 hours |
| 10 | `python phase6_srnet.py` | about 1 hour |
| 11 | `python phase6_mismatch.py` | 1.5-2 hours |
| 12 | `python paper_figures.py` | a few seconds |
| 13 | `python theory_reference.py` | under a minute (CPU only) |

Each script writes its results to `results/<script name>/`: a summary file
(`summary.txt`) with the main numbers, CSV tables, figures, and `run_info.json`,
which records the GPU, operating system and library versions. A script that is stopped can
be started again with the same command; finished images are kept.

## Notes

- Fixed seeds give the same prompts and the same starting noise on every
  computer. Other GPUs or library versions can change a very small share of the
  recovered noise signs (see Section 4.7 of the paper).
- All experiments use 32-bit arithmetic with TF32 switched off, except in the
  latent clean-up.
- The keys in the scripts are fixed demonstration keys that make the results
  reproducible. Do not use them to hide real secrets.
- The generated images and the saved intermediate values are not included
  because of their size. They can be regenerated with the scripts and are
  available on request.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `torch.cuda.is_available()` is False | Run `python check_setup.py`; it reports whether PyTorch is the CPU-only build or the driver is too old. |
| `CUDA out of memory` | In Step 1 of `phase2_pilot.py`, `phase3_messages.py` or `phase6_security.py`, set `"batch_size": 1` and `"attention_slicing": True`. |
| The MS-COCO download fails | Download http://images.cocodataset.org/annotations/annotations_trainval2017.zip, and copy `annotations/captions_val2017.json` into `data/coco`. |

## License

MIT License; see `LICENSE`.

## Citation

Will be added after publication.
