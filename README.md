# C3ANet

This repository is the official PyTorch implementation of **Cross-Cue Collaborative Adaptation for Camouflaged Object Detection** (**C₃ANet**).

C₃ANet revisits multi-cue camouflaged object detection (COD) from the perspective of local trust allocation. It integrates three core components—Boundary Expansion and Reconstruction Module (**BERM**), Cross-Cue Collaborative Adaptive Mechanism (**CCAM**), and Residual Refinement Module (**RRM**)—and provides three backbone configurations (`C3ANet-R`, `C3ANet-S`, and `C3ANet-RS`).

## Acknowledgements

We sincerely thank **Deng-Ping Fan** for his insightful discussions, valuable suggestions, and helpful feedback on this work. We also acknowledge the open-source contributions of [Depth Anything](https://github.com/LiheYoung/Depth-Anything) and [PySODMetrics](https://github.com/lartpang/PySODMetrics).

## Requirements

* `Python >= 3.9` (tested with `Python 3.9`)
* `CUDA >= 11.8` (tested with `CUDA 12.x`; CPU fallback supported)
* `PyTorch >= 1.12.0` (tested with `PyTorch 2.x`)

Create a virtual environment and install dependencies:

```bash
conda create -n c3anet python=3.9 -y
conda activate c3anet
pip install -r requirements.txt
```

> If your GPU requires a specific CUDA build of PyTorch, install `torch` and `torchvision` matching your CUDA version first (e.g., from [pytorch.org](https://pytorch.org/get-started/locally/)), and then run `pip install -r requirements.txt`.

Optional environment variables before running training or inference:

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=2021
export OMP_NUM_THREADS=4
```

## Dataset, Pretrained Weights & Predictions

### 1. Datasets

The four public COD benchmark datasets (RGB images, ground-truth masks, and pre-computed relative depth maps estimated with [Depth Anything](https://github.com/LiheYoung/Depth-Anything)) are packaged in `Data.zip`:

| Resource | Download Link | Extraction Code |
| :--- | :--- | :---: |
| `Data.zip` (`CHAMELEON`, `CAMO`, `COD10K`, `NC4K`) | [Baidu Netdisk](https://pan.baidu.com/s/1z_tSA9Mw42YAxe311An4yA?pwd=6ir9) | `6ir9` |

> For custom images or your own training split, please generate the corresponding relative depth maps (`Depth/`) using [Depth Anything (CVPR 2024)](https://github.com/LiheYoung/Depth-Anything).

Unzip `Data.zip` into the project root so the directory structure matches:

```text
C3ANet/
├── Data/
│   ├── CHAMELEON/
│   │   ├── Imgs/
│   │   ├── GT/
│   │   └── Depth/
│   ├── CAMO/
│   │   ├── Imgs/
│   │   ├── GT/
│   │   └── Depth/
│   ├── COD10K/
│   │   ├── Imgs/
│   │   ├── GT/
│   │   └── Depth/
│   └── NC4K/
│       ├── Imgs/
│       ├── GT/
│       └── Depth/
└── data/
    └── TrainDataset/        # Training split (COD10K-Train + CAMO-Train)
        ├── Imgs/
        ├── GT/
        ├── Depth/
        └── Edge/            # Optional; auto-generated via morphological gradient if omitted
```

### 2. Pretrained Weights

Place the downloaded checkpoints under `./weight/`:

| Model | RGB Backbone | Depth Backbone | Input Size | Download Link | Extraction Code |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `C3ANet-RS` | Swin-Large | Res2Net-50 | `504×504` | [C3ANet_RS_504.pth](https://pan.baidu.com/s/1Y_DniUa5ttHVAvbw7JZypQ?pwd=kq5g) | `kq5g` |
| `C3ANet-S` | Swin-Large | Swin-Large | `504×504` | [C3ANet_S_504.pth](https://pan.baidu.com/s/1hw0rsDjuTffBFx7u16WVGQ?pwd=bxut) | `bxut` |
| `C3ANet-R` | Res2Net-50 | Res2Net-50 | `504×504` | [C3ANet_R_504.pth](https://pan.baidu.com/s/1HG6qGW-jQkFJ6aVNxKDgxQ?pwd=rqmp) | `rqmp` |

### 3. Prediction Maps

Pre-computed prediction maps on all four COD benchmarks are available in `Pred.zip` (extracts to `./Pred/C3ANet/`):

| Resource | Download Link | Extraction Code |
| :--- | :--- | :---: |
| `Pred.zip` (`CHAMELEON`, `CAMO`, `COD10K`, `NC4K`) | [Baidu Netdisk](https://pan.baidu.com/s/1jefNOxcQ9YZckVCY56uPnA?pwd=bggc) | `bggc` |

## Training

To train `C3ANet-RS` (`504×504`, AdamW with polynomial decay):

```bash
python train.py \
  --variant RS \
  --data_root ./data/TrainDataset \
  --img_size 504 \
  --epochs 50 \
  --batch_size 8 \
  --lr 1e-4 \
  --swin_ckpt /path/to/swin_large_patch4_window12_384_22k.pth \
  --res2net_ckpt /path/to/res2net50_v1b_26w_4s-3cf99910.pth \
  --save_dir ./checkpoints
```

To train `C3ANet-R` or `C3ANet-S`, switch `--variant` to `R` or `S`.

## Testing & Evaluation

### Inference

Generate prediction maps on the four COD benchmarks with `test.py`:

```bash
python test.py \
  --variant RS \
  --ckpt ./weight/C3ANet_RS_504.pth \
  --data_root ./Data \
  --datasets CHAMELEON CAMO COD10K NC4K \
  --img_size 504 \
  --save_dir ./results
```

Predictions are saved to `./results/C3ANet_<variant>/<dataset>/`. Add `--save_edge` to also export predicted boundary probability maps into an `Edge/` subfolder.

### Evaluation

Evaluate either your newly generated predictions or the downloaded `Pred.zip` (`./Pred/C3ANet/`) using `eval.py`:

```bash
# Evaluate downloaded Pred.zip
python eval.py --pred_root ./Pred/C3ANet --data_root ./Data --ref RS_504

# Evaluate predictions generated by test.py
python eval.py --pred_root ./results/C3ANet_RS --data_root ./Data --ref RS_504
```

## Adversarial Robustness Evaluation

Scripts for generating transfer-based adversarial examples on `CAMO` and `COD10K` using [SINet](https://github.com/DengPingFan/SINet) as the surrogate model are provided in `Attack/`:

* **`XPGD`** (`Attack/xpgd.py`): Iterative PGD adapted for camouflaged object segmentation (`T = 40`).
* **`SegFGSM`** (`Attack/segfgsm.py`): Single-step segmentation-oriented gradient attack (`T = 1`).
* **`UPGD`** (`Attack/upgd.py`): Iterative momentum-based PGD (`T = 10`).
* **`Jadena`**: Directly uses the official implementation released by the original authors.

Place the pretrained `SINet` checkpoint (e.g., `SINet_40.pth`) into `Attack/SINet/`, then run from `Attack/`:

```bash
python xpgd.py --sinet_ckpt ./SINet/SINet_40.pth --data_root ../Data --datasets CAMO COD10K --save_root ./AdvImages/XPGD
python segfgsm.py --sinet_ckpt ./SINet/SINet_40.pth --data_root ../Data --datasets CAMO COD10K --save_root ./AdvImages/SegFGSM
python upgd.py --sinet_ckpt ./SINet/SINet_40.pth --data_root ../Data --datasets CAMO COD10K --save_root ./AdvImages/UPGD
```

### Attack References

* **Jadena**: R. Gao, Q. Guo, F. Juefei-Xu, H. Yu, H. Fu, W. Feng, Y. Liu, and S. Wang, *"Can You Spot the Chameleon? Adversarially Camouflaging Images from Co-Salient Object Detection,"* in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 2140–2149.
* **XPGD (Attack-COSM)**: Q. Li, Z. Wang, X. Zhang, and Y. Li, *"ATTACK-COSM: Attacking the Camouflaged Object Segmentation Model through Digital World Adversarial Examples,"* *Complex & Intelligent Systems*, vol. 10, no. 4, pp. 5445–5457, 2024.
* **SegFGSM (SegPGD)**: J. Gu, H. Zhao, V. Tresp, and P. H. S. Torr, *"SegPGD: An Effective and Efficient Adversarial Attack for Evaluating and Boosting Segmentation Robustness,"* in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2022, pp. 308–325.
* **UPGD (TorchAttacks)**: H. Kim, *"Torchattacks: A PyTorch Repository for Adversarial Attacks,"* *arXiv preprint arXiv:2010.01950*, 2020.
