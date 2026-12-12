<div align="center">

# CoCo-SAM3

### Harnessing Concept Conflict in Open-Vocabulary Semantic Segmentation

**Yanhui Chen · Baoyao Yang · Siqi Liu · Jingchao Wang**

[Paper](https://arxiv.org/abs/2604.19648) · [Installation](#installation) · [Datasets](#dataset-preparation) · [Evaluation](#evaluation) · [Visualization](#visualization)

</div>

CoCo-SAM3 is a training-free framework for open-vocabulary semantic segmentation
with a frozen SAM3 model. It coordinates evidence from independently prompted
concepts to produce one mutually exclusive semantic label map.

<p align="center">
  <img src="assets/framework.png" alt="CoCo-SAM3 framework" width="100%">
</p>

- **Concept Feature Response (CFR)** aggregates feature responses from alternative
  expressions and accounts for the number of expressions per category.
- **Conflict-Aware Semantic Evidence Calibration (CA-SEC)** combines dual-head
  structural consensus, an adaptive semantic prior, and image-level presence.
- **Frozen inference:** canonical prompts provide structural masks; alternative
  expressions operate in feature space without additional mask decoding.

## Installation

The reference environment is Linux, Python **3.12**, PyTorch **2.9.1**, and
torchvision **0.24.1**. A CUDA GPU with 24 GB VRAM is recommended.

```bash
git clone https://github.com/BaoyaoGroup/CoCo-SAM3.git
cd CoCo-SAM3
conda create -n cocosam3 python=3.12 -y
conda activate cocosam3

pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[sam3]'
```

All dependencies are declared in `pyproject.toml`. The `sam3` extra installs the
official SAM3 package at commit `2d08d7312050b6f65b28f1b458cd91f8cd57814a`,
matching the CoCo-SAM3 reference runtime. MMSegmentation and MMCV are not required.

Request access to the official [SAM3 checkpoint](https://huggingface.co/facebook/sam3),
download the image-model **`sam3.pt`**, and place it in `checkpoints/sam3.pt`.
No fine-tuning is needed. The tokenizer is located automatically in the installed
SAM3 package; use `--bpe /path/to/bpe_simple_vocab_16e6.txt.gz` to override it.

## Dataset preparation

Obtain the validation datasets and prepare their annotations following the
[MMSegmentation dataset guide](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/user_guides/2_dataset_prepare.md).
Use the following layout; `--data-root` points to the common `data/` directory.

```text
data/
├── VOCdevkit/
│   ├── VOC2012/{JPEGImages,SegmentationClass,ImageSets/Segmentation/val.txt}
│   └── VOC2010/{JPEGImages,SegmentationClassContext,ImageSets/SegmentationContext/val.txt}
├── coco_stuff164k/
│   ├── images/val2017/
│   └── annotations/val2017/
├── cityscapes/
│   ├── leftImg8bit/val/<city>/
│   └── gtFine/val/<city>/
└── ade/ADEChallengeData2016/
    ├── images/validation/
    └── annotations/validation/
```

| Dataset key | Classes | Validation images | Label convention |
| --- | ---: | ---: | --- |
| `voc21` | 21 | 1,449 | Background included |
| `context60` | 60 | 5,105 | Background included |
| `coco_object` | 81 | 5,000 | Background + 80 object classes |
| `voc20` | 20 | 1,449 | Background ignored |
| `context59` | 59 | 5,105 | Background ignored |
| `coco_stuff` | 171 | 5,000 | Contiguous train IDs |
| `city` | 19 | 500 | Cityscapes train IDs |
| `ade` | 150 | 2,000 | Unlabeled pixels ignored |

VOC20, PC59, and ADE use one-based source labels: `0` and `255` are ignored, and
valid IDs are shifted down by one. Cityscapes accepts `*_gtFine_labelTrainIds.png`
or converts `*_gtFine_labelIds.png` in memory.

For raw COCO-Stuff masks, create the two evaluation label spaces with:

```bash
python scripts/prepare_coco.py --annotations data/coco_stuff164k/annotations/val2017
```

COCO-S uses `*_labelTrainIds.png`; COCO-O uses `*_instanceTrainIds.png` with
non-object/void pixels assigned to background. The converter preserves raw masks
and refuses to overwrite existing converted files.

Check all image/annotation paths and the split size before loading SAM3:

```bash
python scripts/eval.py --dataset city --data-root /path/to/data --check-only
```

## Evaluation

### One benchmark

```bash
python scripts/eval.py \
  --dataset city \
  --data-root /path/to/data \
  --checkpoint checkpoints/sam3.pt \
  --work-dir outputs/main_table/city
```

Add `--limit 2 --save-predictions --visualize 2` for a small smoke run. The output
contains `metrics.json` and `confusion.npy`, plus optional `predictions/` and
`visualizations/`. Saved predictions use evaluation IDs `0..C-1` and void `255`;
a void prediction at a valid ground-truth pixel counts as a false negative.

### All eight benchmarks

```bash
python scripts/evaluate_all.py \
  --data-root /path/to/data \
  --checkpoint checkpoints/sam3.pt \
  --work-dir outputs/main_table
```

This runs CoCo-SAM3 in main-table order and writes measured results to
`main_table.csv` and `main_table.json`. Partial runs are marked `complete: false`;
the eight-dataset average is only reported after all eight splits are complete.
Only measured results are included; missing measurements are never filled with
reference values.

Add `--gpus 4` to distribute each benchmark across four GPUs. For a single split:

```bash
torchrun --standalone --nproc_per_node=4 scripts/eval.py \
  --dataset ade --data-root /path/to/data \
  --checkpoint checkpoints/sam3.pt --work-dir outputs/main_table/ade
```

Aggregate separately evaluated splits with:

```bash
python scripts/summarize_results.py --work-dir outputs/main_table
```

Re-evaluate saved prediction PNGs without a GPU or checkpoint:

```bash
python scripts/eval.py --dataset city --data-root /path/to/data \
  --predictions outputs/main_table/city/predictions \
  --work-dir outputs/recheck/city
```

The release retains the reference CoCo-SAM3 settings, fixed expression lists, native
SAM3 presence gating, score precision, and automatic dense-feature selection.
Each measured result records its configuration, vocabulary hash, image count,
and runtime information.

## Visualization

Segment one image using a benchmark vocabulary, without ground truth:

```bash
python scripts/demo.py --image /path/to/image.jpg --dataset voc20 \
  --checkpoint checkpoints/sam3.pt --output outputs/demo
```

This saves `prediction.png` and `visualization.png`. To render an existing mask:

```bash
python scripts/visualize.py --dataset city \
  --image /path/to/frankfurt_000000_000294_leftImg8bit.png \
  --prediction outputs/main_table/city/predictions/frankfurt/frankfurt_000000_000294.png \
  --output outputs/example.png
```

Add `--ground-truth /path/to/mask.png` for an image/prediction/GT panel. Raw
Cityscapes label-ID masks also need `--gt-encoding cityscapes_label_ids`.

## Code structure

```text
cocosam3/             # model, evidence extraction, evaluation and visualization
  configs/           # eight benchmark protocols and fixed expression lists
scripts/             # runnable entry points
  eval.py            # evaluate one benchmark
  evaluate_all.py    # evaluate the full main table
  summarize_results.py
  demo.py            # segment a single image
  visualize.py       # render saved masks
  prepare_coco.py    # convert COCO annotations
assets/              # framework figure
pyproject.toml       # package metadata and dependencies
```

## Citation

```bibtex
@article{chen2026cocosam3,
  title={CoCo-SAM3: Harnessing Concept Conflict in Open-Vocabulary Semantic Segmentation},
  author={Chen, Yanhui and Yang, Baoyao and Liu, Siqi and Wang, Jingchao},
  journal={arXiv preprint arXiv:2604.19648},
  year={2026}
}
```

Please also cite [SAM3](https://github.com/facebookresearch/sam3#citing-sam-3).

## License and acknowledgments

CoCo-SAM3 project code is distributed under the [Apache License 2.0](LICENSE).
SAM3 code and checkpoints are provided separately by Meta Platforms, Inc. and
affiliates under the upstream [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
Dataset usage follows the terms of the respective providers.

We thank [SAM3](https://github.com/facebookresearch/sam3),
[MMSegmentation](https://github.com/open-mmlab/mmsegmentation), and
[CorrCLIP](https://github.com/zdk258/CorrCLIP). The README organization and dataset
preparation conventions follow CorrCLIP. The COCO class-ID map follows the
CorrCLIP / [GroupViT](https://github.com/NVlabs/GroupViT) conversion, credited to
NVIDIA Corporation & affiliates, 2021–2022; this repository provides an
independent NumPy/Pillow converter.

We also acknowledge [ConceptBank](https://arxiv.org/abs/2602.06333)
(Pei et al., 2026) for the expanded concept vocabularies.
