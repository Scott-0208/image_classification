# Image Classification: Classical Features vs. CNNs

This repository compares two approaches to image classification on two course datasets:

1. **Scene recognition (`bow_scene/`):** classify natural scene photos into 15 categories using hand-designed features (tiny images, bag of SIFT) and nearest-neighbor matching.
2. **32×32 image classification (`cnn_classify/`):** classify small color images into 10 classes with a custom CNN (MyNet) and a fine-tuned, ImageNet-pretrained ResNet18.

## Results

### Task 1: Scene recognition (15 classes, 1,500 test images)

| Features | Classifier | Test accuracy |
|---|---|---|
| Tiny image (16×16 grayscale) | 1-NN, L1 distance | 22.1% |
| Bag of SIFT (400 visual words) | 1-NN, L1 distance | 57.1% |
| Tiny image | Random guessing (baseline) | 6.4% |

Chance level for 15 classes is about 6.7%. Confusion matrices: [`tiny_image.png`](results/bow_scene/tiny_image.png), [`bag_of_sift.png`](results/bow_scene/bag_of_sift.png).

### Task 2: 32×32 classification (10 classes)

| Model | Initialization | Best val. accuracy (epoch) | Final val. accuracy | Time / epoch |
|---|---|---|---|---|
| MyNet | Random | 71.44% (36) | 71.24% | ~41 s |
| ResNet18 | ImageNet pretrained | 87.54% (41) | 87.42% | ~71 s |

Both models were trained with the same settings: 50 epochs, SGD (momentum 0.9), learning rate 0.01, batch size 32, LR ×0.1 at epochs 16, 32, and 45, seed 2025.

Learning curves: [MyNet](results/cnn_classify/mynet/learning_curve.png), [ResNet18](results/cnn_classify/resnet18/learning_curve.png).

**Notes on these numbers**

- They are **validation** accuracies. The labels of the `unlabel/` split are hidden, so no test accuracy can be computed locally.
- The best epoch was chosen using the validation set, so the reported accuracy is slightly optimistic compared with a true held-out test.
- Each model was trained once (single seed), so small differences should not be over-interpreted.
- ResNet18 differs from MyNet in both architecture and pretraining, so the gap reflects both.

## Methods

**Task 1: bag of visual words**
- *Tiny image:* resize to 16×16 grayscale, flatten to a 256-d vector.
- *Bag of SIFT:* dense SIFT descriptors (step 4) on each image; k-means with 400 clusters builds the vocabulary; each image becomes a normalized 400-bin histogram of visual words.
- *Classifier:* 1-nearest-neighbor with L1 (cityblock) distance.

**Task 2: CNNs**
- *MyNet:* three convolution blocks (3→32→64, 64→128→128, 128→256→256) with BatchNorm and ReLU, max-pooling after the first two, a 1×1-convolution residual shortcut around the third block, global average pooling, and a classifier head (256→512→10) with dropout 0.5.
- *ResNet18:* torchvision ResNet18 with ImageNet weights; the first convolution is replaced by a 3×3, stride-1 layer and the max-pool is removed to suit 32×32 inputs; the final layer outputs 10 classes.
- *Training:* cross-entropy loss; augmentation with horizontal and vertical flips, rotation up to 30°, color jitter, and random crop (padding 4); ImageNet normalization; the checkpoint with the best validation accuracy is kept.

## Datasets

Neither dataset is included in this repository. Download the course dataset ([2025 CV_HW2](https://drive.google.com/file/d/1drd5FRa5CnUk4ex9Kha_Yae1cNtfU4uB/view?usp=sharing)) and place it next to this repository:

```
../hw2_data/
├── p1_data/    # Task 1: train/<Category>/*.jpg, test/<Category>/*.jpg (15 scene categories)
└── p2_data/    # Task 2: train/, val/, unlabel/, each with images and annotations.json
```

- **Task 1:** the code uses the first 100 training and 100 test images per category.
- **Task 2:** `train/` has 20000 images, `val/` has 5000, and `unlabel/` has 30,000 images with hidden labels (used only for predictions).

## Setup

```bash
conda create -n cv_hw2_py38 python==3.8.20
conda activate cv_hw2_py38
conda install -c conda-forge cyvlfeat
pip install -r requirements.txt
```

Tested with Python 3.8.20 and PyTorch 2.2.1 (pinned in `requirements.txt`) on WSL2 with a CUDA GPU.

## Usage

### Task 1

```bash
python bow_scene/run.py --feature tiny_image --classifier nearest_neighbor
python bow_scene/run.py --feature bag_of_sift --classifier nearest_neighbor
```

Each run prints the accuracy and saves a confusion matrix as `{feature}.png`. The vocabulary and features are cached as `.pkl` files; delete them if you change the vocabulary size.

### Task 2

Set `model_type` (`'mynet'` or `'resnet18'`) and the training settings in `cnn_classify/config.py`, then train:

```bash
python cnn_classify/train.py --dataset_dir ../hw2_data/p2_data
```

Logs, learning curves, and the best checkpoint are written to `experiment/<model>_<timestamp>_<name>/`.

Predict labels for the `unlabel/` images:

```bash
python cnn_classify/infer.py --model_type resnet18 \
  --checkpoint experiment/<run_folder>/model/model_best.pth \
  --output_path output/pred.csv
```

`infer.py` writes predictions only; it does not compute accuracy.

## Repository layout

```
bow_scene/        Task 1: features, nearest-neighbor classifier, entry point
cnn_classify/     Task 2: models, dataset, training, inference, config
results/          training logs, learning curves, confusion matrices
```

Checkpoints, caches, and prediction files are not stored in the repository.
