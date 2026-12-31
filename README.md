# DEEPmammo · CNN and VGG16 on mammogram crops

**Prawin M and Raghul V** · Biomedical Engineering · PSG College of Technology  
23D510 Image Processing Laboratory

Does a frozen ImageNet backbone improve classification of breast lesion crops? On 590 evaluation images, VGG16 made **14 more correct predictions** than the custom CNN. That small gain hid a larger trade-off. VGG16 correctly classified 69 more benign images but missed 55 more malignant images.

[Training notebook](deepmammo-cnn-vgg16.ipynb) · [Download interactive comparison](https://raw.githubusercontent.com/prawinm-engineer/mammogram-abnormality-detection/main/comparison.html) · [Experiment notes](docs/experiment.md)

## Results at a glance

| Reported run | Custom CNN | Frozen VGG16 |
| --- | ---: | ---: |
| Input | 50 × 50 | 150 × 150 |
| Correct predictions | 353 / 590 | 367 / 590 |
| Accuracy | 59.83% | **62.20%** |
| Malignant recall | **85.76%** | 67.12% |
| Benign recall | 33.90% | **57.29%** |
| Malignant F1 | **68.10%** | 63.97% |
| False negatives | 42 | 97 |
| False positives | 195 | 126 |

| Custom CNN | Frozen VGG16 |
| --- | --- |
| ![CNN confusion matrix](assets/cnn_confusion_matrix.png) | ![VGG16 confusion matrix](assets/vgg16_confusion_matrix.png) |

These are image-level results from the course experiment. The evaluation split also guided early stopping, and images from one patient could appear in both partitions. The figures do not establish clinical performance.

## Explore without training

Download the repository and open `comparison.html` in a browser. Switch between accuracy, class recall and malignant F1. The page works offline.

To recalculate the table from [the four counts per model](results.json) and rebuild the page, run these commands in the project directory with Python 3.10 or newer. No packages are required for this step.

```sh
python compare.py
python -m unittest -v
```

## How the models differ

![Custom CNN and transfer learning architectures](assets/Breast_Cancer_Detection_Architecture_Comparison.jpg)

The CNN learned its filters from the training images. VGG16 kept its ImageNet feature extractor frozen and trained a classification head. The models also used different input resolutions, so the comparison cannot isolate the effect of pretraining.

| CNN training history | VGG16 training history |
| --- | --- |
| ![CNN learning curves](assets/cnn_training.png) | ![VGG16 learning curves](assets/vgg16_training.png) |

## Run the original experiment

1. Attach the JPEG edition of [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) to a Kaggle notebook. The expected directory is `/kaggle/input/cbis-ddsm-breast-cancer-image-dataset/` with `csv/` and `jpeg/` underneath.
2. Import [deepmammo-cnn-vgg16.ipynb](deepmammo-cnn-vgg16.ipynb). Check the packages in [requirements.txt](requirements.txt) and enable access to the ImageNet weights if uncached.
3. Run the cells in order. Verify the matched crop counts before training. Random undersampling and augmentation can change the results between runs.

The repository includes the experiment code and reported results. The dataset and trained weights are external. See the [report figures and interpretation](docs/experiment.md) for label mapping, split limitations and example predictions.

## Project sources

Based on our **DEEPmammo (CNN & VGG16)** laboratory report and [Raghul’s team repository](https://github.com/Rahul-2-specs/Breast-Cancer-Detection-Using-CNN-VGG16/tree/8c6998512d80521622f82e2c4f8d64c524b70f32). The shared notebook and confusion matrices are credited under the [team MIT notice](docs/TEAM-LICENSE.txt). See also the [repository license](LICENSE) and [VGG paper](https://arxiv.org/abs/1409.1556).
