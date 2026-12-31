![DEEPmammo — CNN and VGG16 on mammogram crops. The CNN had higher malignant recall and VGG16 had higher benign recall.](assets/recall.svg)

<p align="center">
  <a href="deepmammo-cnn-vgg16.ipynb"><strong>Training notebook</strong></a> &nbsp; · &nbsp;
  <a href="#explore-the-results"><strong>Interactive comparison</strong></a> &nbsp; · &nbsp;
  <a href="docs/experiment.md"><strong>Lab report highlights</strong></a>
</p>

## Which model missed fewer malignant lesions?

**The custom CNN missed 42 malignant crops. VGG16 missed 97.** Yet VGG16 had the higher overall accuracy. We trained both models on the same classification task to understand why those rankings differ.

VGG16 correctly classified **69 more benign crops** but missed **55 more malignant crops**. That left it just 14 correct predictions ahead across 590 images. Accuracy alone hides the difference between those two kinds of error.

| Evaluation metric | Custom CNN | Frozen VGG16 |
| :--- | ---: | ---: |
| Accuracy | 59.83% | **62.20%** |
| Malignant recall | **85.76%** | 67.12% |
| Benign recall | 33.90% | **57.29%** |
| Malignant F1 | **68.10%** | 63.97% |
| False negatives | **42** | 97 |
| False positives | 195 | **126** |

| Custom CNN · 353 correct | VGG16 · 367 correct |
| :---: | :---: |
| ![Custom CNN confusion matrix](assets/cnn_confusion_matrix.png) | ![VGG16 confusion matrix](assets/vgg16_confusion_matrix.png) |

> **Study scope** — These results describe one classroom experiment on cropped lesions. Evaluation images guided early stopping, and the split may include images from the same patient on both sides. Clinical performance remains unknown.

## Inside the experiment

We matched [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) image metadata to pathology labels, balanced the two classes to **2,948 crops** and held out **295 images per class** for evaluation.

![Architecture comparison of the custom convolutional network and frozen VGG16](assets/Breast_Cancer_Detection_Architecture_Comparison.jpg)

| Design choice | Custom CNN | VGG16 |
| --- | --- | --- |
| Input size | 50 × 50 pixels | 150 × 150 pixels |
| Feature extraction | Filters learned from mammogram crops | Frozen ImageNet filters |
| Training | Entire network | Classification head |

The input resolution changed along with the architecture. A follow-up experiment could hold resolution constant, group images by patient and reserve a separate test set to measure the effect of pretraining.

### Training curves

| CNN · widening training and validation gap | VGG16 · fluctuating validation performance |
| :---: | :---: |
| ![CNN accuracy and loss by epoch](assets/cnn_training.png) | ![VGG16 accuracy and loss by epoch](assets/vgg16_training.png) |

<details>
<summary><strong>View example predictions and the processing workflow</strong></summary>

| Custom CNN | VGG16 |
| :---: | :---: |
| ![Custom CNN example prediction](assets/cnn_prediction.png) | ![VGG16 example prediction](assets/vgg16_prediction.png) |

![Data preparation and training workflow](assets/DEEPmammo_Breast_Cancer_Detection_Workflow.jpg)

[Read the classification reports and review the label mapping](docs/experiment.md)

</details>

## Explore the results

**Open the interactive comparison** by [downloading the project ZIP](https://github.com/prawinm-engineer/mammogram-abnormality-detection/archive/refs/heads/main.zip), extracting it and opening `comparison.html` in a browser. Switch between accuracy, recall and F1 offline. No dataset or GPU is required.

<details>
<summary><strong>Recalculate the metrics with Python</strong></summary>

From the project directory, run the following commands with Python 3.10 or newer. They use only the standard library.

```bash
python compare.py
python -m unittest -v
```

[compare.py](compare.py) reads the [confusion matrix counts](results.json) and rebuilds the interactive page. The tests check class totals, accuracy, malignant recall and invalid inputs.

</details>

<details>
<summary><strong>Train both models on Kaggle</strong></summary>

1. Attach the JPEG edition of [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) to a Kaggle notebook. The expected directory is `/kaggle/input/cbis-ddsm-breast-cancer-image-dataset/` with `csv/` and `jpeg/` underneath.
2. Import [deepmammo-cnn-vgg16.ipynb](deepmammo-cnn-vgg16.ipynb). Check the packages in [requirements.txt](requirements.txt) and enable access to the ImageNet weights if uncached.
3. Run the cells in order. Verify the matched crop counts before training. Random undersampling and augmentation can change the results between runs.

The dataset and trained weights are not bundled. The notebook uses Python, TensorFlow, Keras, OpenCV and scikit-learn.

</details>

---

**Prawin M & Raghul V** · Biomedical Engineering · PSG College of Technology  
23D510 Image Processing Laboratory · DEEPmammo

[Team repository](https://github.com/Rahul-2-specs/Breast-Cancer-Detection-Using-CNN-VGG16/tree/8c6998512d80521622f82e2c4f8d64c524b70f32) · [Team MIT notice](docs/TEAM-LICENSE.txt) · [License](LICENSE) · [VGG paper](https://arxiv.org/abs/1409.1556)
