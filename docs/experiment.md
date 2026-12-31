# DEEPmammo · Experiment notes

[Project overview](../README.md) · [Source notebook](../deepmammo-cnn-vgg16.ipynb)

## From case records to image labels

The 23D510 report describes 2,948 images after balancing. The notebook combines calcification and mass case tables, selects cropped images from DICOM metadata and joins them to pathology using extracted patient IDs. It groups benign findings with benign findings without callback. Each class contributes 295 images to the 590-image evaluation set.

![Workflow from metadata to evaluation](../assets/DEEPmammo_Breast_Cancer_Detection_Workflow.jpg)

## Reading the report

The CNN predicted malignant for 448 images, including 195 benign crops. VGG16 predicted malignant for 324 images, including 126 benign crops. The first model therefore recovered more malignant labels while generating more false alarms. These are aggregate counts. They cannot tell us which specific images both models missed.

| CNN classification report | VGG16 classification report |
| --- | --- |
| ![CNN report from DEEPmammo](cnn-report.png) | ![VGG16 report from DEEPmammo](vgg16-report.png) |

![Class metric comparison from the laboratory report](comparison.png)

The report rounds CNN accuracy to 60%. Dividing 353 correct predictions by 590 yields 59.83%. The main table uses the original counts for every metric.

## Training behaviour

The CNN training curve continued to improve after validation performance flattened. The VGG16 curves fluctuated and training stopped at epoch 14. The report suggests a mismatch between natural photographs and mammogram crops. That remains a hypothesis. Input resolution, preprocessing and the frozen backbone also differed between the runs.

| Example CNN output | Example VGG16 output |
| --- | --- |
| ![CNN example prediction](../assets/cnn_prediction.png) | ![VGG16 example prediction](../assets/vgg16_prediction.png) |

## A stronger follow-up experiment

- Match each crop to its lesion, side and view. Keeping only the first pathology record per patient can assign a different lesion’s label.
- Preserve the original test partition and group training and validation images by patient. Check for patient overlap before fitting.
- Balance only training data. Use validation loss to select a checkpoint, then evaluate once on the untouched test set.
- Use matched input sizes and model-specific preprocessing. Repeat the comparison across fixed seeds before drawing conclusions about transfer learning.

The classification reports and comparison chart are figures from the team’s DEEPmammo laboratory report.
