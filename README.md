# Brain Tumor MRI Classification

![Banner](images/banner.png)

Classification of brain MRI scans into **4 classes** — Glioma, Meningioma, No Tumor and Pituitary — using **transfer learning** with **MobileNetV2** (pre-trained on ImageNet) in TensorFlow / Keras.

The model reaches **~95% accuracy** on held-out validation images.

## Results

| Class | Correct | Accuracy |
| ----- | ------- | -------- |
| Glioma | 424 / 460 | 92.2% |
| Meningioma | 501 / 516 | 97.1% |
| No Tumor | 107 / 118 | 90.7% |
| Pituitary | 213 / 217 | 98.2% |
| **Total** | **1245 / 1311** | **95.0%** |

No tumor image was classified as "No Tumor". The most common mistake is Glioma predicted as Meningioma.

### Training curves

![Training curves](images/training_curves.png)

### Confusion matrix

![Confusion matrix](images/confusion_matrix.png)

### Sample images

![Sample images](images/samples.png)

## How it works

1. **Data** — 8,745 MRI images loaded with `image_dataset_from_directory` (224×224 RGB), split 85% train / 15% validation.
2. **Augmentation** — random flip, rotation and zoom to reduce overfitting.
3. **Step 1: feature extraction** — MobileNetV2 is frozen; only a new classification head (GlobalAveragePooling → Dropout 0.3 → Dense softmax) is trained (Adam, lr = 1e-3).
4. **Step 2: fine-tuning** — the last 30 layers of MobileNetV2 are unfrozen and trained with a small learning rate (Adam, lr = 1e-5).
5. **Callbacks** — EarlyStopping and ReduceLROnPlateau.

Fine-tuning raised validation accuracy from ~90% to ~95%.

## Dataset

[Brain Tumor MRI Dataset for Deep Learning](https://www.kaggle.com/datasets/alamshihab075/brain-tumor-mri-dataset-for-deep-learning) (Kaggle). The dataset is not included in this repository.

| Class | Images |
| ----- | ------ |
| Glioma | 3,157 |
| Meningioma | 3,453 |
| No Tumor | 711 |
| Pituitary | 1,424 |

Put the `Train` folder (with one subfolder per class) next to the notebook.

## Project Structure

```text
├── brain_tumor_classification.ipynb   # data loading, training, evaluation
├── brain_tumor_model.keras            # trained model
├── predict.py                         # predict the class of one image
├── images/                            # result graphs for this README
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/jyfn7vgbrb-svg/Brain_Tumor_MRI_Classification.git
cd Brain_Tumor_MRI_Classification
pip install -r requirements.txt
```

## Usage

Predict one image with the trained model:

```bash
python predict.py path/to/mri_image.jpg
```

Example output:

```text
Meningioma (98.7%)
```

To train the model again, open `brain_tumor_classification.ipynb` and run all cells.

## Technologies Used

Python, TensorFlow / Keras, MobileNetV2, NumPy, Matplotlib, Seaborn

## Note

This is an educational project. It is not a medical tool and must not be used for diagnosis.

## Author

**Erik Hovhannisyan**

## License

MIT License
