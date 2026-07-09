# Wine Quality Classification Using a Multi-Layer Perceptron

A neural-network classification project that predicts wine quality from physicochemical properties using a Multi-Layer Perceptron (MLP). This repository extends the classical wine-quality classification problem by testing whether a feedforward neural network can improve performance after preprocessing, class balancing, scaling, and hyperparameter tuning.

---

## Project objective

The core question of this project is:

> Can a neural-network model classify wine quality more effectively than simpler machine-learning baselines when trained on structured physicochemical data?

This project is useful as a portfolio piece because it shows:

1. Preprocessing of structured tabular data
2. Handling of class imbalance
3. Scaling-method comparison
4. Neural-network hyperparameter experimentation
5. Performance evaluation with precision, recall, F1-score, and accuracy
6. Clear communication of experimental results

---

## Dataset

- **Dataset:** Wine Quality Dataset from Kaggle
- **Samples:** 6,497 red and white wine observations before cleaning
- **Features:** 11 physicochemical variables
- **Target:** Binary wine-quality label

### Features used

- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Total sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol

### Target transformation

The original wine-quality score is converted into a binary target:

| Label | Meaning | Rule |
|---:|---|---|
| 0 | Bad / lower quality | Quality score below 7 |
| 1 | Good / higher quality | Quality score 7 or above |

---

## Methodology

### 1. Data preprocessing

The preprocessing stage includes:

- Removing missing rows
- Removing duplicate observations
- Transforming the original quality score into a binary label
- Comparing class-balancing approaches
- Scaling numerical features before neural-network training

### 2. Class balancing

Two approaches are compared:

- SMOTE oversampling
- Downsampling

SMOTE combined with StandardScaler produced the strongest reported performance in the experiments.

### 3. Scaling comparison

Different scaling methods were tested:

| Scaling method | Accuracy | F1 Score - Bad | F1 Score - Good |
|---|---:|---:|---:|
| StandardScaler | 79% | 0.79 | 0.80 |
| Normalizer | 50% | 0.67 | 0.03 |
| MaxAbsScaler | 76% | 0.76 | 0.76 |
| MinMaxScaler | 76% | 0.74 | 0.78 |

**Finding:** StandardScaler produced the strongest baseline performance.

### 4. MLP model

The project uses a feedforward neural network through `MLPClassifier`.

Experimented hyperparameters include:

- Number of neurons
- Number of hidden layers
- Learning rate
- Activation function
- Scaling method
- Balancing method

---

## Experimental results

### Neuron-count comparison

| Neurons | Accuracy | F1 Score - Bad | F1 Score - Good |
|---:|---:|---:|---:|
| 5 | 79.0% | 0.78 | 0.80 |
| 10 | 80.0% | 0.80 | 0.81 |
| 18 | 80.5% | 0.79 | 0.82 |
| 20 | 81.6% | 0.81 | 0.83 |
| 50 | 80.6% | 0.80 | 0.81 |
| 100 | 80.9% | 0.81 | 0.81 |
| 500 | 76.1% | 0.74 | 0.78 |

**Finding:** More neurons did not automatically improve performance. Very large hidden layers showed signs of weaker generalization.

### Hidden-layer comparison

| Hidden layers | Accuracy | F1 Score - Bad | F1 Score - Good |
|---|---:|---:|---:|
| (15, 15) | 80.9% | 0.79 | 0.82 |
| (20, 20) | 82.5% | 0.82 | 0.84 |
| (30, 30) | 82.4% | 0.81 | 0.84 |
| (50, 50) | 82.2% | 0.81 | 0.84 |
| (70, 60) | 82.8% | 0.81 | 0.84 |
| (100, 100) | 82.3% | 0.82 | 0.83 |
| (80, 60, 50) | 81.6% | 0.81 | 0.82 |

**Finding:** The best hidden-layer structure was `(70, 60)`.

### Learning-rate comparison

| Learning rate | Accuracy | F1 Score - Bad | F1 Score - Good |
|---:|---:|---:|---:|
| 0.001 | 74.8% | 0.74 | 0.76 |
| 0.01 | 76.9% | 0.75 | 0.78 |
| 0.05 | 79.8% | 0.79 | 0.81 |
| 0.2 | 82.8% | 0.81 | 0.84 |
| 0.5 | 86.4% | 0.86 | 0.87 |
| 0.6 | 85.3% | 0.85 | 0.86 |
| 0.7 | 85.4% | 0.85 | 0.86 |

**Finding:** The best reported learning rate was `0.5`, with 86.4% accuracy.

### Activation-function comparison

| Activation function | Accuracy | F1 Score - Bad | F1 Score - Good |
|---|---:|---:|---:|
| Sigmoid | 86.4% | 0.86 | 0.87 |
| ReLU | 84.4% | 0.84 | 0.85 |

**Finding:** Sigmoid outperformed ReLU in this experiment.

---

## Main conclusion

The strongest MLP configuration achieved **86.4% accuracy**, outperforming the simpler tested configurations. The results show that neural-network performance on structured tabular data depends strongly on preprocessing, scaling, learning rate, and architecture size.

The main lesson is not simply that an MLP can perform well. The stronger lesson is that systematic experimentation matters: scaling choice, hidden-layer design, and learning rate changed the model's performance substantially.

---

## Repository structure

```text
.
├── Project_COS_513.ipynb
├── README.md
├── requirements.txt
└── LICENCE
```

---

## How to run

### 1. Clone the repository

```bash
git clone https://github.com/ekitsoulis/Wine-Quality-Classification-Using-MLP.git
cd Wine-Quality-Classification-Using-MLP
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook Project_COS_513.ipynb
```

---

## Limitations

- The dataset is structured/tabular, so neural networks are not automatically superior to classical ML models.
- The project uses a binary version of the target, which simplifies the original wine-quality score.
- Results should be interpreted as experimental model-comparison results, not as a production wine-quality system.
- Additional validation, cross-validation, and model calibration would strengthen the analysis.

---

## Future improvements

- Compare the MLP directly against the classical ML project in a single summary table.
- Add cross-validation and confidence intervals.
- Add confusion matrices for the best model.
- Add ROC-AUC and PR-AUC metrics.
- Refactor the notebook into a clean Python pipeline.
- Add a Streamlit demo for interactive predictions.

---

## Portfolio relevance

This project demonstrates:

- Neural-network modelling for tabular data
- Preprocessing and scaling experiments
- Class-imbalance handling
- Hyperparameter tuning
- Model evaluation
- Analytical comparison of model choices

It works best as a companion project to the classical wine-quality classification repository, showing how model families can be compared on the same business-style prediction problem.
