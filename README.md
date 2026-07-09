# Wine Quality Classification Using MLP

This project uses a Multi-Layer Perceptron to classify wine quality from physicochemical measurements.

This project is the neural-network companion to my classical machine-learning version of the same wine-quality classification problem.

I created this after the classical machine-learning version because I wanted to test a specific question:

```text
Does a neural-network approach improve the result, or is a classical model enough for this type of tabular dataset?
```

This matters because neural networks are not automatically better. Especially with structured tabular data, preprocessing, scaling, and model tuning can matter more than just using a more complex model.

---

## What I was trying to test

The main idea was to examine how an MLP behaves under different choices:

- Different scaling methods
- Different neuron counts
- Different hidden-layer structures
- Different learning rates
- Different activation functions
- Different balancing approaches

So the project is not just “train an MLP.” It is an experiment on how model choices affect the final result.

---

## Dataset

The dataset contains 6,497 red and white wine samples before cleaning.

Each sample has 11 physicochemical features:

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

The original wine-quality score was transformed into a binary target:

| Label | Meaning | Rule |
|---:|---|---|
| 0 | Bad / lower quality | Quality score below 7 |
| 1 | Good / higher quality | Quality score 7 or above |

This binary setup makes the classification task simpler than the four-class version, but it allows a clearer comparison of MLP configurations.

---

## Preprocessing

The preprocessing included:

- Removing missing rows
- Removing duplicate rows
- Transforming the target variable into a binary label
- Comparing class-balancing approaches
- Scaling the numerical features before training

For neural networks, scaling is not optional. Without proper scaling, the model can train poorly or become unstable.

---

## Scaling comparison

I tested different scaling methods.

| Scaling method | Accuracy | F1 score - Bad | F1 score - Good |
|---|---:|---:|---:|
| StandardScaler | 79% | 0.79 | 0.80 |
| Normalizer | 50% | 0.67 | 0.03 |
| MaxAbsScaler | 76% | 0.76 | 0.76 |
| MinMaxScaler | 76% | 0.74 | 0.78 |

StandardScaler gave the strongest baseline result.

This is an important point because the same model can perform very differently depending on how the input data is prepared.

---

## MLP model

The project uses an MLPClassifier, which is a feedforward neural network for tabular data.

The tested hyperparameters included:

- Number of neurons
- Number of hidden layers
- Learning rate
- Activation function
- Scaling method
- Balancing method

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix

---

## Neuron-count experiment

| Neurons | Accuracy | F1 score - Bad | F1 score - Good |
|---:|---:|---:|---:|
| 5 | 79.0% | 0.78 | 0.80 |
| 10 | 80.0% | 0.80 | 0.81 |
| 18 | 80.5% | 0.79 | 0.82 |
| 20 | 81.6% | 0.81 | 0.83 |
| 50 | 80.6% | 0.80 | 0.81 |
| 100 | 80.9% | 0.81 | 0.81 |
| 500 | 76.1% | 0.74 | 0.78 |

The result shows that adding more neurons does not automatically improve the model. The 500-neuron setup performed worse, which suggests that larger models can generalize worse when the dataset is limited.

---

## Hidden-layer experiment

| Hidden layers | Accuracy | F1 score - Bad | F1 score - Good |
|---|---:|---:|---:|
| (15, 15) | 80.9% | 0.79 | 0.82 |
| (20, 20) | 82.5% | 0.82 | 0.84 |
| (30, 30) | 82.4% | 0.81 | 0.84 |
| (50, 50) | 82.2% | 0.81 | 0.84 |
| (70, 60) | 82.8% | 0.81 | 0.84 |
| (100, 100) | 82.3% | 0.82 | 0.83 |
| (80, 60, 50) | 81.6% | 0.81 | 0.82 |

The best hidden-layer structure was:

```text
(70, 60)
```

Going deeper did not improve the result.

---

## Learning-rate experiment

| Learning rate | Accuracy | F1 score - Bad | F1 score - Good |
|---:|---:|---:|---:|
| 0.001 | 74.8% | 0.74 | 0.76 |
| 0.01 | 76.9% | 0.75 | 0.78 |
| 0.05 | 79.8% | 0.79 | 0.81 |
| 0.2 | 82.8% | 0.81 | 0.84 |
| 0.5 | 86.4% | 0.86 | 0.87 |
| 0.6 | 85.3% | 0.85 | 0.86 |
| 0.7 | 85.4% | 0.85 | 0.86 |

The best reported result came from:

```text
learning_rate = 0.5
```

with accuracy:

```text
86.4%
```

This result should be interpreted carefully. A high learning rate can work in a specific setup, but it is not automatically a general rule.

---

## Activation-function comparison

| Activation function | Accuracy | F1 score - Bad | F1 score - Good |
|---|---:|---:|---:|
| Sigmoid | 86.4% | 0.86 | 0.87 |
| ReLU | 84.4% | 0.84 | 0.85 |

Sigmoid performed better than ReLU in this experiment.

I would not generalize this too broadly. ReLU is often strong in neural networks, but for this dataset and this configuration, sigmoid produced the better result.

---

## Main result

The best MLP configuration achieved:

```text
Accuracy: 86.4%
F1 score - Bad: 0.86
F1 score - Good: 0.87
```

The conclusion is:

```text
For this dataset, preprocessing, scaling, and hyperparameter choices changed the result significantly.
```

---

## Files

```text
.
├── Project_COS_513.ipynb
├── README.md
├── requirements.txt
└── LICENCE
```

---

## How to run

Clone the repository:

```bash
git clone https://github.com/ekitsoulis/Wine-Quality-Classification-Using-MLP.git
cd Wine-Quality-Classification-Using-MLP
```

Create a virtual environment:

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

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook Project_COS_513.ipynb
```

---

## Limitations

This project has some clear limitations:

- The dataset is tabular, so an MLP is not automatically the best model.
- The binary target simplifies the original quality score.
- The reported result depends on preprocessing and split logic.
- More validation would be needed before making strong conclusions.
- Cross-validation would make the comparison stronger.
- The project is currently notebook-based rather than structured as a reusable package.

---

## What I would improve next

The next improvements would be:

1. Compare this MLP directly against the classical ML project in one table.
2. Add cross-validation.
3. Add ROC-AUC and PR-AUC.
4. Add confusion matrices for the best configuration.
5. Refactor the notebook into reusable Python scripts.
6. Build a small Streamlit app for manual wine-quality prediction.

---

## Main takeaway

The MLP achieved a stronger result than the classical wine-quality project, but that does not mean neural networks are always better.

The more honest conclusion is that the MLP worked well after careful preprocessing and tuning. Without that, the model would not be very meaningful.
