# Rusty: Image Classification using MNIST Dataset
![training](https://github.com/AngKS/Rusty-MNIST-Classification/blob/master/assets/training.gif?raw=true)

## Introduction
Rusty recognizes handwritten digits with a convolutional neural network. Follow the [data loader](src/data.rs), [model](src/model.rs), [training loop](src/training.rs) and [inference code](src/inference.rs) to see how the pieces fit together.

## Model Architecture
The model architecture is as follows:

1. Convolutional 2D Layer
2. Convolutional 2D Layer
3. Adaptive Average Pooling Layer
4. Dropout Layer
5. Fully Connected Layer
6. Fully Connected Layer
7. ReLU Activation Function

## Training
The training process configuration is as follows:

```bash
Optimizer: Adam
Number of Epochs: 5
Batch Size: 64
Number of Workers: 4
Learning Rate: 0.00001
```

## Results
The model achieved an accuracy of 97.72% on the test dataset.

```bash
======================== Learner Summary ========================
Model: Model[num_params=531178]
Total Epochs: 5


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 82.872   | 1        | 96.160   | 5        |
| Train | Loss     | 0.125    | 5        | 0.605    | 1        |
| Valid | Accuracy | 93.430   | 1        | 97.720   | 5        |
| Valid | Loss     | 0.070    | 5        | 0.230    | 1        |
```
