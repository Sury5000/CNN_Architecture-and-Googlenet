# CNN Architectures and Inception (GoogLeNet) – Fashion-MNIST

This project documents my hands-on exploration of **convolutional neural network (CNN) architectures**, progressing from a deep sequential CNN to a **custom Mini GoogLeNet architecture** using Inception modules. The experiments are conducted on the **Fashion-MNIST** dataset using PyTorch.

---

## Objective

The objectives of this work are to:
- Understand how deep CNN architectures extract hierarchical features
- Explore the effect of using multiple small convolution kernels instead of large ones
- Implement and train a CNN using standard sequential layers
- Design and implement an Inception (GoogLeNet-style) module from scratch
- Study how parallel convolution paths improve feature extraction
- Apply global average pooling to reduce overfitting

---

## Dataset – Fashion-MNIST

- Dataset: Fashion-MNIST
- Images: 28 × 28 grayscale images
- Classes: 10 clothing categories
- Training and test sets loaded using `torchvision.datasets.FashionMNIST`
- Normalization applied with mean = 0.5 and std = 0.5

---

## Data Loading

- Batch size: 64
- Training data shuffled
- Test data not shuffled
- Data loaded using PyTorch `DataLoader`
- GPU acceleration enabled when available

---

## Part 1: Deep Sequential CNN Model

### Architecture Design

A deep CNN is implemented using `nn.Sequential` with the following design principles:

- Initial large convolution kernel to capture broader spatial context
- Multiple smaller convolution layers stacked afterward
- Gradual increase in channel depth to extract richer features
- MaxPooling layers used to reduce spatial dimensions
- Fully connected layers used for final classification
- Dropout applied to reduce overfitting

### Architecture Summary

- Convolution (7×7) → ReLU → MaxPooling
- Multiple 3×3 convolutions with increasing channels
- Flatten layer
- Fully connected layers with Dropout
- Final linear layer with 10 outputs

### Training Setup

- Loss function: CrossEntropyLoss
- Optimizer: Adam (learning rate = 0.001)
- Epochs: 20
- Accuracy and loss tracked for both training and test sets

This model demonstrates how deeper and wider CNNs improve feature extraction compared to shallow architectures.

---

## Part 2: Inception Module Implementation

### Inception Module Design

A custom `InceptionModule` is implemented with **four parallel branches**:

1. 1×1 convolution branch
2. 1×1 → 3×3 convolution branch
3. 1×1 → 5×5 convolution branch
4. MaxPooling → 1×1 convolution branch

Key characteristics:
- 1×1 convolutions used for dimensionality reduction
- Padding applied to preserve spatial dimensions
- Outputs from all branches concatenated along the channel dimension

This allows the network to capture features at multiple spatial scales simultaneously.

---

## Part 3: Mini GoogLeNet Architecture

### Network Structure

A simplified GoogLeNet-style architecture is implemented using stacked Inception modules:

- Initial convolution block with Batch Normalization
- First Inception module followed by MaxPooling
- Second Inception module followed by MaxPooling
- Global Average Pooling layer
- Dropout layer
- Final fully connected classification layer

### Architectural Flow

- Input: 1 × 28 × 28
- Inception-based feature extraction
- Spatial downsampling via MaxPooling
- Global Average Pooling reduces feature maps to 1 × 1
- Final classification using a linear layer

---

## Global Average Pooling

- Implemented using `AdaptiveAvgPool2d`
- Replaces large fully connected layers
- Reduces parameter count
- Prevents memorization of exact pixel locations
- Improves generalization

---

## Training and Evaluation

- Both models trained for 20 epochs
- Same training and evaluation loops reused
- Training and test accuracy closely matched
- No significant overfitting observed

The Mini GoogLeNet model achieves better performance and stability compared to the sequential CNN.

---

## Key Observations

- Multiple small convolution kernels extract richer features than single large kernels
- Parallel convolution paths capture multi-scale information
- Inception modules improve representational power without excessive parameter growth
- Global average pooling improves generalization
- Deeper and wider architectures perform better on Fashion-MNIST

---

## Conclusion

This project demonstrates a clear progression from standard deep CNNs to advanced **Inception-based architectures**. By implementing a Mini GoogLeNet from scratch, this work builds a strong understanding of how parallel convolutional structures and global pooling improve performance and generalization in convolutional neural networks.

---
