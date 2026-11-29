---
revised: false
tag: Deep Learning Basics
aliases: 
publish: true
slug: glossary-of-deep-learning-layers
title: Glossary of layers used in Deep Learning
description: A summary of the most common layers employed in modern deep learning architectures
topic: dl-foundations
subtopics:
  - layers
  - reference
  - CNN
  - RNN
type: concept-overview
priority: core
date: 2024-06-05
image: /thumbnails/blocks.jpeg
---

## Introduction

Deep learning architectures are built using layers that perform specific and often simple tasks. It is essential for any machine learning practitioner to have a solid understanding of the different types, functionalities, and purposes of these layers.

I have compiled a concise summary of the most common layers used in deep learning models, and I often refer back to it to refresh my memory and review details. This summary uses PyTorch implementations as references.

The following table provides an overview of the layers and elements that this post will cover:

| Layer                                                                | Description                                                                                                                                                                                                                                                                                                     |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nn.Linear`                                                          | This layer implements a fully connected (dense) layer, where each neuron is connected to every neuron in the previous and next layers.                                                                                                                                                                          |
| `nn.Conv2d`                                                          | Implements the standard 2D convolution operation, where a filter (also known as a kernel) slides over the input data and computes the dot product between the filter weights and the corresponding input value. Used for downsampling the input data, extracting features, and learning spatial hierarchies.    |
| `nn.ConvTranspose2d`                                                 | Also known as transposed convolution or deconvolution, performs an upsampling operation by applying a learnable upsampling filter to the input data.                                                                                                                                                            |
| `nn.MaxPool2d` / `nn.AvgPool2d`                                      | Pooling for downsampling.                                                                                                                                                                                                                                                                                       |
| `nn.ReLU` / `nn.Sigmoid` / `nn.Tanh`                                 | Activation functions necessary for introducing non-linearity to the network and enabling better gradient flow.                                                                                                                                                                                                  |
| `nn.BatchNorm2d` / `nn.LayerNorm`                                    | Normalization techniques used to improve the training stability and speed up convergence by normalizing the input to each layer; can also reduce overfitting.                                                                                                                                                   |
| `nn.Embedding`                                                       | Used for learning embeddings in natural language processing (NLP) tasks. It maps discrete categorical variables (such as words or tokens) to continuous vector representations.                                                                                                                                 |
| `nn.LSTM` / `nn.GRU`                                                 | These layers implement Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) cells, which are popular choices for modeling sequential data.                                                                                                                                                              |
| `nn.Softmax` / `nn.LogSoftmax` / `nn.Sigmoid` / `nn.Tanh` / Identity | Functions used at the last layer for different types of tasks: `nn.Softmax` and `nn.LogSoftmax` for multi-class classification, `nn.Sigmoid` for binary classification, `nn.Tanh` for regression tasks where output is expected to be within a specific range, and Identity for raw output in regression tasks. |
| `nn.CrossEntropyLoss` / `nn.MSELoss` / `nn.BCELoss`                  | Provides various loss functions.                                                                                                                                                                                                                                                                                |

## Fully Connected Layers

A fully connected (dense) layer, implemented in PyTorch as `nn.Linear`, is one of the most fundamental building blocks in neural networks. Each neuron in a fully connected layer is connected to every neuron in the preceding and following layers. This means that every output value is influenced by every input value, allowing for complex interactions.

![[Pasted image 20240630182949.png]]

Fully connected layers are excellent at combining features extracted from previous layers. For example, after a series of convolutional layers, a fully connected layer can combine these features to make a final prediction.

> 💡 **Insight:**  The main purpose of fully connected layers is to learn complex representations of the input data by combining features in a non-linear fashion.

A word of caution: despite their versatility, fully connected layers are computationally expensive, especially when dealing with large input sizes. Each neuron in a fully connected layer has a weight associated with every neuron in the previous layer, leading to a large number of parameters. To mitigate these issues, fully connected layers are often used sparingly and strategically within modern architectures. For example, they are typically placed at the end of convolutional networks, where the input size has been significantly reduced by earlier layers.

## Convolutional Layers

### 2D Convolutions

This is the most common convolution, implemented in PyTorch as `nn.Conv2d`, it performs a convolution operation on input data, typically images. This layer uses a set of learnable kernels that slide over the input data to extract features such as edges, textures, and shapes. Each kernels is convolved with the input, producing a feature map that highlights the presence of specific features at different spatial locations.

![[2dconvolutions.gif]]
The following animation from the paper [A guide to convolution arithmetic for deep learning](https://arxiv.org/pdf/1603.07285) exemplifies the application of a 3x3 filter to a single-channel feature map:

![[2dconvolutions1.gif]]

The words "kernel" and "filter" are often ambiguously used as synonyms, but the distinction becomes really important when the convolutional layer receives a multi-channel output and outputs a multi-channel output as well:

* Kernel: A kernel is a small matrix (e.g., 3x3, 5x5) that slides over a single channel of the input data to perform the convolution operation. Each kernel captures local patterns in the input.
* Filter: A filter is composed of multiple kernels, one for each channel in the input. For example, if the input has three channels (as in an RGB image), a filter will have three corresponding kernels. Each kernel slides over its respective channel in the input, and the results of all the individual kernels are summed to produce the output of the filter. This summed output is a single channel feature map.

> 💡 **Example:**  ResNet-50 applies a 2D convolution in its first layer. The input of the layer is a 224x224x3 RGB image, and a 7x7 convolution reduces it into a 112x112x64 feature map. In order to output 64 feature maps, the convolution employs 64 kernels, each one having 3 learnable filters of size 7x7.

There are plenty of reasons why convolutional layers are so popular:
* 2D convolutions excel in capturing spatial hierarchies of features within images. They can detect low-level features like edges and textures in early layers, gradually learning higher-level features such as shapes and objects in deeper layers. This hierarchical feature extraction is crucial for tasks like image classification, object detection, and segmentation.
* Unlike fully connected layers, where each neuron is connected to every input neuron, 2D convolutions use a shared set of parameters (kernels). This parameter sharing significantly reduces the number of learnable parameters, making the network more efficient and easier to train. This is a ground-breaking improvement!
* They are customizable by many parameters such as stride and padding, which allow practitioners to choose how to manipulate the input data appropriately.
* Convolutional architectures have proven effective across a wide range of computer vision tasks, showing great generalization.

On the other hand, convolutions have its limitations:

* Each neuron in a convolutional layer has a fixed receptive field determined by the kernel size. This fixed size may limit the model's ability to capture global context or larger patterns that span across the entire input, especially in tasks where global information is crucial. This is why transformer architectures sometimes are able to surpass convolutional architectures.
* The hierarchical nature and abstraction of features learned by deep CNNs can sometimes make it challenging to interpret how and why the model makes specific predictions

> 💡 **Example:**  Object detection in cluttered scenes is a situation where an architecture based on convolutional layers may struggle, because multiple objects may overlap or occlude each other. This requires integrating information across large spatial extents or understanding complex relationships between objects. Here, a transfomer-based architecture may be more suitable

Please check out the post [Intuitively Understanding Convolutions for Deep Learning](https://towardsdatascience.com/intuitively-understanding-convolutions-for-deep-learning-1f6f42faee1) for a thoroughly detailed yet intuitive explanation of convolutions.

> 💡 **Insight:** Convolutional layers can be stacked together to learn hierarchical features from images, making them a powerful tool for extracting rich features. They are way more efficient than fully connected layers because they only have to learn the parameters of small kernels

### Transposed Convolutions
Transposed convolutions, implemented in Pytorch as `nn.ConvTranspose2d`, are used to upsample (increase the spatial resolution of) a feature map. They achieve this by adding neighboring values in the input layer, weighted by a convolution matrix. This process effectively reverses the downsampling performed by regular convolutions, making it useful for tasks like image generation and semantic segmentation.

This great example from ["Understand Transposed Convolutions"](https://towardsdatascience.com/understand-transposed-convolutions-and-build-your-own-transposed-convolution-layer-from-scratch-4f5d97b2967) provides an intuition for a 2x2 single channel input, which is upsampled via a 3x3 transposed convolution to a 3x3 single channel output.

![[Pasted image 20240630185517.png]]

First, each element in the input layer is multiplied by each value in the kernel (green). Then, the resulting layers (in blue) are added element-wise to produce a 3x3 output. Naturally, the exact same numbers are not restored. The kernel parameters are learned to get better results.

![[Pasted image 20260516191254.png]]

Transposed convolutions are often called deconvolutions, and are implemented in Pytorch as `nn.ConvTranspose2d`

* kernel size: in the example above it was 3x3. when the kernel size gets larger, we "disperse" ever single number from the input layer to a broader area.

> upsampling layers often disturb me a bit, because it feels like they are doing an impossible task. once resolution is lost, how is it possible that these "magnifying" layers restore it? on the other hand, I do feel that convolutions make more sense because they are summarizing information into key descriptors.
> the key insight is that the upsampling layers are not working alone: often the compressed representation has semantic understanding, which is combined with skip connections to obtain higher dimensional results.
## 1x1 convolutions

1x1 convolutions are a specialized form of 2D convolution where the kernel size is 1. They may seem a pointless at first, with such a small receptive field one cannot really learn any spatial patterns from the input. Nevertheless, they do offer several significant advantages:

- **Dimensionality Reduction**: They allow for mapping an input feature map with depth N to an output feature map with depth `M<N`, effectively reducing the number of channels.
- **Channel-Wise Information Exchange**: They facilitate the exchange of information between channels, enhancing feature interactions.
- **Efficiency**: Due to the small kernel size, 1x1 convolutions are computationally efficient, requiring fewer parameters to learn.

> 💡 **Example:** Popular architectures like ResNet and Inception extensively utilize 1x1 convolutions for their efficiency and ability to transform feature dimensions.

![[Pasted image 20240701001036.png]]
*Image from ["A Comprehensive Introduction to Different Types of Convolutions in Deep Learning"](https://towardsdatascience.com/a-comprehensive-introduction-to-different-types-of-convolutions-in-deep-learning-669281e58215)*

### Atrous Convolutions

Also known as dilated convolutions, these convolutions expand the effective receptive field by inserting holes between kernel elements, controlled by a dilation rate parameter. This technique enables the network to capture spatially distant features more effectively without downsampling through pooling operations.

![[atrous.gif]]
### 3D Convolutions

2D convolutions do perform convolution on 3D inputs, but a key distinction here is that each filter depth is the same as the input layer depth (depth being the number of channels).

A 3D convolution is a generalization of a 2D convolution, where the filter depth is smaller than the input layer depth, and the filter slides in all 3 dimentions (height, width and channels of the image)

![[Pasted image 20240630190526.png]]
*Image from ["A Comprehensive Introduction to Different Types of Convolutions in Deep Learning"](https://towardsdatascience.com/a-comprehensive-introduction-to-different-types-of-convolutions-in-deep-learning-669281e58215)*
## Pooling Layers

Like convolutional layers, pooling operators use a fixed-shape window that slides over the input regions based on its stride, computing a single output for each location covered by the window (often referred to as the pooling window). However, unlike convolutional layers, which perform cross-correlation between inputs and kernels, pooling layers contain no parameters (no kernel). Instead, pooling operators are deterministic, typically computing either the maximum or average value of the elements within the pooling window. These operations are known as maximum pooling (max-pooling) and average pooling, respectively.

![[Pasted image 20240701001340.png]]
*Image from [Deep Neural Networks on Chip - A Survey](https://www.researchgate.net/publication/340812216_Deep_Neural_Networks_on_Chip_-_A_Survey)*

When handling multi-channel input data, the pooling layer processes each input channel independently, unlike convolutional layers that sum the inputs across channels. As a result, the number of output channels in the pooling layer remains the same as the number of input channels.

A few implications of using pooling are:
- The combination of convolutional and pooling layers facilitates hierarchical feature learning and reduces the spatial dimensions of the data.
- The dimensionality reduction (downsampling) makes the network faster and more efficient.
- Pooling layers inherently lose information and fine-grained details. Max pooling, for example, discards potentially important information.

> 💡 **Insight:** In a convolutional network, the deeper we go, the larger the receptive field (relative to the input) to which each hidden node is sensitive. Pooling layers expedite this process by reducing spatial resolution, allowing the convolution kernels to cover a larger effective area.

Note: Global Average/Max Pooling is a type of layer often used to reduce the data from each channel to a single value. It's simply using a filter size = (W,H)
## Activation Layers

Activation layers introduce non-linearity into the network, enabling it to learn complex patterns. Without activation functions, the network would essentially behave like a linear regression model, regardless of its depth. Here are some of the most commonly used activation functions in deep learning:

![[Pasted image 20240701002235.png]]

In Pytorch, convolutional layers do not apply activation function by default. One has to manually add activation layers (`nn.ReLU` / `nn.Sigmoid` / `nn.Tanh`) typically applied after each convolutional layer and fully connected layer. They are not applied after pooling layers.

| **Use Case**               | **Activation Function** | **When to Use**                                          | **Why**                                                                             | **Drawbacks**                                            |
| -------------------------- | ----------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------- | -------------------------------------------------------- |
| General Use                | ReLU                    | Default choice for hidden layers in most neural networks | Efficient computation, mitigates vanishing gradient problem, works well in practice | Can lead to dead neurons (neurons may stop learning)     |
| Binary Classification      | Sigmoid                 | Output layer for binary classification tasks             | Outputs values between 0 and 1, interpretable as probabilities                      | Can cause vanishing gradients, computationally expensive |
| Multi-class Classification | Softmax                 | Output layer for multi-class classification tasks        | Outputs a probability distribution over classes, with probabilities summing to 1    | Not suitable for hidden layers                           |
| Zero-centered Data         | Tanh                    | Hidden layers when zero-centered outputs are desired     | Output ranges from -1 to 1, helping in centering the data                           | Can cause vanishing gradients, computationally expensive |

> 💡 **Benefits of ReLU**: You will notice that most models choose ReLU as their activation function. This is due to many benefits:
> - Its gradient is either 0 or 1, which helps maintaining stronger gradients during backpropagation, allowing for faster and more effective training
> - It outputs either 0 for negative values, creating sparsity in the activations, which can improve network performance and reduce computation
> - Other activation functions involve exponential calculations, which are computationally expensive.

> 💡 **Insight:** Without activation functions, the entire neural network would collapse into a single linear function, making it unable to learn from data with non-linear patterns.

At this point, we can look at how these basic layers are chained into a very simple CNN for classification into 10 classes (e.g. MINST digit classification):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(in_features=32 * 8 * 8, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = x.view(-1, 32 * 8 * 8)  # Flatten the tensor
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x

# Example usage
model = SimpleCNN(num_classes=10)
print(model)
```

## Normalization

Normalization generally refers to techniques that adjust the scale of input data to a standard range, often between 0 and 1 or with a mean of 0 and variance of 1. The goal is to improve the convergence of optimization algorithms and prevent features with larger numerical ranges from dominating those with smaller ranges. 

Within a deep neural network such as the `SimpleCNN` shown above, activation layers such as ReLu produce activations on its neurons. As we train the network, the distribution of these activations changes constantly due to weight updates, a phenomenon known as **internal covariate shift**. This internal covariate shift can slow down the convergence of the network, make the training process less stable, and make the model more sensitive to the choice of hyperparameters such as the learning rate.

> 💡 **Insight:** Internal covariate shift can cause the computed gradients to be unstable, leading to vanishing or exploding gradients. Inconsistent activation distributions can slow down convergence as well, requiring more iterations to learn meaningful representations. Think of it as learning a "moving target", that's really hard. The main goal of normalization is to transform these activations so that they fall within a more standardized range. With fixed activations, we can increase the learning rate and speed up the convergence.

Normalization layers are designed to overcome the issue of internal covariate shift. Let's make this very explicit with a toy example. Say we consider the activations of two training samples A and B at a certain layer within a deep neural network.

- **Without Normalization**:

    - **Training Sample A**: Activations might be in the range of `[100, 200, 300]`.
    - **Training Sample B**: Activations might be in the range of `[1, 2, 3]`.
- **With Normalization**:
    
    - Adjust activations to have a mean of zero and standard deviation of one.
    - After normalization (and the exact numbers will depend on the normalization technique used):
        - **Training Sample A**: Activations might be transformed to `[0.5, 1, 1.5]`.
        - **Training Sample B**: Activations might be transformed to `[-0.5, 0, 0.5]`.

This normalization ensures that the activations from different training samples are within a common range, making the training process more stable and efficient. The network can then learn more effectively, as the optimization process is dealing with a more predictable and controlled range of activation values.

#### Batch Normalization

**Batch Normalization**

During training, we split the dataset into mini-batches of small size (e.g., 8 or 16), feed each one through the network, compute the loss and its gradient, and perform one weight update per mini-batch.

Batch normalization (BN) normalizes the output of a layer **separately for each channel**. A conv layer produces a tensor of shape (N, C, H, W): N images in the batch, C channels (feature maps), each of size H × W. For each channel c, BN gathers all the values that channel produced across the whole batch and all spatial positions (N × H × W values), and computes a single mean `μ_c` and variance `σ²_c` from them. Every value in that channel is then normalized with that channel's statistics, and rescaled with two learnable parameters, `γ_c` (scale) and `β_c` (shift):

```
y = γ_c · (x − μ_c) / sqrt(σ²_c + ε) + β_c
```

So a layer with 50 channels has 50 means, 50 variances, 50 γ's and 50 β's. Only γ and β are learned by gradient descent; they let the network undo or adjust the normalization if that helps. The small constant ε avoids division by zero.

During training, `μ_c` and `σ²_c` come from the current mini-batch, and BN also keeps running averages of them. At inference, when there may be no batch to average over, BN uses those stored running averages instead. This difference between training and inference behavior is a common source of bugs and of gaps between training and validation performance.

BN was originally motivated as a fix for "internal covariate shift" (the changing distribution of each layer's inputs during training), but later work suggests its main benefit is making optimization smoother and more stable, which allows higher learning rates and faster convergence. Because its statistics are computed across the batch, it works poorly with very small batches, where GroupNorm or LayerNorm are common alternatives.

The following snippet is a good summary of this:

```python
def BatchNorm(x, gamma, beta, eps=1e-5):
  """
  BatchNorm performs batch normalization on input x.

  Args:
      x: Input data of shape (N, C, H, W).
      gamma: Scale factor of shape (1, C, 1, 1).
      beta: Shift factor of shape (1, C, 1, 1).
      eps: A small epsilon value for numerical stability (default: 1e-5).

  Returns:
      The normalized input of shape (N, C, H, W).
  """
  # Calculate mean and variance of the input across all except channel dimension
  mean = x.mean(dim=[0, 2, 3], keepdim=True)
  var = x.var(dim=[0, 2, 3], keepdim=True)

  # Normalize the input
  x_hat = (x - mean) / torch.sqrt(var + eps)

  # Scale and shift the normalized input
  return x_hat * gamma + beta
```

Applying batch normalization with minibatches of size 1 would result in no learning at all because subtracting the means would leave each hidden unit with a value of 0. The method proves effective and stable only with sufficiently large minibatches. This highlights the importance of batch size when using batch normalization; proper calibration or adjustment of batch size is crucial for optimal performance. 

> 💡 **Consideration:** Typically, after training, we use the entire dataset to compute stable estimates of the variable statistics and then fix them at prediction time. Hence, batch normalization behaves differently during training than at test time. Recall that dropout also exhibits this characteristic.

> 💡 BN solved a big practical problem in 2015 and let much deeper networks train reliably. Nearly all of its downsides come from one design choice: **it computes statistics across the batch, so each sample's output depends on the other samples in the batch.** Most of the criticism traces back to that.

#### Layer Normalization

Batch normalization computes its statistics across the batch: for each channel, it averages over all images in the mini-batch. Layer normalization (LN) instead computes its statistics **within each individual example**, across that example's features. No information is shared between samples in the batch, which makes LN well suited to recurrent neural networks (RNNs), transformers, and situations where batch sizes are small or vary.

Consider an input tensor `x` of shape (N, H, W, C): N examples in the batch, each a feature map of size H × W with C channels. For each example n, LN gathers all H × W × C values of that example and computes a single mean `μ_n` and variance `σ²_n` from them. Every value in that example is then normalized with those two numbers, and rescaled with learnable parameters γ (scale) and β (shift):

```
y = γ · (x − μ_n) / sqrt(σ²_n + ε) + β
```

The following snippet shows the computation:

python

```python
import tensorflow as tf

def LayerNorm(x, gamma, beta, eps=1e-5):
  """
  Layer normalization over height, width and channels.

  Args:
    x: Input tensor of shape (N, H, W, C).
    gamma: Learnable scale, shape (H, W, C).
    beta: Learnable shift, shape (H, W, C).
    eps: A small constant to prevent division by zero.

  Returns:
    Normalized tensor of shape (N, H, W, C).
  """
  # One mean and variance per example, over height, width and channels
  mean = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)                      # (N, 1, 1, 1)
  variance = tf.reduce_mean(tf.square(x - mean), axis=[1, 2, 3], keepdims=True)  # (N, 1, 1, 1)

  # Normalize
  norm_x = (x - mean) / tf.sqrt(variance + eps)

  # Scale and shift (gamma and beta broadcast over the batch dimension)
  return gamma * norm_x + beta
```

The `mean` and `variance` have shape (N, 1, 1, 1): for every example we get a single scalar mean and variance, with no distinction between channels, and we subtract and divide elementwise. The learnable parameters γ and β then scale and shift the result. Unlike BN, where γ and β have one value per channel, here they have one value per element of the normalized shape (H × W × C), shared across all examples in the batch.

Because the statistics come from a single example, LN behaves **identically during training and inference**. There are no running averages to store and no train/eval mode switch, so batch size never enters the computation.

Note that "layer normalization" is applied over different axes in different contexts:

- In **RNNs**, LN is applied at each time step, per example, over the hidden units. Variable sequence lengths are therefore not a problem, unlike with BN.
- In **transformers**, each token is normalized over its feature dimension only.
- In **Keras**, `tf.keras.layers.LayerNormalization()` defaults to `axis=-1`, which normalizes over **channels only**, separately at each spatial position, with γ and β of shape (C,). This differs from the snippet above. Modern CNNs such as ConvNeXt use this per-position variant.

In CNNs, normalizing over the whole example (H, W, C) forces all channels to share one mean and variance, which erases useful differences between feature detectors. It tends to underperform BN when batches are large enough. GroupNorm offers a middle ground: it normalizes over groups of channels within each example. With a single group, its statistics are the same as the snippet above.

#### Comparison

The following table summarises the key points:

| Aspect                            | Batch Normalization                       | Layer Normalization                 |
| --------------------------------- | ----------------------------------------- | ----------------------------------- |
| Normalization Method              | Across the batch                          | Across the features for each sample |
| Requires Large Batch Size         | Yes                                       | No                                  |
| Suitability for CNNs              | Very good                                 | Less effective                      |
| Suitability for RNNs/Transformers | Less effective                            | Very good                           |
| Inference Behavior                | Uses moving averages of mean and variance | Consistent behavior as in training  |
I also find the illustration for the post [Build Better Deep Learning Models with Batch and Layer Normalization](https://www.pinecone.io/learn/batch-layer-normalization/) to be of great help when it comes to understanding the differences:


![[Pasted image 20240702053918.png]]
*Batch normalization*

![[Pasted image 20240702053934.png]]
*Layer normalization*

![[Pasted image 20260927153807.png]]

#### When to use which? 

A simple decision flow:

- **Sequences with variable length** (transformers, RNNs, time series) → LayerNorm. Padding tokens would corrupt batch statistics; per-sample stats sidestep that.
- **Inference at batch size 1** (real-time serving, mobile, edge) → LayerNorm. BN's running stats can drift from the inference distribution; LN doesn't have the problem.
- **Distributed training across many GPUs** → LayerNorm by default; BN only with SyncBatchNorm and the synchronization tax it brings. Most modern recipes prefer LN to avoid the sync.
- **Convolutional classifier with reasonable batch size (≥32)** → BatchNorm. The stochastic noise from batch sampling is a useful regularizer; this is why ResNets and most classical CNNs use it.
- **Style transfer or generative models that need to remove per-image statistics** → InstanceNorm (which is just LN restricted to spatial axes within each channel).
- **Training with batch size constraint (e.g., big segmentation models that fit only 2–4 samples per GPU)** → GroupNorm. It's the in-between: per-sample like LN, but channel-aware.
#### Ordering

Why Conv → BN → ReLU is the canonical choice (from the original BatchNorm paper, Ioffe & Szegedy 2015):

1. BN normalizes the pre-activation. The nonlinearity then acts on a distribution that's been forced to roughly zero-mean, unit-variance (before BN's own learnable scale/shift γ, β get applied). For a saturating activation (sigmoid, tanh), that keeps most values in the non-saturating, roughly-linear middle of the curve — avoiding the classic vanishing-gradient problem from activations sitting in the flat tails. That was the paper's original motivating case.
2. For ReLU specifically, normalizing before it means the distribution feeding ReLU is roughly symmetric around a controllable point (β) — so roughly half the units get zeroed and half pass through, a healthy, non-degenerate split. If BN instead normalizes after ReLU, it's standardizing a distribution that's already been truncated at zero — strictly non-negative, right-skewed, with a spike of exact zeros from every unit ReLU killed. BN still computes valid statistics over that, it's just a distribution shape the technique wasn't designed around.
3. A practical, non-theoretical bonus: Conv and BN are both linear/affine operations, so if BN immediately follows Conv with nothing in between, they can be algebraically fused into a single equivalent convolution at inference time (a standard deployment optimization). Insert a nonlinearity between them and that fusion is no longer possible.

## Embedding layers

Embedding layers are a foundational component in natural language processing (NLP), and are commonly used in transformer architectures.

They are designed to convert discrete categorical variables into continuous vectors, effectively mapping items (such as words) into a high-dimensional space. This mapping captures semantic relationships between items, facilitating tasks like word prediction, classification, and clustering.

Concretely, an embedding layer is a lookup table where each entry corresponds to a vector representation of a unique item from the input space. For example, in the context of text, each word in the vocabulary is assigned a unique vector. These vectors are learned during training and capture the semantic meaning of words based on their usage in the training data.

## Recurrent layers

Recurrent layers are fundamental for processing sequential data, such as time series, text, and audio. They enable neural networks to maintain information about previous elements in a sequence, capturing temporal dependencies and contextual information. The two most commonly used recurrent layers are Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU).

## The last layer

The final layer in a neural network is crucial for producing the desired output format, whether it's for classification, regression, or another task. Different activation functions serve different purposes, and selecting the right one is key to achieving good performance.

### Final Layers Summary

| Activation Function | Use Case                                        | Characteristics                                         | Typical Usage Example                               |
|---------------------|-------------------------------------------------|--------------------------------------------------------|---------------------------------------------------|
| `nn.Softmax`        | Multi-class classification                      | Converts logits to probabilities that sum to 1         | Image classification with multiple classes         |
| `nn.Sigmoid`        | Binary or multi-label classification            | Maps output to (0, 1) range                            | Binary classification, multi-label classification  |
| `nn.Tanh`           | Regression or bounded outputs                   | Maps output to (-1, 1) range                           | Regression tasks requiring bounded outputs         |
| `nn.Identity`       | No activation required                          | Passes input directly as output                        | Conditional activations, certain output layer setups |


