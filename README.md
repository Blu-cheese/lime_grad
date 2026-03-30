# Grad-CAM

Paper-faithful PyTorch implementation of:

**Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization**  
Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, Dhruv Batra  
ICCV 2017

This repository implements the core Grad-CAM equations from the paper for CNN image classifiers:

- Compute gradients of the pre-softmax target score `y^c` with respect to target-layer feature maps `A^k`
- Global-average-pool those gradients to get channel weights `alpha_k^c`
- Compute the class activation map `ReLU(sum_k alpha_k^c A^k)`
- Upsample the heatmap to the input image size and overlay it on the image

## Project Structure

```text
gradcam/
├── core/
│   ├── hooks.py
│   ├── gradcam.py
├── utils/
│   ├── visualize.py
├── demo.py
requirements.txt
README.md
```

## Install

```bash
pip install -r /Users/adithyashetty/Desktop/lime_grad/requirements.txt
```

## Run The Demo

```bash
python /Users/adithyashetty/Desktop/lime_grad/gradcam/demo.py \
  --image /absolute/path/to/image.jpg \
  --model resnet50 \
  --output /Users/adithyashetty/Desktop/lime_grad/gradcam_result.jpg
```

Example with an explicit class index:

```bash
python /Users/adithyashetty/Desktop/lime_grad/gradcam/demo.py \
  --image /absolute/path/to/image.jpg \
  --model vgg16 \
  --class-index 281 \
  --output /Users/adithyashetty/Desktop/lime_grad/dog_cam.jpg
```

## What This Repo Implements From The Paper

The implementation in [gradcam.py](/Users/adithyashetty/Desktop/lime_grad/gradcam/core/gradcam.py) follows the Grad-CAM method itself, not a different saliency method:

- It uses the target class score before softmax
- It computes gradients with respect to a chosen convolutional feature tensor
- It averages the gradients spatially to obtain importance weights
- It combines forward activations using those weights
- It applies `ReLU` so only positive evidence for the chosen class remains

This matches the Grad-CAM formulation described in the paper for CNN-based models.

## Inputs You Can Use

### 1. Images

These work with the current demo:

- A single image file path passed with `--image`
- Any image format that Pillow can open, such as `.jpg`, `.jpeg`, `.png`, or `.bmp`
- RGB or grayscale images

Notes:

- Grayscale images are automatically converted to RGB
- The demo resizes and center-crops to `--image-size` which defaults to `224`

### 2. Models

The demo currently supports these torchvision classifiers:

- `alexnet`
- `vgg16`
- `resnet50`

These are preconfigured in [demo.py](/Users/adithyashetty/Desktop/lime_grad/gradcam/demo.py#L17).

### 3. Target Layers

You can use:

- The default last convolutional block configured for each supported model
- A custom `--target-layer` string, as long as it names a module inside the model whose output is a single 4D tensor with shape `[batch, channels, height, width]`

Good target layers are usually:

- The last convolution layer
- The last residual block output
- A late convolutional block with strong semantic information and still some spatial resolution

### 4. Target Class

You can use:

- No `--class-index`, which means the model's top-1 predicted class is explained
- An integer class index via `--class-index`

### 5. Core API Tensor Input

If you use the Python class directly instead of the demo, [GradCAM](/Users/adithyashetty/Desktop/lime_grad/gradcam/core/gradcam.py#L35) accepts:

- A PyTorch tensor with shape `[batch, channels, height, width]`
- A batch size of `1` or more
- Any spatial resolution your model supports

## Inputs You Cannot Use

### 1. Unsupported Model Types In The Demo

The current demo does not support:

- Vision transformers
- Object detection models
- Semantic segmentation models
- Captioning or VQA models
- Models outside the three configured torchvision classifiers unless you edit the demo

Why:

- The demo assumes a classifier that returns logits with shape `[batch, num_classes]`

### 2. Unsupported Target Layer Types

Do not use:

- A linear or fully connected layer
- A layer that returns a tuple, dict, or multiple tensors
- A layer whose output is not 4D

Why:

- This implementation expects convolutional activations with spatial dimensions so Grad-CAM can form a localization map

### 3. Unsupported Class Inputs

You cannot use:

- A class name string like `"dog"`
- A WordNet label string from ImageNet
- A one-hot vector in the demo CLI

Use:

- An integer class index only

### 4. Unsupported Image/Tensor Shapes

You cannot pass directly into the core API:

- A tensor shaped `[height, width, channels]`
- A tensor shaped `[channels, height, width]` without a batch dimension
- A non-image tensor

Use:

- `[batch, channels, height, width]`

### 5. Multi-Input Models

This implementation does not currently support models that need:

- An image plus text
- Multiple image tensors
- Extra metadata inputs

The current `GradCAM` call path only forwards one input tensor through the model.

## What A Good Grad-CAM Output Should Look Like

The output is an image with a heatmap overlaid on the original input.

An ideal result should be:

- Class-discriminative: for class `dog`, the heatmap should mostly cover the dog, not unrelated background
- Coarse but meaningful: Grad-CAM is not a pixel-perfect segmentation mask
- Positive-evidence-focused: the hottest regions should correspond to image regions that increased the chosen class score

Example expectations:

- If an image contains both a cat and a dog, the `dog` Grad-CAM should move toward the dog and the `cat` Grad-CAM should move toward the cat
- If the classifier uses the animal's face strongly, the hottest region may cluster around the face rather than the full body
- If the model is biased or wrong, the heatmap may light up misleading context like grass, water, or background texture

The demo prints a summary like:

```text
Model: resnet50
Target layer: layer4.2
Explained class: Labrador retriever (index=208)
Confidence: 0.9342
Saved overlay to: /absolute/path/gradcam_result.jpg
```

## When The Output Is Probably Not Good

Be suspicious if:

- The heatmap covers nearly the whole image for every class
- The heatmap is blank or almost entirely zero
- Changing `--class-index` barely changes the localization
- The chosen target layer is too early and highlights edges/textures instead of semantic regions
- The chosen target layer is not actually part of the forward path used for prediction

## File Guide

- [hooks.py](/Users/adithyashetty/Desktop/lime_grad/gradcam/core/hooks.py): captures target-layer activations and output gradients
- [gradcam.py](/Users/adithyashetty/Desktop/lime_grad/gradcam/core/gradcam.py): implements Grad-CAM
- [visualize.py](/Users/adithyashetty/Desktop/lime_grad/gradcam/utils/visualize.py): preprocessing and overlay utilities
- [demo.py](/Users/adithyashetty/Desktop/lime_grad/gradcam/demo.py): runnable CLI demo

## Limitations

- This repo implements Grad-CAM, not Guided Backpropagation or Guided Grad-CAM
- The demo is centered on torchvision image classifiers
- The code has been syntax-checked locally, but full runtime verification still depends on installing the requirements and running with a real image
