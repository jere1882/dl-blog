---
revised: false
tag: Computer Vision, Deep Learning Basics
aliases:
publish: true
slug: checkbox-detection-opencv-yolo-gemini
title: "Checkbox Detection: OpenCV vs YOLO vs Gemini"
description: "A comprehensive comparison of three approaches to checkbox detection: traditional computer vision (OpenCV), deep learning (YOLOv11), and foundation models (Gemini)"
topic: computer-vision
subtopics:
  - object-detection
  - YOLO
  - Gemini
  - OpenCV
  - comparison
type: project
priority: core
date: 2025-01-01
image: /assets/Pasted image 20251207133935.png
---

## Introduction

Checkbox detection in scanned documents is a common task in document processing pipelines. Whether you're automating form processing, digitizing surveys, or extracting data from legacy paperwork, reliably detecting and classifying checkboxes (filled vs. unfilled) is essential.

In this post, I'll walk through three approaches to solve this problem:

1. **Traditional Computer Vision with OpenCV** - Using contour detection and heuristics
2. **Deep Learning with YOLOv11** - Training an object detection model
3. **Foundation Model with Gemini** - Using Google's Gemini vision API for zero-shot object detection

Each approach has its merits, and the best choice depends on your specific constraints. Let's dive in.

![[d2.jpg]]
*A scanned form with multiple checkboxes to detect*

## Summary of Results

Before diving into the implementation details, here's a quick comparison of the three approaches evaluated on a validation set of 8 images containing 176 checkboxes:

| Method | GT | Pred | **R@0.3** | **P@0.3** | **mAP@50** (VOC) | **AP@75** | **mAP@50-95** (COCO) |
|--------|----|------|-----------|-----------|------------------|-----------|----------------------|
| **OpenCV** | 176 | 101 | 0.386 | 0.673 | 0.408 | 0.083 | 0.210 |
| **YOLOv11** | 176 | 202 | 0.824 | 0.718 | 0.681 | 0.041 | 0.236 |
| **Gemini 2.5 Pro** | 176 | 176 | 0.869 | 0.869 | 0.570 | 0.003 | 0.126 |
| **Gemini 3.0 Pro** | 176 | 175 | **0.994** | **1.000** | **0.944** | **0.089** | **0.350** |

**Key Takeaways:**
- **Gemini 3.0 Pro** achieves near-perfect detection (99.4% recall, 100% precision at IoU=0.3) with zero training data
- **YOLOv11** provides strong performance (82.4% recall, 71.8% precision) with minimal training data and fast inference
- **OpenCV** offers fast inference but struggles with recall (38.6%), missing over 60% of checkboxes
- **Gemini 2.5 Pro** shows good detection but poor localization compared to Gemini 3.0 Pro

For detailed metrics and analysis, see the [Evaluation Metrics](#evaluation-metrics) section below.

## Approach 1: OpenCV (Traditional Computer Vision)

The OpenCV approach uses classical image processing techniques to identify checkbox-like shapes through a pipeline of preprocessing, detection, and classification. Nowadays many people would just jump straight to ML based techniques, yet traditional CV techniques are very powerful, debuggable and fast; and should not be overlooked.

I tried different approaches and arrived at the following pipeline, which I will exemplify with this image:
![[Pasted image 20251207133906.png]]
### Step 1: Preprocessing

The first step converts the image to a binary mask using adaptive thresholding:

```python
def preprocess_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Adaptive thresholding handles varying lighting conditions
    adaptive_thresh = cv2.adaptiveThreshold(
        image, 
        maxValue=255, 
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        thresholdType=cv2.THRESH_BINARY_INV,
        blockSize=11, 
        C=2
    )
    return adaptive_thresh
```

Adaptive thresholding calculates a local threshold for each pixel based on its neighborhood, making it robust to uneven lighting in scanned documents.

![[Pasted image 20251207133849.png]]
### Step 2: Contour Detection

Once we have a binary image, we find contours (continuous boundaries) using OpenCV:

```python
contours, _ = cv2.findContours(processed_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
```

![[Pasted image 20251207133915.png]]
### Step 3: Filtering Checkbox Candidates

Not every contour is a checkbox. We apply several filters:

1. **Aspect ratio**: Checkboxes are square-ish (aspect ratio ≈ 1)
2. **Convex hull alignment**: The convex hull area should be close to the bounding box area
3. **Outlier removal**: Filter boxes whose area deviates significantly from the mean

```python
# Check if the contour is square-ish
aspect_ratio = float(w) / h
if 0.8 < aspect_ratio < 1.2:
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    rect_area = w * h
    
    # Convex hull should match bounding box for rectangles
    if np.abs(hull_area - rect_area) < 0.15 * rect_area:
        checkboxes.append(bbox)
```

### Step 4: Classification (Filled vs Unfilled)

To classify whether a checkbox is filled, we simply compute the mean pixel intensity inside each detected box:

```python
def classify_checkboxes(image, checkboxes):
    for (x, y, w, h) in checkboxes:
        roi = image[y:y+h, x:x+w]
        mean_intensity = cv2.mean(roi)[0]
        
        if mean_intensity < 85:  # Dark = unfilled
            unfilled_checkboxes.append(bbox)
        else:  # Bright = filled (has marks)
            filled_checkboxes.append(bbox)
```

### Results

![[Pasted image 20251207133935.png]]
*OpenCV detection results: Green = unfilled, Red = filled*

On the validation set, OpenCV achieved:
- **38.6% Recall@0.3**: Misses over 60% of checkboxes
- **67.3% Precision@0.3**: When it detects a checkbox, it's usually correct
- **40.8% mAP@50**: Moderate localization quality
- **Severe under-detection**: Only 101 predictions vs. 176 ground truth checkboxes

The evaluation reveals OpenCV's fundamental limitation: while it achieves high precision at strict thresholds (40.3% P@75, second only to Gemini 3.0 Pro), its very low recall makes it unsuitable for production use cases requiring comprehensive detection.

**Pros:**
- No training data required
- Fast inference (~8ms per image on CPU)
- Interpretable decisions
- High precision when detections are made

**Cons:**
- **Requires extensive manual parameter tuning**: Every threshold, filter parameter, and heuristic must be carefully adjusted for each document template. The `blockSize=11`, `C=2`, aspect ratio thresholds (`0.8 < aspect_ratio < 1.2`), convex hull tolerance (`0.15 * rect_area`), and intensity threshold (`85`) all need manual calibration.
- **Poor generalization**: When document layouts change, fonts differ, or scanning conditions vary, the entire pipeline often breaks and requires re-tuning. A solution that works for one form template may completely fail on another.
- **Very low recall**: Misses over 60% of checkboxes, making it unsuitable for production use cases requiring high recall
- **Fails on edge cases**: Checkboxes near text, partially occluded boxes, or boxes with unusual styling often get missed or misclassified

## Approach 2: YOLOv11 (Deep Learning)

The deep learning approach treats checkbox detection as an object detection problem, using YOLOv11, the latest iteration in the YOLO (You Only Look Once) family.

For a comprehensive overview of object detection architectures including YOLO, see my post on [Object Detection Architectures](/blog/a-review-of-object-detection-architectures).

### Why YOLOv11?

![[yolo_arch.webp]]

I chose YOLOv11 from Ultralytics for several reasons:

- **Latest architecture**: YOLOv11 builds on the success of YOLOv8 with improved accuracy and efficiency. According to the [Ultralytics documentation](https://docs.ultralytics.com/models/yolo11/), it offers better performance across all model sizes (nano, small, medium, large, extra-large).
- **Easy to use**: The Ultralytics Python API is remarkably simple—training a custom detector requires just a few lines of code. No need to dive into low-level implementation details.
- **Transfer learning**: Pretrained weights on COCO dataset provide a strong starting point. The model already understands object detection; we just need to fine-tune it for checkboxes.
- **Fast inference**: Real-time performance on modern GPUs (~12ms per image)
- **Multiple model sizes**: Choose from `yolo11n.pt` (nano) to `yolo11x.pt` (extra-large) depending on your speed/accuracy tradeoff. I used `yolo11m.pt` (medium) for a good balance.

The key advantage: **no manual parameter tuning**. Instead of tweaking thresholds and heuristics, you provide labeled examples and let the training process learn the optimal feature representations.
![[models.png]]
### Training Data

One of the most remarkable aspects of this approach is how little data it requires. I annotated just **5 documents** similar to the test image, with bounding boxes for two classes:
- `empty_checkbox`
- `filled_checkbox`


This minimal dataset demonstrates the power of transfer learning: the pretrained YOLOv11 model already knows how to detect objects; we're just teaching it to recognize checkboxes specifically. With more diverse training data (different document layouts, fonts, scanning conditions), the model would perform even better, but even with 5 images, we achieve impressive results.
### Training

Training is remarkably simple with Ultralytics:

```python
from ultralytics import YOLO

model = YOLO("yolo11m.pt")  # Load pretrained model

results = model.train(
    data="data.yaml", 
    epochs=100, 
    imgsz=640, 
    device=[0, 1, 2, 3],  # Multi-GPU
    conf=0.5
)
```

The `data.yaml` file defines the dataset structure:

```yaml
path: .
train: checkboxes/train/images
val: checkboxes/val/images

names:
    0: empty_checkbox
    1: filled_checkbox
```

### Training Results
![[content/assets/checkbox_yolo_results.png]]
*Training curves showing rapid convergence*

The model quickly learned to fit the training data, and the validation loss closely tracked training loss—indicating good generalization despite the tiny dataset. This is a testament to both the power of transfer learning and YOLOv11's architecture: we didn't need to worry about low-level primitives like threshold values or geometric heuristics. We simply provided labeled samples and let the training process do its magic.

### Inference Results

![[content/assets/checkbox_yolo_predictions.png]]
*YOLO predictions on an unseen test image*

On the validation set, YOLOv11 achieved:
- **82.4% Recall@0.3**: Finds most checkboxes
- **71.8% Precision@0.3**: Some false positives (202 predictions vs. 176 ground truth)
- **68.1% mAP@50**: Good localization quality
- **Consistent performance**: F1@25 = F1@35 = F1@50 = 76.7%, indicating well-calibrated bounding boxes

The model shows remarkably consistent performance across IoU thresholds, indicating well-calibrated bounding boxes. However, it generates more false positives than Gemini 3.0 Pro and struggles on some images (e.g., val2.jpg: only 26 predictions vs. 52 ground truth), suggesting it may need more diverse training data.

Inference is blazing fast: **~12ms per image** on a GTX 1080 Ti.

**Pros:**
- **Excellent generalization**: Handles variations in layout, fonts, scanning conditions, and document styles without retuning
- **No manual parameter tuning**: Provide labeled data and train—no threshold tweaking or heuristic engineering required
- **Robust to edge cases**: Handles checkboxes near text, unusual styling, and partial occlusions better than rule-based approaches
- **Joint detection + classification**: Single model performs both tasks end-to-end
- **Data-efficient**: Achieves good results with minimal training data thanks to transfer learning
- **Fast inference**: Real-time performance suitable for production pipelines

**Cons:**
- Requires labeled training data (though minimal—just 5 images)
- Needs GPU for training
- Black-box decisions
- Generates more false positives than Gemini 3.0 Pro

## Approach 3: Gemini Vision Model

The third approach leverages Google's Gemini vision API for zero-shot object detection. Instead of training a custom model or engineering heuristics, we can directly ask a state-of-the-art foundation model to detect and classify checkboxes using its built-in object detection capabilities.

According to the [Gemini API documentation](https://ai.google.dev/gemini-api/docs/image-understanding), Gemini models are multimodal from the ground up and support object detection and segmentation tasks without requiring specialized ML models. Gemini 2.0 and newer models are specifically trained for enhanced object detection accuracy.

### Implementation

Using the Gemini API is straightforward—you pass an image and a prompt describing what you want to detect:

```python
from google import genai
from google.genai import types

# Read image
with open('document.jpg', 'rb') as f:
    image_bytes = f.read()

client = genai.Client()

# Prompt for checkbox detection
prompt = """
Detect all checkboxes in this document image. For each checkbox, return:
1. A bounding box (x1, y1, x2, y2) in normalized coordinates (0-1000)
2. Classification: 'filled' or 'unfilled'
3. Confidence score

Return the results as JSON with this structure:
{
  "checkboxes": [
    {
      "box": [x1, y1, x2, y2],
      "label": "filled" or "unfilled",
      "confidence": 0.0-1.0
    }
  ]
}
"""

response = client.models.generate_content(
    model='gemini-2.0-flash',
    contents=[
        types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'),
        prompt
    ]
)

# Parse JSON response
import json
results = json.loads(response.text)
```

### Advantages

**Zero training required**: No need to collect or annotate training data. The model already understands what checkboxes are.

**No infrastructure**: No GPU needed, no model deployment, no Docker containers. Just API calls.

**Flexible prompting**: You can adjust the prompt to handle edge cases, specify detection criteria, or request additional information (e.g., checkbox labels, grouping).

**Handles diverse layouts**: Foundation models are trained on vast datasets, so they generalize well to different document styles, fonts, and layouts without retraining.

### Limitations

**API latency**: Network round-trip adds significant latency (~500-2000ms depending on image size and API load). This is much slower than local inference.

**Cost**: API calls incur per-request costs. For high-volume processing, this can become expensive compared to running your own model.

**Less control**: You can't fine-tune the model for your specific use case. You're limited to prompt engineering.

**Dependency on external service**: Requires internet connectivity and depends on Google's API availability.

### Results

On the validation set, Gemini 3.0 Pro achieved:
- **99.4% Recall@0.3** with **100% Precision@0.3**: Finds almost all checkboxes with zero false positives
- **94.4% mAP@50**: Excellent localization at the standard threshold
- **35.0% mAP@50-95**: Strongest overall performance across all IoU thresholds

This represents a significant leap from Gemini 2.5 Pro, which achieved 86.9% recall and 57.0% mAP@50. The improvement demonstrates rapid progress in vision LLM capabilities, with Gemini 3.0 Pro achieving near-perfect detection with zero training data and zero deployment overhead.

**Pros:**
- **Zero training data**: Works out of the box with no labeled examples
- **No infrastructure**: No GPU, no deployment, just API calls
- **Excellent generalization**: Handles diverse document layouts and styles
- **Easy to iterate**: Adjust prompts to refine results without retraining

**Cons:**
- **API latency**: Much slower than local inference (~800ms vs ~12ms)
- **Ongoing costs**: Per-request pricing can add up for high-volume use
- **Less control**: Can't fine-tune for specific edge cases
- **External dependency**: Requires internet and API availability

## Evaluation Metrics

When evaluating object detection models, especially for document understanding tasks like checkbox detection, choosing the right metrics is crucial. Different metrics reveal different aspects of model performance: some emphasize detection completeness (finding all checkboxes), while others focus on localization precision (drawing accurate bounding boxes).

### Metrics Overview

**Recall@0.3 and Precision@0.3**: These metrics answer the fundamental question: "Does the model find the checkboxes?" At IoU=0.3, we're primarily evaluating detection capability rather than precise localization. High recall means the model finds most checkboxes; high precision means it doesn't hallucinate boxes that don't exist.

**mAP@0.50 (VOC-style)**: Mean Average Precision at IoU threshold 0.50, following the PASCAL VOC standard. This is the most common metric in object detection literature and represents a reasonable balance between detection and localization.

**AP@0.75**: Average Precision at a strict IoU threshold of 0.75. This metric evaluates tight localization quality, requiring very precise bounding box placement.

**mAP@0.50-0.95 (COCO AP)**: Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95 (in steps of 0.05), following the COCO dataset standard. This is the gold standard metric for object detection, providing a comprehensive view of model performance across the entire spectrum of localization precision.

### Detailed Results

| Method | F1@25 | F1@35 | F1@50 | F1@75 | P@50 | R@50 | P@75 | R@75 |
|--------|-------|-------|-------|-------|------|------|------|------|
| **Gemini 2.5 Pro** | 0.915 | 0.841 | 0.670 | 0.051 | 0.670 | 0.670 | 0.051 | 0.051 |
| **Gemini 3.0 Pro** | **0.997** | **0.997** | **0.980** | **0.307** | **0.983** | **0.977** | **0.308** | **0.307** |
| **YOLOv11** | 0.767 | 0.767 | 0.767 | 0.209 | 0.731 | 0.818 | 0.203 | 0.216 |
| **OpenCV** | 0.570 | 0.491 | 0.407 | 0.257 | 0.592 | 0.330 | 0.403 | 0.193 |

### Key Findings

**1. Gemini 3.0 Pro Dominates Across All Metrics**

Gemini 3.0 Pro achieves near-perfect performance:
- **99.4% Recall@0.3** with **100% Precision@0.3**: Finds almost all checkboxes with zero false positives
- **94.4% mAP@50**: Excellent localization at the standard threshold
- **35.0% mAP@50-95**: Strongest overall performance, nearly 50% better than the next best method

**2. The Localization Challenge**

All methods show a sharp drop-off from lenient to strict IoU thresholds:
- **Gemini 3.0 Pro**: F1 drops from 99.7% (IoU=0.25) to 30.7% (IoU=0.75)
- **YOLOv11**: F1 drops from 76.7% (IoU=0.25) to 20.9% (IoU=0.75)
- **OpenCV**: Actually performs relatively better at strict thresholds (25.7% F1@75) despite poor detection

This pattern reveals a fundamental challenge: **finding checkboxes is easier than precisely localizing them**. The ground truth annotations include the full checkbox border, while models (especially vision LLMs) tend to draw tighter boxes around the checkbox content.

**3. YOLOv11: Consistent but Limited**

YOLOv11 shows remarkably consistent performance across IoU thresholds (F1@25 = F1@35 = F1@50 = 76.7%), indicating well-calibrated bounding boxes. However, it generates more false positives (202 predictions vs. 176 ground truth) and has lower recall than Gemini 3.0 Pro (82.4% vs. 99.4% at IoU=0.3).

**4. OpenCV: Precision Over Recall**

OpenCV's performance profile is unique:
- **High precision at strict thresholds** (40.3% P@75, second only to Gemini 3.0 Pro)
- **Very low recall** (38.6% R@0.3, 33.0% R@50): Misses most checkboxes
- **Severe under-detection** (101 predictions vs. 176 ground truth)

This indicates that OpenCV's heuristic-based approach is conservative—when it detects a checkbox, it's usually correct, but it misses many checkboxes entirely. This makes it unsuitable for production use cases requiring high recall.

## Comparison

| Aspect                     | OpenCV    | YOLOv11          | Gemini 3.0 Pro   |
| -------------------------- | --------- | ---------------- | ---------------- |
| **Training data required** | None      | Yes (but small)  | None             |
| **Generalization**         | Poor      | Good             | Excellent        |
| **Inference speed**        | Fast      | Fast             | Slow (API)       |
| **Parameter tuning**       | Extensive | Minimal          | None (prompting) |
| **Interpretability**       | High      | Low              | Low              |
| **Edge case handling**     | Poor      | Better           | Good             |
| **Hardware requirements**  | CPU only  | GPU for training | None (API)       |
| **Deployment complexity**  | Low       | Medium           | Very Low         |
| **Ongoing costs**          | None      | None             | Per-request      |
| **Recall@0.3**            | 38.6%     | 82.4%            | **99.4%**        |
| **Precision@0.3**         | 67.3%     | 71.8%            | **100%**         |
| **mAP@50**                 | 40.8%     | 68.1%            | **94.4%**        |
## Conclusions

This comprehensive evaluation reveals that **Gemini 3.0 Pro represents a breakthrough in zero-shot checkbox detection**, achieving near-perfect recall and precision while maintaining strong localization quality. The dramatic improvement over Gemini 2.5 Pro suggests rapid progress in vision LLM capabilities.

All three approaches successfully detected checkboxes in scanned documents, but with dramatically different development experiences and tradeoffs:

**The OpenCV approach** works well for standardized forms but comes with significant maintenance overhead: every new document template requires extensive parameter tuning. More critically, our evaluation shows it misses over 60% of checkboxes (38.6% recall), making it unsuitable for production use cases requiring high recall.

**The YOLOv11 approach**, despite being trained on just 5 images, generalized remarkably well and handled edge cases more gracefully. It achieves 82.4% recall and 68.1% mAP@50, demonstrating the power of modern deep learning for computer vision tasks. However, it generates more false positives than Gemini 3.0 Pro and requires labeled training data.

**The Gemini 3.0 Pro approach** offers the fastest path to a working solution with zero training data and zero infrastructure. It achieves the best performance across all metrics (99.4% recall, 100% precision at IoU=0.3, 94.4% mAP@50), making it ideal for prototyping and production use cases where accuracy is paramount.

**Recommendations:**
- **For maximum accuracy**: Use **Gemini 3.0 Pro**—best across all metrics, zero training required
- **For cost-sensitive applications**: Use **YOLOv11**—good performance (68.1% mAP@50), no per-request API costs
- **For real-time processing**: Use **YOLOv11**—faster inference than API calls (~12ms vs ~800ms)
- **For interpretability**: Use **OpenCV**—but expect lower recall (38.6%)
- **For zero-shot scenarios**: Use **Gemini 3.0 Pro**—no training data needed

The choice ultimately depends on your specific constraints: volume, latency requirements, budget, and infrastructure capabilities. However, the evaluation clearly shows that Gemini 3.0 Pro sets a new standard for zero-shot checkbox detection, achieving performance that rivals or exceeds fine-tuned models.

### Future Improvements

If building this for production, I would:

1. **Expand the training set** with more diverse documents
2. **Normalize image sizes** to preserve aspect ratios
3. **Add data augmentation**: noise, lighting variations, random artifacts
4. **Implement confidence calibration** for better threshold selection
5. **Add post-processing heuristics** to catch obvious false positives

## Code

Both implementations are available on GitHub:


## Related Posts

- [A Review of Object Detection Architectures](/blog/a-review-of-object-detection-architectures) - Deep dive into YOLO and other detection architectures
- [cv2](/blog/cv2) - OpenCV reference and tips