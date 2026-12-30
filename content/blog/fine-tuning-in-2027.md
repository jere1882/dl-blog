---
revised: true
tag: Machine Learning Engineering
aliases:
publish: true
slug: fine-tuning-2027
title: Fine tuning options in 2027
description: "How I decide whether a task needs fine-tuning, and the main strategies to choose from: LoRA, QLoRA, full fine-tuning, SFT, distillation, DPO, and GRPO."
topic: ml-engineering
subtopics:
  - fine-tuning
type: concept-overview
priority: core
date: 2026-12-28
image: /thumbnails/fine-tuning-options.png
---
   ## Introduction

This post discusses (a) my criteria for deciding whether fine-tuning is a good idea for a specific task and (b) modern fine-tuning strategies.

Let's start by defining what "fine-tuning" actually means:

> Fine-tuning means continuing to train a model from pretrained weights instead of from random initialization, at any scale.

The practice became standard in computer vision and now extends to foundation models, including LLMs.

## Should I fine-tune?

I try to exhaust all simpler approaches before resorting to fine-tuning. The options depend on the task and the model being considered.

### Step 0: Define the task

If you haven't already, clearly define the task: input type, output type, and what "good enough" means. Build a small evaluation set of real examples, because every later step depends on it.

### Step 1: Check whether an existing model already handles your task

For large generative models, this step starts with prompting. Foundation models keep getting more capable, and they may do the task well enough from instructions and a few examples in the prompt.

There are several options:

- **API models** (e.g. OpenAI GPT, Anthropic Claude, Google Gemini): there's nothing to host. You call an API and typically pay per token.
- **Open-weight models** (e.g. Alibaba Qwen, Google Gemma, Meta Muse Glimmer): you can host them yourself, which gives you more control over data and deployment. Many are also available through hosted APIs. Check the license, since some restrict commercial use.
- **Task-specific pretrained models** (e.g. a sentiment classifier, object detector, or semantic segmentation model from Hugging Face): these are often smaller, faster, and cheaper to run, but they only work out of the box if their outputs match what you need.

I wrote an Annex at the bottom, that will OFC soon be just obsolete, of the models in each of these three categories that lead today.

Test the most promising candidates on the same eval set. If one meets your quality, cost, latency, and deployment targets, you can stop here.

### Step 2: Find out why it fails

If no candidate is good enough, look at the errors before changing the model. Each cause has a different fix:

| Problem                   | Try first                            |
| ------------------------- | ------------------------------------ |
| Unclear instructions      | Better prompt, few-shot examples     |
| Missing or changing facts | RAG or tools                         |
| Invalid output format     | Structured outputs, validation       |
| Task too complex          | Split it into steps                  |
| Model not capable enough  | A stronger model                     |

These fixes mostly apply to models you can prompt. For classifiers, detectors, and encoders, check your label quality and a simple baseline, then move on to Step 3. Fine-tuning often comes much earlier for these models.

### Step 3: Decide whether to fine-tune

Fine-tuning is a good candidate when the simpler fixes have plateaued, you have good training data, and at least one of these applies:

- You need consistent behavior that prompting can't deliver.
- A smaller model would cut cost or latency at high volume.
- Your domain, labels, or input type differ from what the model was trained on.
- Privacy or hardware limits you to a small model.

It is usually the wrong tool for teaching a model new facts, especially ones that change. Use RAG for that.

> **Retrieval-augmented generation (RAG)** means looking up relevant information and adding it to the prompt before the model answers.
>
> 1. **Retrieve:** search your documents for passages related to the question.
> 2. **Augment:** add those passages to the prompt.
> 3. **Generate:** the model answers using them.
>
> The model's weights never change, so you can update its knowledge by updating the documents. It can also cite its sources. The catch is that if the search misses the right passage, the answer will probably be wrong.
>
> **Rule of thumb:** use RAG to change what the model *knows*, and fine-tuning to change how it *behaves*.

## Fine-tuning strategies

There are two separate choices: which weights to update, and what to train on.

### Which weights do you update?

| Strategy             | What is trained                      | When to use it                          |
| -------------------- | ------------------------------------ | --------------------------------------- |
| **New output head**  | Only a small final layer             | Classifiers, little data                |
| **LoRA**             | Small added weights, original frozen | The usual default for LLMs              |
| **QLoRA**            | LoRA on a 4-bit model                | LoRA doesn't fit in memory              |
| **Full fine-tuning** | All weights                          | Small models, or when LoRA isn't enough |
|                      |                                      |                                         |

> 4-bit QLoRA for supervised adaptation is the default strategy. It can fit 7B-8B models on consumer GPUs (8-12+ GB VRAM)

| Feature               | Add a New Head (Linear Probing)                                       | LoRA (Low-Rank Adaptation)                                                                | Full Fine-Tuning                                                                       |
| --------------------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| **What Changes**      | Only a newly attached output layer; base model is 100% frozen.        | Small, parallel adapter matrices injected into existing layers; base weights stay frozen. | Every single parameter in the entire model is updated.                                 |
| **Compute & VRAM**    | Lowest (runs easily on CPUs or basic GPUs).                           | Low to Moderate (typically trains under 1% of parameters; fits on single consumer GPUs).       | Highest (requires massive multi-GPU clusters to store gradients and optimizer states). |
| **Training Speed**    | Fastest.                                                              | Fast.                                                                                     | Slowest.                                                                               |
| **Storage Footprint** | Tiny (a few kilobytes to megabytes).                                  | Small (10–100 MB per adapter).                                                            | Huge (requires saving a full copy of the multi-gigabyte model).                        |
| **Forgetting Risk**   | Zero (base representations are untouched).                            | Low (base weights remain intact, though high ranks can still overfit).                    | High (risk of overwriting general pre-trained knowledge).                              |
| **Best Use Case**     | Classification, regression, or scoring tasks using existing features. | Instruction tuning, style/format changes, and multi-tenant deployments.                   | Deep domain shifts (e.g., medical/code) or complex reasoning with large datasets.      |

### What do you train on?

| Strategy                                 | Training signal                   | When to use it                                  |
| ---------------------------------------- | --------------------------------- | ----------------------------------------------- |
| **Supervised fine-tuning (SFT)**         | Input-output pairs                | The usual starting point                        |
| **Distillation**                         | Outputs from a stronger model     | You want a smaller, cheaper model               |
| **Preference tuning** (e.g. DPO)         | Pairs of better and worse answers | Quality is easier to compare than to write      |
| **Reinforcement learning** (e.g. GRPO)   | A score or reward                 | Answers can be checked automatically            |

For distillation, check that the stronger model's terms allow it.

For most LLM projects, I would start with SFT using LoRA, and only move to something more complex if the results call for it.

## Did it work?

Compare the fine-tuned model with your best non-fine-tuned baseline, on held-out data that was never used for training. Then ask:

- Is the improvement large enough to matter?
- Did anything else get worse?
- Is it worth the ongoing cost of data, retraining, hosting, and monitoring?

If the answer to any of these is unfavorable, the simpler approach may still be the better choice.

## Can you fine-tune API models? (Dec 2026)

 Sometimes. You upload examples, the provider trains the model, and you call your tuned version through an API. You don't manage GPUs, but you usually can't download the weights.
- **Google Gemini:** yes, through Google Cloud. Supported models include Gemini 3.8 Flash and 2.5 Pro, but Gemini 4 isn't listed yet.
 - **OpenAI GPT:** no longer self-serve. New jobs ended on December 15, 2026. Existing tuned models work until their base models are retired.
 - **Anthropic Claude:** no current model. The only option was Claude 3 Haiku on Amazon Bedrock, which has been retired.
 - **Amazon Nova:** yes, for some models, through Amazon Bedrock.

 Tunable models often trail the newest release, and a provider can retire them. If you need long-term control, fine-tune an open-weight model instead. Some clouds offer this as a managed service too.

## Model Landscape (Jan 2027)

These lists are likely going to be obsolete in 3 to 6 months, but I should be able to get an updated version in websites like:
* https://arena.ai/leaderboard ; https://arena.ai/leaderboard/chat/text => closed weights
* https://mr-september.github.io/artificial-analysis-weights/ => open weights
### Closed weights models

| Tier            | OpenAI | Anthropic | Google (Gemini 4)      |
| --------------- | ------ | --------- | ---------------------- |
| Most capable    | Astra  | Fable     | Carbon                 |
| High capability | Sol    | Opus      | Neon (older Pro)       |
| Balanced        | Terra  | Sonnet    | Hydrogen (older Flash) |
| Cheapest        | Luna   | Haiku     | - (older FlashLite)    |

![[Pasted image 20261228093351.png]]

### Open-weight models: LLMs and VLMs (Dec 2026)

The best open-weight models trail the best closed ones by **roughly 3 to 7 months**. Most come from well-funded companies, not volunteers, and new releases arrive about as fast as closed ones.


**What can you run on which hardware?** This table is about running models (inference), not training them.

| Family                                                        | Runs on a laptop GPU (8 GB)                                                                                                                          | Runs on one large GPU (24 GB)                                                                                                                                                 | Needs a server or several GPUs                                                                                                                                          |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **[Qwen](https://huggingface.co/Qwen)** (Alibaba)             | [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), [4B](https://huggingface.co/Qwen/Qwen3.5-4B)                                               | [Qwen3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.6 35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)  | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [Qwen3.8 2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)                                |
| **[Gemma](https://huggingface.co/google)** (Google)           | [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m-it), [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it)                           | [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it), [26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it), [31B](https://huggingface.co/google/gemma-4-31B-it) | -                                                                                                                                                                       |
| **[Muse](https://huggingface.co/meta-models)** (Meta)         | -                                                                                                                                                    | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)                                                                                               | [Muse Spark Open 816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)                                                                               |
| **[Mistral](https://huggingface.co/mistralai)** (Mistral AI)  | [Ministral 3 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512), [8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | [Ministral 3 14B](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512)                                                                                             | [Mistral Small 4 119B](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603), [Mistral Medium 3.5 128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B) |
| **[DeepSeek](https://huggingface.co/deepseek-ai)** (DeepSeek) | -                                                                                                                                                    | -                                                                                                                                                                             | [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4 Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)                             |
| **[GLM](https://huggingface.co/zai-org)** (Z.ai)              | -                                                                                                                                                    | [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) (30B-A3B, older)                                                                                                | [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)                                                        |
| **[Kimi](https://huggingface.co/moonshotai)** (Moonshot AI)   | -                                                                                                                                                    | -                                                                                                                                                                             | [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3), [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)                                                       |

*Assumes models quantized to 4-bit (compressed to use less memory), which takes roughly 0.6 GB per billion parameters plus some headroom. "35B-A3B" means 35B total parameters, of which 3B are active per token. These are examples, not a full list.*

**Fine-tuning needs more memory.** As a rough guide, QLoRA fits models of about 3-4B on 8 GB and about 14-20B on 24 GB. LoRA on unquantized weights needs more, and full fine-tuning much more.

#### Who builds them, and who pays?
- **Big tech companies:** Alibaba (Qwen), Google (Gemma), Meta (Muse), and Nvidia (Nemotron) pay for them from other businesses. Open models can bring in customers: Alibaba's CEO argues they increase demand for its cloud.
- **AI startups:** DeepSeek, Moonshot (Kimi), Z.ai (GLM), and Mistral rely on investors plus sales of API access and subscriptions. DeepSeek raised \$7.4 billion in June, and its annualized revenue was about \$1 billion by September.
- **Governments, in part:** China's national AI fund reportedly helped lead a \$3.5 billion Moonshot round.

**Why give the weights away?** It brings adoption, developer trust, and pressure on competitors' prices. Many also keep something back: Alibaba's top Qwen4-Max is closed, and Moonshot's K3 license can require large resellers to share revenue.


![[Pasted image 20261228003726.png]]

![[Pasted image 20261228003944.png]]
*Benchmark score vs. total parameters for open-weight models, October 2026.*

![[Pasted image 20261228094826.png]]


Licenses are usually Apache 2.0 or MIT (Use, fine-tune, sell and redistribute as long as you keep the notices -credits-)

### Open-weight models: other tasks

Not every problem needs an LLM. If your task is to classify, search, detect, segment, or transcribe, a specialized model is often faster, cheaper, and easier to fine-tune. Most of the ones below run on a single GPU, and the smaller ones run on a CPU.

They also age more slowly than LLMs. Some of the most downloaded models on Hugging Face are several years old, because they are small, reliable, and well supported.

| Task                                   | Start with                                                                                                                                                   | Consider also                                                                                                                                                 |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Text classification, entity extraction | [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) (English), [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base) (multilingual) | [BERT](https://huggingface.co/google-bert/bert-base-uncased), [mDeBERTa](https://huggingface.co/microsoft/mdeberta-v3-base)                                   |
| Text embeddings (search, RAG)          | [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)                                                                                          | [BGE-M3](https://huggingface.co/BAAI/bge-m3), [all-MiniLM-L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (tiny)                           |
| Reranking search results               | [Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)                                                                                            | [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (tiny)                                                                     |
| Image classification                   | [EfficientNetV2](https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k), [ResNet](https://huggingface.co/timm/resnet50.a1_in1k)                      | [DINOv2](https://huggingface.co/facebook/dinov2-base) or [DINOv3](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) with a new head            |
| Object detection                       | [RF-DETR](https://huggingface.co/Roboflow/rf-detr-base)                                                                                                      | [YOLO26](https://docs.ultralytics.com/models/yolo26/), [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) (from a text prompt)        |
| Segmentation                           | [SAM 3](https://huggingface.co/facebook/sam3) (from a prompt), [RF-DETR Seg](https://huggingface.co/Roboflow/rf-detr-seg-medium) (your own classes)          | [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large), [SegFormer](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) (non-commercial) |
| Image-text matching                    | [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224)                                                                                           | [CLIP](https://huggingface.co/openai/clip-vit-base-patch32)                                                                                                   |
| Speech to text                         | [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)                                                                               | [Parakeet v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)                                                                                             |
| Image generation                       | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)                                                                                  | [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)                                 |
| Time-series forecasting                | [Chronos-2](https://huggingface.co/amazon/chronos-2)                                                                                                         | [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch)                                                                                         |

*A shortlist of widely used models as of December 2026, not a ranking.*

#### Text: encoders, embeddings, and rerankers

**Encoders** read text and turn it into vectors, but don't write any. You add a small output layer and fine-tune on your labels, which makes them a natural fit for tasks such as routing tickets or finding names in documents. BERT is still the most downloaded, but it only reads 512 tokens at a time. ModernBERT is a newer design that is faster and reads up to 8,192.

**Embedding models** give similar texts similar vectors, which is what powers semantic search and the retrieval step in RAG. **Rerankers** are slower but more accurate: they read the query and a candidate document together and score the match. A common setup uses embeddings to find the top 50 or so candidates, then a reranker to pick the best few.

> Models specific for these tasks are often 10 to 200 times smaller than even the small LLMs, since they don't have to write and hold much world knowledge.

#### Vision: backbones, detectors, and segmentation

**Backbones** such as DINOv2 and DINOv3 learned general visual features from huge sets of unlabeled images. You can often freeze them and train only a small head, which works well when you have few labels. For plain image classification, a fine-tuned ResNet or EfficientNet is still a strong and cheap baseline.

| Type               | Model            | Parameters  | Trained on                                                     |
| ------------------ | ---------------- | ----------- | -------------------------------------------------------------- |
| CNN                | ResNet-18/50     | 12M / 26 M  | ImageNet-1k: 1.3M photos, 1000 classes, human labels           |
|                    | EfficientNetV2-S | 22M         | ImageNet-21k: ~14M photos, 21000 classes, human labels         |
| ViT backbones      | Dinov2  S        | 22M         | 142M curated web images, self-supervised                       |
|                    | Dinov2  L        | 300M        | 142M curated web images, self-supervised                       |
|                    | Dinov2 GIANT     | 1.1 B       | 142M curated web images, self-supervised                       |
|                    | Dinov3 S, L, 7B  | up to 6.7 B | 1.7B images from public instagram posts, self-supervised       |
| Built on Backbones | YOLO26 nano      | 2.4M        | COCO: 118K photos, 80 everyday classes, human drawn boxes      |
|                    | SAM 3            | 850M        | ~5.4 B web images from Common Crawl + existing public datasets |

> With vision, parameters tell you less about cost. Image resolution matters just as much. A CNN slides the same few weights over every position, and a ViT splits the image into patches that all attend to each other. Doubling the height and width gives 4 times as many patches, so at least 4 times the compute, with the same parameter count.

**Detectors** draw boxes around objects. RF-DETR and YOLO26 are both fast enough for real time and are meant to be fine-tuned on your own classes. Grounding DINO finds objects from a text description with no training. It is slower, but useful for prototypes and for labeling data.

**Segmentation** marks the exact pixels. SAM 2.1 segments whatever you click on or box. SAM 3 also accepts a short phrase, such as "yellow bus", and finds every match. A popular workflow is to label images with SAM, correct the mistakes, and train a small, fast model on the result.

#### Image and text together

CLIP and SigLIP place images and text in the same vector space, so you can search photos with a sentence or classify images using only the class names. SigLIP 2 is the stronger and more multilingual option, while CLIP has the widest support. If you need answers or descriptions rather than a similarity score, use a VLM from the previous section.

#### Speech, images, and time series

- **Speech:** Whisper is the default and covers about 100 languages. Parakeet is very fast, but only covers 25 European languages.
- **Image generation:** this area moves quickly. LoRA is the standard way to teach these models a style, product, or character, often from a few dozen images.
- **Time series:** Chronos-2 and TimesFM forecast new series without training. Compare them with a simple baseline first, such as repeating last week's values.

#### Check the license

Most models in the table are Apache 2.0 or MIT, but there are important exceptions:

- **YOLO26** is AGPL-3.0. If you use it in a product or hosted service, you may have to open-source your code or buy a commercial license.
- **DINOv3 and SAM 3** use Meta's own licenses. DINOv2 and SAM 2.1 are Apache 2.0.
- **SegFormer** weights from NVIDIA are for research and evaluation only, not commercial use.
- **Sizes can differ within a family.** FLUX.2 klein 4B is Apache 2.0, but the larger FLUX.2 models have a non-commercial license.

