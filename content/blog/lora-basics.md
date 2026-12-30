---
revised: true
tag: Large Language Models, Machine Learning Engineering
aliases:
publish: true
slug: lora-basics
title: A deep dive into LoRA and QLoRA
description: LoRA has been the standard strategy for fine tuning foundation models for several years now. In this post I dive into the fundamentals as well as the practical considerations of fine tuning using LoRA.
topic: ml-engineering
subtopics:
  - fine-tuning
type: concept-overview
priority: core
date: 2026-12-30
image: /thumbnails/fine-tuning.png
---
## Introduction

[Fine-tuning](/blog/fine-tuning-2027) a large model the obvious way means updating billions of numbers, which takes far more memory than running it. LoRA gets most of the benefit by training well under 1% as many. This post covers how it works, why it works, what QLoRA adds, and the settings that matter in practice.

> **LoRA (Low-Rank Adaptation)** freezes the pretrained weights and learns a small correction to them, stored as the product of two thin matrices.

I use Llama 3.1 8B as the running example, because its architecture is simple and well known.

## The basics

### A refresher: the matrices inside attention

A transformer represents each token as a vector $x$. In Llama 3.1 8B, that vector has 4,096 numbers. The attention layer multiplies it by three learned matrices to get three new vectors:

![The query, key and value projections](/assets/lora-qkv.png)

- The **query** $q = W_Q x$ describes what this token is looking for.
- The **key** $k = W_K x$ describes what this token contains.
- The **value** $v = W_V x$ is the information it passes on.

Comparing one token's query with every key gives a score for each token. Softmax turns the scores into weights that sum to 1, and those weights decide how much of each value to mix in:

![Attention weights mixing the values](/assets/lora-attention.png)
*Illustrative numbers. When processing "sat", this model looks mostly at "cat".*

A fourth matrix, $W_O$, projects the result back. Real models do this with many heads in parallel, but the heads are just slices of these same four matrices.

After attention comes a feed-forward block, or MLP, which in Llama has three more matrices. It gets less attention in explanations, but it holds most of the weights:

![Parameters in each matrix of one layer](/assets/lora-layer-params.png)
*$W_K$ and $W_V$ are smaller because Llama shares keys and values between groups of heads.*

That is 218 million parameters per layer, and there are 32 layers. With the embeddings and output layer, the total is 8 billion.

### Full fine-tuning nudges every weight

Fine-tuning starts from the pretrained weights and moves them a little. For each matrix, we can write the result as the original plus a change:

$$W' = W + \Delta W$$

In full fine-tuning, $\Delta W$ is as big as $W$. For $W_Q$ alone, that is $4096 \times 4096$, or 16.8 million numbers to learn.

The weights are only part of the cost. Training also stores a gradient for every trainable number, and the Adam optimizer keeps two running averages for each. Even with everything in 16-bit, that adds up to four times the memory of the model itself.

### LoRA learns the nudge as two thin matrices

LoRA never builds the full $\Delta W$ during training. It learns two thin matrices, and their product is the change:

$$W' = W + \frac{\alpha}{r} B A$$

![Full fine-tuning compared with LoRA](/assets/lora-full-vs-lora.png)

For $W_Q$ with $r = 8$:

- $A$ is $8 \times 4096$. It compresses the input to 8 numbers.
- $B$ is $4096 \times 8$. It expands those 8 numbers back to full size.
- Together they hold 65,536 numbers instead of 16.8 million, **256 times fewer**.

$W$ stays frozen, so it needs no gradients and no optimizer state.

### What the rank means

The number $r$ is the **rank**. It limits how many independent directions the change can have. A tiny example with $r = 1$ makes this concrete:

![A rank-1 matrix as the product of a column and a row](/assets/lora-rank1.png)

Seven numbers fill a 12-number matrix, but not freely: every row is a multiple of the same pattern. Rank 2 allows a mix of two patterns, rank 8 a mix of eight, and so on.

**Rule of thumb:** start with $r = 16$. Values from 8 to 64 cover most projects. Go higher if you have a lot of data and the training loss stops improving too early.

### Inside a LoRA layer

![The path of the input through a LoRA layer](/assets/lora-forward.png)

The input goes through the frozen matrix and the small side path, and the results are added. Two details matter:

- **Initialization.** $A$ starts with small random values and $B$ starts at zero. Their product is therefore zero, so training begins from exactly the pretrained model. They can't *both* be zero, because then neither would receive a gradient and nothing would ever learn.
- **Scaling.** The factor $\alpha / r$ controls the strength of the correction. Dividing by $r$ means you can change the rank without having to find a new learning rate. Setting $\alpha = r$ or $\alpha = 2r$ is common. Pick one and tune the learning rate instead, since they do similar jobs.

The whole idea fits in a few lines of PyTorch:

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base.requires_grad_(False)  # frozen
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (self.dropout(x) @ self.A.T @ self.B.T)
```

## Why does it work?

Limiting the change to rank 8 or 16 sounds drastic. Aren't we giving up too much?

**The model keeps everything it knew.** Only the *change* is low-rank. $W$ is still there at full rank. LoRA doesn't need to teach the model language, just steer abilities it already has.

**Fine-tuning needs surprisingly few degrees of freedom.** [Aghajanyan et al. (2020)](https://arxiv.org/abs/2012.13255) tuned RoBERTa on a paraphrase task by training only 200 numbers, randomly projected into the full model, and reached 90% of the performance of full fine-tuning. This result helped motivate LoRA.

**The corrections add up.** Each matrix gets its own correction, across all the layers. With rank 16 on every linear layer, that is still 42 million trainable numbers.

### Is the real update actually low-rank?

It is often said that LoRA works because fine-tuning updates *are* low-rank. I wanted to check, so I took a small model, SmolLM2-135M, and subtracted its weights from those of its instruction-tuned version. That gives the real $\Delta W$. Then I measured how much of it the best low-rank approximation can capture:

![Share of a real fine-tuning update captured at each rank](/assets/lora-real-spectrum.png)
*Average over the 30 $W_Q$ matrices. "Captured" means the share of the squared size of the update.*

The answer is "only partly". Rank 8 captures 18% of the update, against 5% for random noise, so there is clear structure. But even rank 64 captures only 59%. [Biderman et al. (2024)](https://arxiv.org/abs/2405.09673) found something similar in larger models: full fine-tuning learns changes with a much higher rank than typical LoRA settings.

So LoRA isn't a compressed copy of what full fine-tuning would have learned. It finds **a different solution**, one that is low-rank and often just as good. One small model is not proof, but it is a useful warning against the simple version of the story.

### When it falls short

[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (2025) compared the two carefully and found that LoRA matches full fine-tuning on small and medium instruction and reasoning datasets, as well as in reinforcement learning. It falls behind when the dataset holds more information than the adapter can store, for example when continuing pretraining on billions of tokens.

There is an upside to the limits. LoRA tends to **forget less** of what the base model could do, which is the other main finding of Biderman et al.

## What you save

### Parameters

![Trainable share of the model at each rank](/assets/lora-params-vs-rank.png)

| Setup for Llama 3.1 8B | Trainable parameters | Share |
| --- | --- | --- |
| Full fine-tuning | 8.03 billion | 100% |
| LoRA, $r = 16$, all linear layers | 41.9 million | 0.52% |
| LoRA, $r = 8$, all linear layers | 21.0 million | 0.26% |
| LoRA, $r = 8$, only $W_Q$ and $W_V$ | 3.4 million | 0.04% |

The share is larger for small models, because the thin matrices shrink more slowly than the big ones. For SmolLM2-135M, rank 16 is 3.5%.

### Data

It is tempting to assume that fewer parameters need less data. That isn't quite right. LoRA Without Regret found that LoRA learns about as much **per example** as full fine-tuning, not more.

What changes is the risk. With a small dataset, LoRA has less room to overfit and to damage the base model, so it is the safer choice. As a rough guide, a few hundred to a few thousand *good* examples are often enough to teach a format, a style, or a narrow task. Quality matters more than quantity.

### Compute

Training is faster, but not hundreds of times faster. The data still has to pass through the whole model in both directions. LoRA skips computing the gradients of the big matrices, which brings each step to roughly two thirds of the operations of full fine-tuning. **The big win is memory, not speed.**

## QLoRA: shrink the frozen part too

With LoRA, almost all the remaining memory is the frozen base model. Since we never update it, we can store it less precisely. That is [QLoRA](https://arxiv.org/abs/2305.14314):

- The **frozen weights** are stored in 4 bits instead of 16.
- The **LoRA matrices** stay in 16 or 32 bits, because small training updates would be lost in 4 bits.
- During each step, each layer's weights are converted back to 16 bits just in time, used, and thrown away.

![Memory needed for full fine-tuning, LoRA and QLoRA](/assets/lora-memory.png)
*My estimate. Full fine-tuning is counted entirely in 16-bit, and the LoRA matrices in 32-bit. Activations come on top and grow with batch size and sequence length.*

This is what makes it possible to tune an 8B model on a consumer GPU. In the paper, the authors tuned a 65B model on a single 48 GB GPU.

### How do you fit a weight in 4 bits?

Four bits allow only 16 different values. Weights follow a bell curve, with most of them close to zero, so evenly spaced values waste precision on the rare large ones. QLoRA uses **NF4**, which places more of its 16 values near the center:

![Evenly spaced 4-bit levels compared with NF4](/assets/lora-nf4.png)
*Real weights from one $W_Q$ matrix of SmolLM2-135M. NF4 lowers the typical rounding error by about 14% here.*

Weights are scaled in blocks of 64, and each block stores its own scale. **Double quantization** compresses those scales as well, which saves about 0.4 bits per weight.

**The cost:** the constant conversion makes QLoRA slower per step than LoRA, and the rounding adds a little noise. If LoRA fits in your memory, use LoRA. If not, use QLoRA.

## Using it in practice

### Which layers should get LoRA?

Any linear layer can. The original paper adapted only the attention matrices, and often just $W_Q$ and $W_V$, for simplicity. Many tutorials still copy that.

Later work points the other way. The QLoRA paper needed LoRA on **all linear layers** to match full fine-tuning. LoRA Without Regret found that attention-only LoRA does clearly worse, even with the same number of trainable parameters, and that the MLP layers matter most. That makes sense, since the MLP holds about 80% of each layer's weights.

**Use all linear layers by default.** The embeddings and the output layer are normally left alone, unless you add new tokens.

LoRA isn't limited to LLMs either. It works for vision transformers, and it is the standard way to teach image generators a new style or character.

### Dropout

Dropout randomly zeroes some of the values during training, so the model can't rely too much on any one of them. In LoRA it applies only to the input of the small path. The frozen path always sees the full input.

There is a neat detail here. If you zero 25% of the values, the total signal drops by about 25%, and the next layer would see weaker inputs in training than in real use. To compensate, the values that **survive** are scaled up by $1 / (1 - p)$:

![Dropout with the surviving values scaled up](/assets/lora-dropout.png)
*In this example the total is restored exactly. In general, it holds on average.*

At inference, dropout is switched off and no scaling is needed.

Typical values are 0 to 0.1. Use around 0.05 to 0.1 with little data, and 0 with plenty.

### Merge it, or keep it separate

After training, you have a choice:

![Merging the adapter or keeping it separate](/assets/lora-merge.png)

- **Merge.** Compute $\frac{\alpha}{r} BA$ once and add it to $W$. The result has the same shape and size as the original model, with **no slowdown at all**.
- **Keep it separate.** The adapter is a small file, about 84 MB for our example in 16-bit. One server can hold a single base model and serve many adapters, one per task or customer. Tools such as vLLM support this.

With QLoRA, be careful when merging. Load the original model in 16-bit, merge the adapter into that, and then quantize the result if you need to. Merging straight into 4-bit weights adds another round of rounding errors. Either way, evaluate the final model, since it isn't exactly the one you trained.

### Do the libraries support it?

You rarely write LoRA yourself. PyTorch has no built-in LoRA layer, but Hugging Face's **PEFT** library adds it to almost any PyTorch model. It doesn't need special code for each architecture: it looks for the linear layers and swaps each one for a wrapper like the class above.

QLoRA is the same thing on top of a model loaded in 4 bits, which the **bitsandbytes** library handles:

```python
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# Leave out quantization_config and the prepare step for plain LoRA
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-4B",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
)
model = prepare_model_for_kbit_training(model)

model = get_peft_model(model, LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
))
model.print_trainable_parameters()
```

From there you train as usual. **TRL** provides ready-made trainers for supervised fine-tuning, DPO, and GRPO, and **Unsloth** offers versions optimized for a single GPU. On the TensorFlow side, Keras has LoRA built into its main layers through `enable_lora()`, but most of the LLM ecosystem is in PyTorch.

### Settings to start with

| Setting | Start with | Notes |
| --- | --- | --- |
| Rank $r$ | 16 | Raise it for large datasets |
| $\alpha$ | Same as $r$ | Leave it fixed |
| Target layers | All linear | Not just attention |
| Learning rate | 1e-4 to 2e-4 | About 10 times what you would use for full fine-tuning |
| Dropout | 0.05 | 0 with plenty of data |
| Base weights | 16-bit if they fit | Otherwise 4-bit (QLoRA) |

**Tune the learning rate first.** It usually matters more than the rank.

## Why hasn't anything replaced it?

![Timeline of LoRA and related methods](/assets/lora-timeline.png)

LoRA dates from 2021, which is ancient in this field. Dozens of variants claim to beat it, yet it is still the default. I see three reasons:

- **It is simple.** It works on any linear layer, and merges away with no cost at inference.
- **The tools are built around it.** Training libraries, inference servers, and model hubs all support it.
- **The improvements are small or fragile.** A [2026 audit](https://aclanthology.org/2026.aacl-long.291/) retested four popular variants (DoRA, PiSSA, AdaLoRA, and rsLoRA) with several random seeds. Only 2 of 15 claimed improvements held up, and 4 reversed.

Time is usually better spent on your data and evaluation than on choosing a variant.

## Epilogue: other techniques

**Full fine-tuning.** Every weight is updated. It is still the right choice for small models such as BERT, where memory isn't a problem, and for large changes with a lot of data, such as adapting a model to a new language.

**New head and partial unfreezing.** Freeze the model and train only a new output layer, or unfreeze the last few layers as well. This is common in computer vision, where a frozen backbone such as DINO with a small classifier on top is a strong baseline. It suits classification better than text generation.

**DoRA.** It splits each weight matrix into a size and a direction, applies LoRA to the direction, and learns the size separately. In PEFT you turn it on with `use_dora=True`. It is the best-known variant, but it trains more slowly, and the audit above found no reliable gain. Try it only if plain LoRA falls just short.

**rsLoRA.** It divides by $\sqrt{r}$ instead of $r$, so that high ranks aren't scaled down too much. It is a single flag, `use_rslora=True`, and is mainly worth trying at ranks of 64 and above. It makes the correction stronger, so check your learning rate again.

**Prompt and prefix tuning.** The model stays untouched, and you learn a few artificial "tokens" that are placed before the input. The result is tiny, but usually weaker than LoRA, and it is less common today.

DPO and GRPO are sometimes listed next to these, but they answer a different question. They define *what the model learns from*, while LoRA defines *which weights change*. You can combine them, and people often do.

## Key takeaways

- LoRA freezes the model and learns a small correction, $BA$, for each matrix.
- It trains around 0.5% of the parameters, and the main saving is memory.
- QLoRA also stores the frozen weights in 4 bits. Use it when LoRA doesn't fit.
- Apply it to all linear layers, start with rank 16, and tune the learning rate first.
- Merge the adapter when you are done, and the model runs at its original speed.
