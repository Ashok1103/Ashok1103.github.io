---
title: "Implementing LoRA from Scratch: What Holds Up, What Breaks, and Two Hugging Face Bugs I Didn't Expect"
date: 2026-12-21 03:42:00 -0500
categories: [Machine Learning]
tags: [pytorch, lora, qlora, huggingface, quantization, fine-tuning]
---

A few weeks ago I set out to answer a narrow question: if I implement LoRA
(Hu et al., 2021) myself, without PEFT's layer, does it actually hold up
against full fine-tuning, and does it hold up the way the paper says it
should? I ran it on Qwen2.5-0.5B for citation intent classification
(SciCite, 3 classes), on a single RTX 4070 with 8GB of VRAM.

Short answer: yes, with one caveat worth a whole paper of its own (more
below), and getting there surfaced two bugs in how Hugging Face's
`transformers` and `bitsandbytes` interact with a hand-rolled adapter
that I think are worth writing up on their own.

## The headline numbers

Full fine-tuning, LoRA, and QLoRA, 3 seeds each (42, 123, 2024), same
data, same epochs:

| Method | Val accuracy | Macro F1 | Trainable params | Peak VRAM | Train time |
|---|---|---|---|---|---|
| Full fine-tuning | 84.61% ± 0.39% | 0.8194 ± 0.0022 | 494,035,456 | 6.26 ± 0.27 GB | 410.6 ± 0.7 s |
| LoRA (r=8, Wq+Wv) | 84.54% ± 0.13% | 0.8190 ± 0.0025 | 543,360 | 3.67 ± 0.27 GB | 261.3 ± 0.5 s |
| QLoRA (r=8, Wq+Wv, NF4) | 84.97% ± 0.45% | 0.8243 ± 0.0054 | 543,360 | 3.14 ± 0.27 GB | 277.5 ± 0.8 s |

All three are statistically indistinguishable on accuracy and macro F1.
LoRA and QLoRA get there with 909x fewer trainable parameters than full
fine-tuning. QLoRA's mean looks slightly ahead, but its own seed spread
is the widest of the three, so I'm reporting that as noise, not a win.

And the serving side, four variants benchmarked with plain PyTorch timing
on the same GPU (no vLLM, this is classification, a single forward pass,
not generation):

| Variant | Latency, bs=1 (ms) | Throughput, bs=32 (samples/sec) | Peak VRAM |
|---|---|---|---|
| Full fine-tuning | 30.53 ± 1.13 | 195.4 ± 0.5 | 1.21 GB |
| LoRA, merged | 29.84 ± 1.34 | 195.1 ± 0.6 | 1.22 GB |
| LoRA, unmerged | 36.98 ± 0.91 | 192.0 ± 0.6 | 1.22 GB |
| QLoRA, native 4-bit | 62.41 ± 6.04 | 184.5 ± 0.8 | 0.68 GB |

## The finding the paper doesn't test

The LoRA paper's own ablation (Table 5) only asks which *attention*
matrices to adapt, Wq alone, Wv alone, or combinations. It never asks
whether adapting the MLP (feedforward) layers helps. So I ran that
comparison myself, same rank (r=8) throughout:

| Target modules | Trainable params | Val accuracy | Macro F1 |
|---|---|---|---|
| Attention only (Wq, Wv) | 543,360 | 84.61% | 0.8198 |
| Attention + MLP | 3,861,120 | 85.59% | 0.8356 |

A 0.98 point accuracy gain and a 0.0158 macro F1 gain, both well outside
any noise band I saw anywhere else in this project. For context, my
entire rank sweep (r = 4, 8, 16, 64, attention only) only spanned 0.32
accuracy points. Adding LoRA to the MLP projections at r=8 beat every
rank I tried on attention alone, including r=64. That's the strongest
single result in the whole project, and it's not something the original
paper claims, I extended their question rather than reproducing it.

## The serving tradeoff: merging is free, quantization isn't

Three things came out of the serving benchmark that I think are the most
transferable part of this project, because they're not really about LoRA
specifically, they're about what "adapter" actually costs at inference
time.

**Merged LoRA is architecturally identical to a fine-tuned model at
inference.** `W' = W + BA` scaled by alpha/r, computed once ahead of
time, means the merged model's forward pass has nothing LoRA-shaped left
in it. The numbers back this up almost exactly: 29.84ms vs 30.53ms
latency, both well within noise of each other. This is the cleanest
confirmation I got of the paper's "no additional inference latency after
merging" claim, and it's the kind of thing that's easy to state
abstractly and genuinely satisfying to watch hold up in a timing loop.

**Unmerged LoRA costs real latency, but mostly at low batch size.**
Keeping the adapter as separate A/B matmuls costs about 24% more latency
at batch size 1 (36.98ms vs 29.84ms), but the throughput hit at batch 32
is tiny (about 1.5%). The intuition: at batch size 1 the extra matmul is
pure sequential overhead with nothing to hide it. At batch 32 the GPU
already has enough queued work that the small LoRA matmuls mostly overlap
with it. Practical upshot: merge before serving unless you specifically
need to hot-swap adapters, there's real latency sitting on the table
otherwise.

**QLoRA trades speed for memory, and it's a real tradeoff, not a free
win.** 4-bit NF4 quantization cut inference VRAM by 44% (0.68GB vs
1.21-1.22GB), a much bigger relative drop than the training-time VRAM
saving (3.14GB vs 3.67GB), because at inference there's no optimizer
state or gradients to begin with, so the quantized base is a bigger slice
of what's left. The cost: about 2.1x higher latency (62.41ms vs 29.84ms)
and by far the widest variance of any variant (±6.04ms, roughly 5x the
others). That variance is itself informative, it's consistent with
dequantization work that has to happen fresh on every call rather than
amortizing the way a plain matmul does. QLoRA is the right tool when
you're VRAM-constrained at deployment, not when low latency is the
priority and memory isn't the bottleneck.

## Two bugs worth knowing about if you hand-roll an adapter

Everything above came from `LoRALinear`, a from-scratch adapter module I
wrote myself rather than importing PEFT's. That choice is why I ran into
two library-internals bugs that PEFT users never see, because PEFT quietly
handles both of them. I think both are worth walking through because they
say something true about how these libraries are built, not just about my
code.

### Bug 1: `Trainer` refuses to believe your adapter exists

Training LoRA on a 4-bit quantized Qwen2.5-0.5B (QLoRA) threw this the
moment I tried to start training:

```
ValueError: You cannot perform fine-tuning on purely quantized models.
Please attach trainable adapters on top of the quantized model to
correctly perform fine-tuning.
```

My `LoRALinear` adapter's `A` and `B` matrices and the classification
head all had `requires_grad=True`, correctly. The problem wasn't that
adapters weren't attached, it's that `Trainer`'s pre-flight check
(`validate_quantization_for_training` in `trainer_utils.py`) doesn't
actually inspect the model's parameters to check this. It looks for one
specific attribute: `_hf_peft_config_loaded`, which PEFT's
`get_peft_model()` sets automatically. Since I never called that
function, the flag was never set, and the check failed regardless of
whether real trainable parameters existed.

The fix is one line:

```python
model._hf_peft_config_loaded = True
```

This unblocked training, but it created a second, more interesting
problem. Once `Trainer` believes it's looking at a PEFT model, it also
routes checkpoint-saving through PEFT-specific code
(`get_adapter_state_dict`, `active_adapters()`), which expects real PEFT
internal state, a `peft_config` attribute, adapters registered PEFT's own
way, none of which my hand-rolled module creates. That code crashed with
an `UnboundLocalError` that gave no hint it was actually a PEFT-shaped
assumption failing on a non-PEFT model.

The real fix wasn't to fake out PEFT's save path too. It was to recognize
I didn't need `Trainer`'s checkpoint save/reload machinery at all. I only
ever used `load_best_model_at_end` to avoid reporting an overfit last
epoch instead of the best one, so instead I tracked the best epoch's
accuracy directly inside my own MLflow logging callback and picked from
that, no save or reload required. Once I stopped relying on a mechanism
I didn't actually need, the second bug stopped mattering.

The lesson that generalizes: a library's safety check can be a boolean
flag standing in for a much larger assumption. Setting the flag to pass
one check doesn't mean the rest of the library now treats your object the
way it treats the thing the flag was designed to signal.

### Bug 2: autocast was doing work I didn't know I was relying on

The serving benchmark builds each variant fresh and calls the model
directly, no `Trainer` in the loop. The unmerged LoRA variant crashed
immediately:

```
RuntimeError: expected mat1 and mat2 to have the same dtype,
but got: struct c10::BFloat16 != float
```

My `LoRALinear.add_adapter` creates `A` and `B` with `torch.randn(...)`
and `torch.zeros(...)`, which default to fp32. The base model loads in
bf16. Every training run in this project used this exact same code, and
none of them ever hit this error, because `TrainingArguments(bf16=True)`
wraps every forward pass in `torch.autocast`, which silently reconciles
mixed fp32/bf16 operands during a matmul. I'd been relying on that for
weeks without realizing it, because autocast's entire design is to make
this invisible.

Keeping `A`/`B` in fp32 while the base runs in bf16 is actually not a
bug on its own, it's a legitimate mixed-precision pattern (fp32 "master
weights" for more stable optimizer updates). The real issue was that my
serving benchmark called the model outside any autocast context, so the
dtype mismatch that training had always been silently handling suddenly
had nowhere to hide.

The fix was to reproduce the same context at inference that training had
been using all along:

```python
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    model(input_ids=input_ids, attention_mask=attention_mask)
```

This is a good argument for always benchmarking inference the same way
you plan to serve it, and for understanding exactly what your mixed
precision training setup is quietly doing for you, because the moment you
step outside Trainer's wrapper, you're responsible for every piece of
precision handling it used to do for free.

## What's next

QLoRA's memory savings here are real but modest, which makes sense:
Qwen2.5-0.5B is small enough that the frozen base was never the dominant
cost. QLoRA's actual value proposition shows up at 1.5B-3B+ scale, which
I deliberately scoped out of this round. If I pick this back up, that's
where I'd go next.

Code, full results tables, and the paper-claims comparison are on
[GitHub](https://github.com/Ashok1103/LoRA-from-scratch).
