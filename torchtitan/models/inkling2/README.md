# Inkling 2

## Architecture

[Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) and
[Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) are text-only MoE
decoders. Five sliding-window attention layers alternate with one global layer.
They use learned relative position bias and short convolutions instead of RoPE.
Block Attention Residuals mix snapshots from six-layer blocks. Mini visits its
middle 12 layers three times, sharing their weights across passes.
Both layer types use FlexAttention. They share packed-document masks across layers;
relative bias is gathered inside the kernel, and the kernel's log-sum-exp sets the weight
of the per-query attention sink.

| Flavor | Text parameters | Stored layers | Hidden size | Routed experts (selected per token) |
| --- | ---: | ---: | ---: | ---: |
| `2-small` | 593.7B | 48 | 4,608 | 384 (8) |
| `2-mini` | 26.1B | 24 | 2,304 | 128 (8) |

## Supported Parallelisms

| Feature | Status |
| --- | --- |
| FSDP2 | Verified on a debug model, 2 GPUs |
| Expert parallelism (all-to-all) | Verified on a debug model with FSDP2 + EP2, 2 GPUs |
| TP / SP, CP, PP | Not supported (`ValueError`) |

Set the EP degree when building the recipe; it determines the expert weight layout.

## Numerical Parity

**FP32.** On GB200, the full Small and Mini debug decoders with compiled
FlexAttention matched HF eager to FP32 rounding: roughly `3e-7` relative L2
error in logits and at most `1.54e-6` across all parameter gradients. This
comparison uses FP32 expert matrix products; stock experts use BF16 GEMMs even
with FP32 weights.

**BF16 checkpoints.** The reference is HF eager on the same device (Transformers
5.25.0, PyTorch `2.17.0.dev20261201+cu134`). Inputs are the first 16 (Small) or
24 (Mini) tokens of the first [C4 document](../../../tests/assets/c4_test/data.json),
without special tokens, with next-token targets. Small is a 14.18B-parameter
slice (embedding, output head, layer 0 with all 384 experts); Mini is the full
published checkpoint. The native eager baseline replaces Flex with the dense test
reference and leaves the rest of the decoder unchanged. These checkpoint rows came
from an out-of-tree harness; the in-tree script below checks the debug decoders.

| GB200 checkpoint | Native attention | Logit rel-L2 | CE (native / HF) | Worst selected grad rel-L2 | Top-1 vs HF |
| --- | --- | ---: | ---: | ---: | ---: |
| Small slice | Eager | 0.08576% | 17.855728 / 17.855656 | 0.7624% | 16/16 |
| Small slice | Compiled Flex | 0.42162% | 17.860203 / 17.855656 | 2.6827% | 16/16 |
| Full Mini | Eager | 1.71455% | 3.019967 / 3.001208 | 9.4508% | 24/24 |
| Full Mini | Compiled Flex | 2.20225% | 3.017597 / 3.001208 | 16.1180% | 24/24 |

Flex rounds unnormalized `exp(score - max)` to BF16 before multiplying by V
and applies the sink after normalization; HF rounds normalized, sink-inclusive
probabilities. Selected gradients are layer 0's query projection, router, sink
projection, the final residual query, and (Mini only) the recurrent message query.

**CPU checkpoints** (`OMP_NUM_THREADS=1`, same inputs). With test-only eager
attention, all logits and CE matched HF bitwise: Small 3,200,928 logits, CE
17.85464668; Mini 4,801,392 logits, CE 3.00336194. Worst selected gradient
errors were 0.831% and 2.046%, respectively. Uncompiled Flex (no grad) instead
gave Small 0.434% logit rel-L2 / CE 17.857790 and Mini 2.641% / CE 3.008437;
both matched HF top-1 at every position. PyTorch does not support CPU Flex backward.

Run `python -m scripts.checkpoint_conversion.numerical_tests_inkling2 --device cuda`
for BF16 debug-decoder logits and all parameter gradients against HF eager.
With `--device cpu`, the debug check uses test-only eager attention: maximum
absolute logit errors were 0 (Small) and 0.00195308 (Mini), and worst gradient
rel-L2 errors were 1.552% (96 tensors) and 2.167% (237 tensors), respectively.
The [GPU tests](../../../tests/unit_tests/gpu/models/inkling2/test_attention.py)
also check FP32 compiled Flex outputs and gradients against dense attention.

In one matched fine-tune, the BF16 difference did not measurably change held-out
loss. Fine-tuning the published Mini for 512 steps (4 GB300 ranks, 4,096 targets per step, fixed
expert bias, one seed) with compiled Flex vs. dense eager attention, same code
and host otherwise, ended at held-out NLL 2.35394 vs. 2.35332 (+0.06% perplexity);
the largest per-eval gap was 0.0016. Flex was 16.8% faster (3,162 vs. 2,707
targets/s) with 6.8 GiB lower peak allocated memory per rank.

## Attention Memory

Peak allocated memory (GiB), one BF16 Small attention layer, one document per
GB200 rank, forward + backward, including layer state and cached mask:

| Tokens | Sliding (eager / Flex) | Full (eager / Flex) |
| ---: | ---: | ---: |
| 8,192 | 50.99 / 3.93 | 51.39 / 4.32 |
| 32,768 | OOM / 14.84 | OOM / 16.40 |

Compiled Flex does not store dense `[T, T]` scores or probabilities. Its BlockMask
index tables are O((T/128)^2), with about 1.25 MiB retained per mask at 32K.

Flex reads a BF16 relative-bias table `[T, H, min(T, rel_extent)]` (`T` packed
tokens, `H` query heads, `rel_extent=1024`). The compiled region checkpoints only
the projection: backward rebuilds the table from the rank-16 factors without
replaying the Flex forward. A single call still needs space for its temporary
table, but earlier layers' tables are no longer live. Deterministic mode uses
the same settings as shared Flex: no autotuning, or eager Flex on ROCm.
Without whole-layer rematerialization, the compiled region
removes 0.75 GiB per Small call at 8K and 3 GiB at 32K (36 and 144 GiB of
tables across 48 calls). Small's sliding / full attention calls now save
1.64 / 1.89 GiB at 8K and 6.55 / 7.55 GiB at 32K, excluding the input,
returned output, parameters and cached mask.

On one GB200, Mini (24 layers, 48 attention calls including recurrent passes)
used 87.65 GiB after forward at 1,024 tokens vs. 89.89 GiB with saved tables.
Peak allocation across forward and backward fell from 111.10 to 109.70 GiB.
At 2,048 tokens the corresponding peaks were 134.85 and 132.02 GiB. These
whole-decoder measurements include BF16 weights and parameter gradients, with
no optimizer or whole-layer rematerialization.

## Fine-tuning from HF weights

The [Mini recipe](../../../torchtitan_recipes/models/inkling2.py) accepts a canonical,
unquantized HF text checkpoint. Convert the published NVFP4/MXFP8 weights once
with `transformers==5.25.0` (about 52 GB of output for Mini, 1.19 TB for Small):

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir /data/Inkling-2-Mini
python scripts/checkpoint_conversion/convert_inkling2_checkpoint.py /data/Inkling-2-Mini /data/inkling-mini-text
```

Save this recipe as `mini_finetune.py` in the repository root:

```python
from torchtitan_recipes.models.inkling2 import inkling2_mini


def finetune():
    return inkling2_mini(
        hf_assets_path="/data/inkling-mini-text",
        initial_load_path="/data/inkling-mini-text",
    )
```

Run it from the repository root:

```bash
MODULE=mini_finetune CONFIG=finetune NGPU=4 ./run_train.sh
```

For Small, use `build_training_config("2-small", ...)` from `torchtitan_recipes.inkling2`, supplying `seq_len`, `parallelism`, and both paths to the converted Small checkpoint.
To train the Small debug model on two GPUs with the bundled C4 fixture instead, run:

```bash
MODULE=torchtitan_recipes.tests.models.inkling2 CONFIG=inkling2_small_debug NGPU=2 ./run_train.sh
```

HF import and export support unsharded or expert-axis-sharded weights, not
feature-sharded W13. For larger grids, import on a supported grid and reshard from native DCP.
BF16 export rounds the FP32 router correction bias; `export_dtype="float32"`
keeps it exact. See the [checkpoint guide](../../components/checkpointer/README.md).
