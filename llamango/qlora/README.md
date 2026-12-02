# llama.cpp - Native QLoRA Training

Native QLoRA SFT (Supervised Fine-Tuning) training tool for quantized GGUF models.

Base model weights stay **frozen**. Training updates only the LoRA adapter weights. The output is a GGUF LoRA adapter that you can load directly in `llama-cli` or merge with `llama-export-lora`.

- **Supported precision**: Trainable LoRA weights support F32, F16, and BF16 storage (gradients accumulate in F32).
- **Optimizers**: AdamW (F32, F16, or BF16 moment states) and SGD (F32 only).
- **Features**: Full-context causal training, gradient accumulation, activation checkpointing, Flash Attention (CPU and CUDA), MoE expert training, and crash-safe checkpoint/resume.

---

## Build

Run CMake from the repository root:

```bash
# CPU build
cmake -B build -DLLAMA_CURL=OFF
cmake --build build --target llamango-qlora -j

# Or, CUDA build
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build build --target llamango-qlora -j
```

---

## Quick Start

Train a LoRA adapter with context size 512:

```bash
./build/bin/llamango-qlora \
  --model /path/to/base-model.gguf \
  --train-file /path/to/train.jsonl \
  --output-dir ./output \
  --lora-rank 16 \
  --lora-alpha 16 \
  -c 512
```

> [!IMPORTANT]
> **Context and Batch Size Rule:**
> QLoRA processes each training window as one full-context graph. You must set:
> - `-c <N>` : Context window length in tokens.
> - `-ub <N>`: Must equal `-c` (`-ub == -c`). If omitted, QLoRA sets it to `-c`.
> - `-b <N>` : Must be greater than or equal to `-c` (`-b >= -c`). If omitted, QLoRA sets it to `-c`.
>
> Windows cannot be split into smaller microbatches. If you run out of VRAM/memory, reduce `-c` or offload more layers to GPU.

---

## CLI Options

### Model and Context Options

| Option | Default | Description |
|---|---|---|
| `-m`, `--model` | *(required)* | Path to the base GGUF model file. |
| `-c`, `--ctx-size` | `0` (model default) | Training context window size (tokens). Used as-is without rounding up. |
| `-b`, `--batch-size` | `-c` when omitted | Logical batch size. Must be `>= -c`. Causal models clamp effective batch size to `-c`. |
| `-ub`, `--ubatch-size` | `-c` when omitted | Microbatch size. Must equal `-c`. |
| `-t`, `--threads` | auto | CPU threads for training, JSONL reading, and tokenization. |
| `-ngl`, `--n-gpu-layers` | `auto` | Number of layers to offload to GPU (`auto`, `all`, or integer). |
| `-fa`, `--flash-attn` | `off` | Flash Attention mode (`on`, `off`, `auto`). CPU and CUDA backward supported. |
| `-ctk`, `--cache-type-k` | `f32` | KV cache K type (`f32`, `f16`, `bf16`, `q8_0`, etc.). |
| `-ctv`, `--cache-type-v` | `f32` | KV cache V type (`f32`, `f16`, `bf16`, `q8_0`, etc.). |
| `-lm`, `--load-mode` | `none` | Model loading mode (`auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, or `dio`). |
| `-lzm`, `--lazy-mode` | `off` | On-demand tensor loading mode (`on`, `auto`, or `off`). |
| `-ncmoe`, `--n-cpu-moe N` | `0` | Keep MoE expert weights in CPU memory for the first N layers. |
| `--moe-cache-mib N` | `0` (disabled) | GPU cache capacity (in MiB) for CPU-resident MoE experts. |
| `--op-offload` / `--no-op-offload` | enabled | Offload host-tensor operations to devices. |
| `--repack` | unsupported | Weight repacking is not supported by QLoRA; specifying this option results in an error. |
| `-nr`, `--no-repack` | n/a | Explicitly disable weight repacking (already disabled by default). |

### Dataset Options

| Option | Default | Description |
|---|---|---|
| `--train-file` | *(required)* | Path to JSONL dataset. Repeat this flag to load multiple files. |
| `--fail-on-invalid-records` | off | Exit with an error on the first bad record instead of skipping it. |
| `--shuffle-dataset on/off` | `on` | Shuffle dataset windows at the start of each epoch. Use `off` to disable shuffling. |
| `-s`, `--seed` | `42` | Random seed for dataset shuffling. |

### LoRA Options

> [!IMPORTANT]
> **Minimum LoRA Rank:** Set `--lora-rank` to `2` or greater. llama.cpp does not support LoRA rank `1`.

| Option | Default | Description |
|---|---|---|
| `--lora` | disabled | Existing LoRA adapter(s); repeat the option or provide a comma-separated list. |
| `--lora-scaled` | disabled | Existing adapter path(s) with individual scales (`path:scale,...`). |
| `--lora-rank` | `16` | Output LoRA rank $r$; must fit the summed input rank for each tensor. |
| `--lora-alpha` | `0` (= rank) | LoRA scaling factor $\alpha$. Effective scale is $\alpha / r$. |
| `--lora-type` | `f32` | Storage type for trainable LoRA A/B tensors: `f32`, `f16`, or `bf16`. |
| `--lora-targets` | (standard targets) | Comma-separated internal GGUF tensor-name components. Missing boundary periods are added automatically. |
| `--freeze-layers` | `0` | Skip LoRA adapters on the first N layers (`blk.0` ... `blk.N-1`). |

An existing adapter can be used as the starting point with the common `--lora` option. Multiple adapters are merged by concatenating their low-rank factors, preserving the sum of their weight updates:

```bash
./build/bin/llamango-qlora \
  --model /path/to/base-model.gguf \
  --train-file /path/to/train.jsonl \
  --output-dir ./output \
  --lora ./adapter-rank2.gguf,./adapter-rank4.gguf \
  --lora-rank 6 \
  -c 512
```

`--lora` may be repeated or given a comma-separated list. Use `--lora-scaled path:scale,...` to apply an individual scale to each input adapter. For each model tensor, the required rank is the sum of the ranks of the input adapters that contain that tensor. `--lora-rank` must be at least that sum; otherwise training exits with an error instead of truncating an adapter. A tensor is initialized as a new LoRA target only when none of the input adapters contains it. `--resume-from` cannot be combined with input `--lora` adapters.

### Training & Optimizer Options

| Option | Default | Description |
|---|---|---|
| `-opt`, `--optimizer` | `adamw` | Optimizer: `adamw` or `sgd`. |
| `-lr`, `--learning-rate` | `5e-5` | Peak learning rate. |
| `-wd`, `--weight-decay` | `0` | Weight decay for LoRA tensors. |
| `-epochs`, `--epochs` | `3` | Number of training epochs (ignored when `--max-steps` is set). |
| `--max-steps` | disabled | Stop after N optimizer updates. Loops the dataset if needed. |
| `--gradient-accumulation-steps` | `8` | Accumulate gradients across N windows before each optimizer update. |
| `--optimizer-state-type` | `f32` | AdamW moment storage type: `f32`, `f16`, or `bf16`. (SGD is F32 only). |
| `--lr-scheduler` | `constant` | Schedule: `constant`, `cosine`, or `linear`. Linear starts at the peak LR on step 1 (or immediately after warmup) and reaches `--learning-rate-min` on the final training step. When the effective minimum is 0, the step after the final training step is 0 instead. |
| `--warmup-steps` | `0` | Linear warmup from zero. Values from `1` and above specify a fixed integer number of optimizer updates; values between `0` and `1` specify a fraction of total optimizer updates (rounded up to the next whole update). `0` disables warmup. For example, `10` warms up over 10 updates and `0.01` warms up over 1% of the total updates. |
| `-lr-min`, `--learning-rate-min` | `0` | Minimum LR for cosine/linear schedules. For `constant`, a positive value below the peak LR enables epoch-based exponential decay; `0` disables it. For linear, a positive minimum is reached on the final training step; an effective minimum of 0 is reached on the following step. |
| `-decay-epochs`, `--learning-rate-decay-epochs` | `-1` (`--epochs`) | For the `constant` scheduler, number of epochs for exponential decay to `--learning-rate-min` (defaults to `--epochs`). Active only when `--learning-rate-min` is positive and below `--learning-rate`; the QLoRA default minimum of `0` disables this decay. |
| `--compute-type` | `f16` | GEMM compute type: `f32`, `f16`, `bf16`, or `q8`. `q8` requests Q8 for forward GEMM and F16 for backward GEMM. |
| `--val-windows` | all remaining | Max windows evaluated after training range (`0` disables validation). |
| `--activation-checkpointing` | `on` | Recompute intermediate layer activations during backward to reduce activation memory (`on` or `off`). |

When enabled, activation checkpointing retains every `l_out` layer boundary and recomputes intermediate activations during backward. MoE I32 expert-selection indices and `GET_ROWS` outputs are reused from the original forward pass.

#### Precision Selection

`--compute-type f32`, `f16`, and `bf16` set the matrix-multiplication compute precision. GGML stores this precision on the forward matmul op and propagates it to the corresponding backward matmul/out-product ops during automatic differentiation. The CUDA kernels convert supported inputs to that compute type; if the GPU does not support the requested low-precision type efficiently, they fall back to F32. For CUDA `MUL_MAT` with explicit F16 source precision and F32 activations, the input is dynamically scaled before F16 conversion and the inverse scale is applied through GEMM alpha. This uses the same power-of-two max-absolute-value scaler as the routed matmul and out-product paths.

`--compute-type q8` requests Q8 activations for forward quantized-weight kernels. The same Q8 compute-type value is propagated through the backward graph, where CUDA backward kernels use F16 because Q8 backward kernels are not supported. For floating-point weights, where Q8 activations are not applicable, the forward request resolves to F16. If the GPU does not support F16 computation, CUDA falls back to F32.

For CUDA Flash Attention backward, `q8`, `f16`, and `bf16` use F16 GEMM inputs with F32 accumulation (including on Turing, where BF16 Tensor Core operations are unavailable). K/V remain F16 instead of being expanded to F32; Q, dO, and the FP32 Softmax intermediates are converted to F16 only for the GEMM inputs. dO uses dynamic FP16 scaling. A single conservative dP scale is selected from the maximum per-vector L2 norm of V and an upper bound on dO's L2 norm derived from the max-absolute value already measured by dO scaling. The dP FP16 conversion is fused into the Softmax-gradient kernel; it does not trigger a per-query-chunk dP reduction or a separate conversion pass. `f32` uses F32 GEMMs and expands F16 K/V to F32. The forward Flash Attention precision and its F32 output accumulation remain unchanged.

CPU support for applying F16/BF16 precision to F32 weights is not included in this change.

---

## Checkpointing and Resuming

### Checkpoint Options

| Option | Default | Description |
|---|---|---|
| `--output-dir` | *(required)* | Directory to save checkpoints, snapshots, and final `adapter.gguf`. |
| `--save-checkpoint-steps` | `500` | Save a full checkpoint every N updates (`0` = only save final). Periodic/final resumable checkpoint saving remains disabled while `--save-checkpoint-limit` is `0`. |
| `--save-checkpoint-limit` | `0` (disabled) | Keep at most N checkpoints (`0` disables all checkpoints). |
| `--save-snapshot-steps` | `0` | Save adapter-only snapshot every N updates (`0` = disabled). |
| `--save-snapshot-limit` | `0` (disabled) | Keep at most N snapshots (`0` disables snapshot retention). |
| `--resume-from` | disabled | Path to a checkpoint directory or output directory to resume from. |

### Output Directory Layout

```text
output/
    checkpoint-000100/      # Full state (resumable)
        adapter.gguf        # Adapter weights
        optimizer.gguf      # Optimizer states (AdamW moments)
        training-state.json # Progress, step count, dataset permutation, loss aggregates
        manifest.json       # Checkpoint metadata
    snapshot-000100.gguf    # Adapter-only weights at step 100
    adapter.gguf            # Final completed adapter
```

- **Checkpoints** contain everything needed to resume training exactly where it stopped.
- **Snapshots** contain only adapter weights for intermediate testing.
- Hard links are used when supported so duplicate files do not consume extra disk space.

### Resuming Training

To resume from the latest checkpoint in `./output`:

```bash
./build/bin/llamango-qlora \
  --model /path/to/base-model.gguf \
  --train-file /path/to/train.jsonl \
  --output-dir ./output \
  --resume-from ./output \
  -c 512 -b 512 -ub 512
```

> [!NOTE]
> When resuming, model architecture, base model path, dataset files, LoRA rank/alpha/targets, context size, and optimizer type must match the checkpoint. You can safely change learning rate, scheduler, epochs, or snapshot limits.

---

## LoRA Target Modules

Target modules are specified as internal GGUF tensor-name components with `--lora-targets`. Missing leading or trailing periods are added automatically, so `attn_q` and `.attn_q.` select the same component.

### Standard Targets (Default)

By default, `--lora-targets` trains:
`attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down`

| Target component | Module | Description |
|---|---|---|
| `attn_q` | Self-attention | Query projection |
| `attn_k` | Self-attention | Key projection |
| `attn_v` | Self-attention | Value projection |
| `attn_output` | Self-attention | Output projection |
| `ffn_gate` | Feed-Forward | Gate projection (dense models) |
| `ffn_up` | Feed-Forward | Up projection (dense models) |
| `ffn_down` | Feed-Forward | Down projection (dense models) |

The default target resolver removes unavailable standard targets and adds supported fused or linear-attention projections when the model contains them. This includes `attn_qkv`, `attn_qkv_gate`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_beta_alpha`, and `ssm_out`, enabling the Qwen3.5 attention and gated-delta projections without requiring a model-specific command line. Other fused tensors such as `ffn_gate_up` must still be selected explicitly with `--lora-targets ffn_gate_up`; `ffn_gate` and `ffn_up` do not match the fused component.

### Mixture of Experts (MoE) Targets

MoE expert weights are **opt-in**. Specify the exact `_exps` component in `--lora-targets`:

| Target component | Description |
|---|---|
| `ffn_gate_exps` | Separate MoE expert gate projections |
| `ffn_up_exps` | Separate MoE expert up projections |
| `ffn_down_exps` | Separate MoE expert down projections |
| `ffn_gate_up_exps` | Fused MoE expert gate/up projections |

Example for MoE model:

```bash
./build/bin/llamango-qlora \
  --model moe-model.gguf \
  --train-file train.jsonl \
  --lora-targets attn_q,attn_output,ffn_gate_exps,ffn_up_exps,ffn_down_exps \
  --output-dir ./output-moe \
  -c 512 -b 512 -ub 512
```

---

## Dataset Formats

The dataset must be in **JSONL** format (one JSON object per line). Format is auto-detected per line, so multiple formats can be mixed.

### Supported Record Formats

| Format | Required Fields | Loss Masking Policy |
|---|---|---|
| `messages` | `messages`: list of `{"role": "...", "content": "..."}` | Trains assistant messages only. User and system messages are masked as context. |
| `prompt-completion` | `prompt`: string, `completion`: string | Trains `completion` tokens only. `prompt` is masked. |
| `alpaca` | `instruction`: string, `output`: string, optional `input` | Trains `output` tokens only. Instruction/input are masked. |
| `sharegpt` | `conversations`: list of `{"from": "...", "value": "..."}` | Trains `gpt` turns only. `human` turns are masked. |
| `text` | `text`: string | Unsupervised pretraining style. First half of the first window is masked; remaining tokens are targets. |

### JSON Examples

**1. Chat format (recommended for SFT):**
```json
{"messages": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4."}]}
```

**2. Prompt / Completion:**
```json
{"prompt": "Write a haiku about code:\n", "completion": "Bugs in the morning\nCoffee brews and tests all pass\nShip to production"}
```

**3. Raw text:**
```json
{"text": "The quick brown fox jumps over the lazy dog."}
```

### Windowing and Target Normalization

- Samples longer than `-c` are split into multiple complete windows. Incomplete trailing tokens are discarded.
- Samples shorter than `-c` are padded with BOS tokens up to length `-c` (padded positions receive label `-1`).
- Gradient accumulation normalizes the total gradient by the **sum of supervised target tokens** across all windows in the group, ensuring fair weighting across short and long answers.

---

## Inspecting Rendered Datasets (`eval-qlora-dataset`)

To verify how your dataset is tokenized and masked before training:

```bash
cmake --build build -t eval-qlora-dataset -j
./build/bin/eval-qlora-dataset \
  --model /path/to/model.gguf \
  --input data/train.jsonl \
  --output data/rendered.txt \
  --context-size 512
```

The output file shows token counts, target token counts, and target ranges (e.g., `0..32:0,32..128:1` means tokens 0-31 are prompt/masked, and tokens 32-127 are trained). Use `--token-details` if you need byte-level token inspect logs.

---

## Inference and Export

### 1. Test Adapter with `llama-cli` (Hot-load)

```bash
./build/bin/llama-cli \
  --model /path/to/base-model.gguf \
  --lora ./output/adapter.gguf \
  -p "User: What is 2+2?\nAssistant:"
```

### 2. Merge Adapter into Base Model

```bash
./build/bin/llama-export-lora \
  --model /path/to/base-model.gguf \
  --lora ./output/adapter.gguf \
  --output ./output/merged-model.gguf
```

---

## Known Limitations

| Area | Limitation | Workaround / Detail |
|---|---|---|
| **Shared-KV Attention** | Full-context training routes shared K/V tensors directly from their source layers through the common graph builder, preserving gradients from consumer layers to source projections across architectures. | QLoRA uses full-context microbatches (`-ub` equal to `-c`), so models whose attention graphs use the common KV builders can train Shared-KV sources. Smaller microbatches still use the KV-cache path, which has no backward path through `SET_ROWS`, and retain a warning. |
| **SSM / Mamba** | `SSM_CONV` has a backward implementation; `SSM_SCAN` does not. | Qwen3.5 gated-delta projections can receive gradients through the `CONCAT` and `SSM_CONV` backward paths. Models whose path includes `SSM_SCAN` still have a gradient boundary at that operator. |
| **GLU Variants** | Backward supports `SWIGLU` and `GEGLU` splits. Other GLU variants are not supported. | Standard models (Llama, Mistral, Qwen) use supported SwiGLU. |
| **MTP / NextN** | Multi-Token Prediction heads are not optimized. | MTP prediction layers are skipped during training and kept frozen in output adapters. |
| **Activation Memory** | Each training window is processed as a complete graph. | Cannot split a window into smaller microbatches. If out of memory, reduce context size `-c`. |
