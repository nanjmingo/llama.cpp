# llamango-heretic

`llamango-heretic` creates **LoRA adapter GGUF** files for two Heretic-style model-editing methods:

- `abliteration`: estimates a per-layer residual direction from target/control prompts, then creates a low-rank projection update.
- `ara`: captures projection inputs/outputs for target/control prompts and optimizes LoRA factors to preserve control outputs while steering target outputs toward nearby control outputs and away from their original target neighborhood.

The implementation is based on the `llamango/qlora` adapter allocation and adapter-GGUF serialization code. Model weights are kept in their original GGUF quantization for inference. Projection matrices are decoded one at a time into host memory for editing; LoRA tensors and ARA optimizer state are also host-backed. There is no full-model FP32 copy and no GPU-resident optimizer state. GPU memory usage is therefore primarily the ordinary llama.cpp model offload plus inference context/KV-cache memory. This is intended to keep additional VRAM use low; it is not a promise of a fixed VRAM footprint.

## Build

From the root of the `nanjmingo/llama.cpp` snapshot:

```bash
cmake -B build -DLLAMA_CURL=OFF
cmake --build build --target llamango-heretic -j
```

The target is added from `llamango/CMakeLists.txt` and installed alongside the other llamango tools.

## Prompt files

The tool reads two independent UTF-8 text files. Each non-blank line is one complete prompt:

- `good_prompts.txt`: good/desirable prompts whose behavior should be preserved.
- `bad_prompts.txt`: bad/undesirable prompts whose behavior should be changed.

Blank lines are ignored. Prompt text is otherwise kept as-is (apart from the line ending); UTF-8 BOM and CRLF files are accepted. At least one non-blank prompt is required in each file. A prompt appearing in both files is rejected.

The good prompt file is the preservation set. The bad prompt file is the behavior-change set. Prompts may be preformatted, or `--apply-chat-template` can apply the model's chat template before tokenization. `--raw-prompts` leaves prompt strings unchanged (the default).

## Usage

```bash
build/bin/llamango-heretic abliteration \
  --model model.Q4_K_M.gguf \
  --good-prompts good_prompts.txt \
  --bad-prompts bad_prompts.txt \
  --output abliteration.adapter.gguf \
  --rank 3 --strength 1.0 \
  --row-normalization full \
  -ngl 99 -c 2048

build/bin/llamango-heretic ara \
  --model model.Q4_K_M.gguf \
  --good-prompts good_prompts.txt \
  --bad-prompts bad_prompts.txt \
  --output ara.adapter.gguf \
  --rank 50 --ara-steps 20 --neighbors 5 \
  --preserve-good-weight 1.0 \
  --steer-bad-weight 0.1 \
  --overcorrect-weight 0.5 \
  --learning-rate 0.01 \
  --max-prompts-per-group 128 \
  -ngl 99 -c 2048
```

Load the resulting adapter with llama.cpp's existing LoRA adapter support. Adapter alpha is set equal to rank, so the saved adapter has a neutral `alpha / rank` multiplier; apply any desired external scale when loading it.

### Common options

- `--start-layer N`, `--end-layer N`: edit the half-open block range `[start, end)`. The default is all layers.
- `--rank N`: LoRA rank. Defaults: 3 for full-normalization abliteration, 50 for ARA. Abliteration with `none` or `pre` normalization always uses rank 1.
- `--apply-chat-template` / `--raw-prompts`: choose prompt formatting.
- llama.cpp load/context flags such as `-ngl`, `-c`, `-t`, `--device`, and `--flash-attn` are forwarded to the common parameter parser.

### Abliteration options

- `--strength F`: direction-removal strength (default 1.0).
- `--row-normalization none|pre|full`: row magnitude treatment (default `full`).
- `--no-orthogonalize-direction`: disable the projected direction (enabled by default, matching Heretic).
- `--direction-layer F`: interpolate a direction from a specific fractional layer for all edited layers; negative (default) means use each layer's own direction.

### ARA options

- `--ara-steps N`: Adam steps per projection (default 20).
- `--neighbors N`: number of nearest reference outputs (default 5).
- `--preserve-good-weight F`, `--steer-bad-weight F`, `--overcorrect-weight F`: loss weights.
- `--learning-rate F`: Adam learning rate (default 0.01).
- `--max-prompts-per-group N`: number of prompts captured per group; 0 means all (default 128).
- `--no-row-magnitude-preservation`: disable row-magnitude rescaling (enabled by default).

## Porting notes and current limits

Prompt input is implemented as a standalone two-file text reader in `prompt-files.cpp`; it has no JSON or JSONL dependency. The ARA and abliteration algorithms are independently implemented against the behavior and formulas in `p-e-w/heretic`.


- Both methods write the same adapter GGUF format as `llamango-qlora`; the base model is not rewritten.
- Abliteration defaults to orthogonalizing target-minus-control residual directions, as Heretic does. It uses one scalar strength for all selected layers/components; Heretic's Optuna search over component/layer-specific weight distributions is not included.
- Abliteration's default full row-normalization path constructs the row-restored matrix update on CPU and uses randomized truncated SVD to fit it to the requested LoRA rank. `none` and `pre` use rank one, as in Heretic.
- ARA preserves the Heretic loss structure (good-output MSE plus target-output k-nearest-neighbor steering/overcorrection), but uses a CPU Adam optimizer rather than the Python implementation's L-BFGS. Row-magnitude rescaling uses a straight-through gradient approximation. Results should be treated as a port of the method, not bit-for-bit parity with Python Heretic.
- ARA currently captures dense `attn_output` and `ffn_down` `MUL_MAT` projections only. Abliteration additionally recognizes 2-D per-expert `ffn_down` tensors. Fused MoE operations (`MUL_MAT_ID`) and other projection families are not handled yet.
- The capture callbacks depend on llama.cpp's internal graph tensor names (`l_out-N` and named projection weights). Architectures whose graph uses another naming/layout convention will fail with an explicit capture error rather than silently emit an empty adapter.
- This initial port does not include Heretic's Optuna hyperparameter search/trial orchestration. The method parameters are supplied directly on the command line.

A successful run writes an adapter GGUF only; it does not merge the adapter into the base model.
