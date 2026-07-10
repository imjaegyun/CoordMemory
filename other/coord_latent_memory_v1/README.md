# coord_latent_memory_v1

Clean-room experiment for coordinate-supervised latent evidence memory.

This branch intentionally does not import `sera.*` modules. It uses only
PyTorch, Transformers, PEFT, PIL, and Qwen-VL utility code.

Detailed method note: [METHOD.md](METHOD.md)

Earlier latent memory experiment history: [LATENT_MEMORY_HISTORY.md](LATENT_MEMORY_HISTORY.md)

## Goal

Train a Qwen2.5-VL student to produce an explicit evidence coordinate scaffold
and a latent bbox prediction from the same question-conditioned prompt state.

Training target:

```text
<region_start>[x1,y1,x2,y2]<region_end>
Answer: ...
```

Auxiliary head:

```text
prompt hidden state -> normalized bbox [x1,y1,x2,y2]
```

This keeps coordinate generation as a training stabilizer while allowing the
latent branch to be measured directly with IoU.

## Default Data

The launch script uses full VisCoT metadata sources:

- gqa
- vsr
- openimages
- visual7w
- cub
- flickr30k

No RefChartQA-specific logic is included.

## Run

```bash
bash other/coord_latent_memory_v1/run_train.sh
```

Default GPUs: `1,2`.

Main training entry:

```bash
other/coord_latent_memory_v1/train.py
```
