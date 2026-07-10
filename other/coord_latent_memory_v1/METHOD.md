# CoordMemory v1 Method

## Status

This version is not teacher distillation and not RL. It is a clean-room
coordinate-supervised SFT experiment.

The goal is to verify whether Qwen2.5-VL-7B can learn question-conditioned
evidence grounding from VisCoT bounding boxes before adding re-observation or a
memory bank.

## Training Data

The current run uses full usable VisCoT metadata from:

- `gqa`
- `vsr`
- `openimages`
- `visual7w`
- `cub`
- `flickr30k`

Observed usable sample count in the local run:

```text
320,858
```

Multiple VisCoT bounding boxes are converted into one target evidence box by
taking their union and normalizing it to `[0, 1]` xyxy coordinates.

RefChartQA, V*, and benchmark test splits are not used for training in this
branch.

## Model

Base model:

```text
Qwen2.5-VL-7B-Instruct
```

Trainable modules:

```text
Qwen2.5-VL LoRA
+ region_head
```

The base VLM is not full fine-tuned.

## Output Interface

The assistant target is:

```text
<region_start>[x1,y1,x2,y2]<region_end>
Answer: ...
```

Coordinates in the text target are integer values in `[0, 1000]`.

This explicit coordinate string is a training scaffold. It makes grounding a
token prediction problem that the language model can directly learn.

## Latent Region Head

The same question-conditioned prompt state is also used for a latent bbox
prediction.

```text
prompt final hidden state
    -> LayerNorm
    -> Linear(hidden, hidden / 2)
    -> GELU
    -> Linear(hidden / 2, 4)
    -> sigmoid
    -> xyxy clamp
```

For Qwen2.5-VL-7B, `hidden = 3584`, so the region head is:

```text
3584 -> 1792 -> 4
```

The latent bbox is trained against the normalized VisCoT evidence union box.

## Loss

The current objective is:

```text
L = L_answer_CE + L_bbox
```

with:

```text
L_bbox = L1(pred_box, target_box)
       + 2.0 * GIoU_loss(pred_box, target_box)
```

Default weights:

```text
answer_loss_weight = 1.0
bbox_loss_weight   = 1.0
giou_weight        = 2.0
```

So the effective default loss is:

```text
L = 1.0 * answer_CE
  + 1.0 * (L1 + 2.0 * GIoU)
```

## Metrics

Training logs report:

- `loss`
- `answer_loss`
- `bbox_l1`
- `bbox_giou_loss`
- `bbox_loss`
- `selected_iou`

`selected_iou` is the IoU between the latent region head prediction and the
normalized target evidence box.

## Current Role in the Research

This is phase 1 of the new direction.

It tests the grounding scaffold:

```text
image + question
    -> explicit coordinate output
    -> latent bbox prediction
```

The next phase, if grounding is strong enough, should add:

```text
predicted bbox
    -> crop / re-observation
    -> latent memory write
    -> answer refinement
```

Teacher distillation can be added later, but it is not part of the current
GitHub version.

