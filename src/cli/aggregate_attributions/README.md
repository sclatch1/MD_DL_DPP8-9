# Class-average attribution maps

Run on CPU after all jobs for one model, split and method have finished.

```bash
python3 -m src.cli.aggregate_attributions --input-dir output/SCNN/test/saliency/saliency_maps
```

The command reads sorted `shard_*.safetensors` files in row order. It keeps frames where
the predicted class (argmax of logits), attribution target and true label agree.
The default follows the annotated DNN notebook's first 1,000 selection, applied
separately to each (label, num_atoms) group. Add `--all-frames` to remove the cap.
Each selected frame has equal weight, even across unequal shards.

The saved gradients differ from the notebook's 2D guided saliency maps. For Saliency
and Integrated Gradients we sum absolute XYZ values per atom before averaging.
RISE already has one score per atom. No per-frame rescaling is applied.
SCNN pose scrambling preserves atom order. Different atom counts separate DPP8
and DPP9 here. The files have no protein identifier, so inputs with equal atom
counts must share the same atom ordering and identity.

Each run replaces `class_means.safetensors` in the input directory. Row i of
`mean` is a float64 [H, W] map for `labels[i]` and `num_atoms[i]`, averaged over
`counts[i]` selected frames. Only the first `num_atoms[i]` flattened pixels are
valid. Remaining pixels are zero. Empty groups are omitted. Only the shards present
at invocation are included. No model, original images or layer resets are needed.
