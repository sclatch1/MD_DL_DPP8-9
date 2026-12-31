# Check an SCNN saliency run

Run from the repository root in the attribution environment.

```bash
python3 -m src.cli.debug_scnn
```

The default root is `output/SCNN/test/saliency`. Use `--root output/SCNN/val/saliency`
for validation or `--root output/SCNN/train/saliency` for training.
Use `--shard 12 --frames 32` to change the default sample of 16 evenly spaced
rows from the first available shard. Use `--device cpu` to force CPU.

The command reads the checkpoint recorded in settings.json and the adjacent
training_config.json. It scans labels and logits across available shards.
Missing shards are excluded. Compare accuracy with the evaluation for the
same checkpoint, split and scrambling policy.

The metadata check, input hash verification, activation trace and gradient
replay cover the sampled rows only. A MATCH indicates compatible metadata.
It cannot prove that the correct rigid transformations were applied.
Prepared scrambled XYZ already contains rotation and translation, so the RGB
conversion should preserve the translation and skip further scrambling.
The training path uses scramble for training and scramble_eval for other splits.

Review warnings, prediction disagreements, zero gradients and replay differences.
Batch size and device changes can produce small numerical differences.
The command prints diagnostics without changing any saved artifacts.

Run local tests with `python3 -m unittest src.cli.debug_scnn.test_debug_scnn`.
