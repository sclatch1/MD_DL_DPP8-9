# DCNN saliency diagnostics

From the repository root in the attribution environment, run

```bash
python3 -m src.cli.debug_dcnn
```

The command reads `output/DCNN/test/saliency` by default. It prints to stdout
and leaves the run untouched. It needs the original RGB files and checkpoint
at the paths recorded by the run. Use a trusted project checkpoint.

- Use `--root output/DCNN/val/saliency` for another run.
- Use `--shard 12 --frames 4` to replay four evenly spaced frames from shard 12.
  The default is eight frames from the first available shard.
- Use `--device cpu` to force CPU. CUDA is selected when available.
- Use `--detailed` to include internal convolutions, normalization and ReLUs.

## Reading the output

1. Check the logit range and class counts across saved shards. A zero range
   for every class means that all saved logit vectors are identical.
2. Compare the selected shard's finite similarity counts with the summary,
   if available. A constant attribution vector has undefined rank correlation.
3. Check the checkpoint and RGB metadata. Input hashes verify that the sampled
   images match the attribution run. They cannot establish that the original
   preprocessing was correct. Check XYZ statistics against the training setup.
4. Max range is the largest difference across sampled frames at any one
   activation position. Std includes variation within each frame and can stay
   positive for identical frames. A zero input range means the sampled images
   are identical. In detailed mode a constant branch can coexist with varying
   skip connections. Check the enclosing block output as well.
5. Compare replayed logits and direct input gradients against the saved logits
   and signed saliency. The replay uses the original target for each frame.
   Small differences can arise from device or batch size. If varying inputs
   reproduce identical logits and zero gradients, investigate the checkpoint
   and preprocessing before rerunning attribution. If replay differs materially,
   verify the checkpoint file and software version used by the original job.

Only saved logits and labels are scanned across the split. Input verification,
activation tracing and gradient checks apply to sampled frames. No new
randomizations are run.

## Compare standardized RGB with the unnormalized DCNN checkpoint

```bash
python3 -m src.cli.debug_dcnn --compare --frames 16
```

This checks the same sampled frames and weights twice. The second pass reverses
the saved RGB standardization (subject to float32 rounding), then uses the
evaluation code to center valid XYZ positions without scaling. For original
coordinates, append `--xyz-dir PATH` pointing to the unscrambled XYZ shards.
The command verifies source labels, counts and coordinates before using them.

Check the final paired accuracy, nonzero gradient counts and logit range.
The second pass explains its own predictions unless the run used a fixed target.
Compare variation at transition1 in both traces. This is a sample check only.
