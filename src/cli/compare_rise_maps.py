"""Compare saved rise maps from benchmark output directories."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

BENCHMARK = Path('/project_antwerp/MD_DL_DPP8-9/output/benchmark/SCNN/rise')
REFERENCE = BENCHMARK / 'p64/val/rise'
CANDIDATES = [BENCHMARK / f'p{size}/val/rise' for size in (8, 32, 128)]
ATOL = 1e-6
RTOL = 1e-4


def main():
    reference_files = sorted((REFERENCE / 'saliency_maps').glob('shard_*.safetensors'))
    if not reference_files:
        raise FileNotFoundError(f'No map shards found in {REFERENCE / "saliency_maps"}')
    reference_settings = json.loads((REFERENCE / 'settings.json').read_text())
    failed = False
    for candidate in CANDIDATES:
        settings = json.loads((candidate / 'settings.json').read_text())
        for key in ('method', 'target', 'baseline', 'baseline_seed', 'rgb_histogram', 'rise', 'provenance'):
            if settings.get(key) != reference_settings.get(key):
                raise ValueError(f'{candidate}: settings differ for {key}')
        candidate_files = sorted((candidate / 'saliency_maps').glob('shard_*.safetensors'))
        if [p.name for p in candidate_files] != [p.name for p in reference_files]:
            raise ValueError(f'{candidate}: shard files do not match reference')
        max_diff = 0.0
        sum_diff = 0.0
        elements = frames = mismatches = 0
        for ref_path, candidate_path in zip(reference_files, candidate_files, strict=True):
            ref, other = load_file(str(ref_path)), load_file(str(candidate_path))
            for key in ('source_index', 'index_in_file', 'image_sha256', 'labels', 'num_atoms', 'targets'):
                if key not in ref or key not in other or not torch.equal(ref[key], other[key]):
                    raise ValueError(f'{candidate_path}: frame identity differs for {key}')
            a, b = ref['rise'], other['rise']
            if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f'{candidate_path}: invalid map shape or non-finite values')
            difference = (a.double() - b.double()).abs()
            max_diff = max(max_diff, difference.max().item())
            sum_diff += difference.sum().item()
            elements += difference.numel()
            frames += a.shape[0]
            mismatches += (~torch.isclose(a.double(), b.double(), atol=ATOL, rtol=RTOL)).sum().item()
        failed |= mismatches > 0
        print(f'{candidate}: frames={frames}, max_abs_diff={max_diff:.8g}, '
              f'mean_abs_diff={sum_diff / elements:.8g}, '
              f'outside_tolerance={mismatches}/{elements}, '
              f'{"PASS" if mismatches == 0 else "FAIL"}')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
