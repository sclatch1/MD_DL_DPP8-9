"""Small CPU checks using real Captum, saved RGB batches and a known linear logit."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from src.interpretability import layer_randomization as ir
from src.interpretability.results import load_rows
from src.models.SCNN import SCNN

from . import experiment
from .__main__ import main
from .metrics import IG, converged, diagnostics, summarize
from .sampling import validation_sample


def linear_logits(self, x):
    return x.flatten(1).mean(1, keepdim=True) * x.new_tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / 'out'
        directory = self.root / 'val'
        directory.mkdir()
        gen = torch.Generator().manual_seed(7)
        for i in range(2):
            images = torch.rand(5, 3, 168, 168, generator=gen)
            images.flatten(2)[:, :, 3200:] = 0
            save_file(
                {'images': images, 'labels': torch.arange(5), 'num_atoms': torch.full((5,), 3200)},
                directory / f'batch{i}.safetensors',
                metadata={'source_shard': f'val_shard_{i}', 'normalize': 'true', 'channel_stats': '{}'},
            )
        path = self.root / 'histogram.safetensors'
        save_file(
            {'counts': torch.ones(2, 2, 2, dtype=torch.long), 'minimum': -torch.ones(3), 'maximum': torch.zeros(3)},
            path,
            metadata={'source_xyz': 'scrambled', 'channel_stats': '{}', 'atoms_by_split': '{"train": 10}'},
        )
        self.args = [
            '--model',
            'scnn',
            '--checkpoint',
            str(self.root / 'fake.pth'),
            '--device',
            'cpu',
            '--image-dir',
            str(self.root),
            '--rgb-histogram',
            str(path),
            '--output-dir',
            str(self.output),
            '--frames-per-class',
            '2',
            '--check-per-class',
            '1',
            '--steps',
            '3',
            '2',
            '--reference-steps',
            '4',
            '--batch-sizes',
            '2',
            '--max-shard-hours',
            '100',
            '--sensitivity-seeds',
            '42',
            '43',
        ]

    def run_tuning(self, *extra):
        with (
            patch.object(ir, 'load_model', return_value=SCNN(input_size=16).eval()),
            patch.object(SCNN, 'forward', linear_logits),
        ):
            main([*self.args, *extra])
        return json.loads((self.output / 'summary.json').read_text())

    def test_paired_sampling_and_selection(self):
        a = validation_sample(self.root, 2, 42)
        b = validation_sample(self.root, 2, 42)
        self.assertEqual([s['label'] for s in a], list(range(5)) * 2)
        self.assertEqual([s['source_shard'] for s in a], [s['source_shard'] for s in b])
        self.assertEqual(len({(s['source_shard'], s['source_index']) for s in a}), 10)
        report = self.run_tuning()
        self.assertEqual(report['selected_steps'], 2)
        self.assertTrue(report['reference_converged'])
        self.assertTrue(report['reset_converged'])
        self.assertEqual(len(report['runs']['seed_43']['class_rankings']), 5)
        self.assertNotIn('seed_42', report['runs'])
        for name in ('convergence.png', 'stability.png'):
            self.assertTrue((self.output / name).is_file())
        ref = load_rows(self.output / 'reference.safetensors')
        rows = load_rows(self.output / 'steps_2.safetensors')
        self.assertEqual([r['target'] for r in rows], [4] * 10)
        self.assertEqual([r['logit_gap'] for r in rows], [r['logit_gap'] for r in ref])
        self.assertAlmostEqual(rows[0]['top_1pct_overlap'], 1.0)

    def test_expensive_candidates_discarded_after_pilot(self):
        report = self.run_tuning('--max-shard-hours', '0.000001')
        self.assertIsNone(report['selected_steps'])
        self.assertEqual(report['runs']['reference']['measured_frames'], 5)
        self.assertNotIn('reference_check', report['runs'])
        for name in ('steps_2', 'steps_3'):
            self.assertEqual(report['runs'][name]['measured_frames'], 5)
            self.assertEqual(report['runs'][name]['status'], 'projected shard over budget')
            self.assertFalse((self.output / f'{name}.safetensors').exists())

    def test_expired_budget_runs_no_ig(self):
        with patch.object(experiment, 'explain') as explain:
            report = self.run_tuning('--max-minutes', '0.000000001')
        explain.assert_not_called()
        self.assertIsNone(report['selected_steps'])

    def test_batch_oom_and_slow_candidate_do_not_block_remaining_settings(self):
        clock = [0.0]
        original = experiment.explain

        def timed(model, sample, baseline, steps, batch, device):
            if batch > 1:
                raise torch.OutOfMemoryError()
            clock[0] += 1.0 if steps == 2 else 0.01
            return original(model, sample, baseline, steps, batch, device)

        with (
            patch.object(experiment, 'explain', side_effect=timed),
            patch.object(experiment, 'perf_counter', side_effect=lambda: clock[0]),
            patch('src.cli.ig_tuning.__main__.perf_counter', return_value=0.0),
        ):
            report = self.run_tuning('--max-config-minutes', '0.12', '--skip-reset', '--sensitivity-seeds')
        self.assertEqual(report['batch_size'], 1)
        self.assertEqual(report['batch_trials'][1]['status'], 'out of memory')
        self.assertEqual(report['runs']['steps_2']['status'], 'projected tuning time over budget')
        self.assertEqual(report['selected_steps'], 3)

    def test_reference_cost_reduces_all_candidates_equally(self):
        clock = [0.0]
        original = experiment.explain

        def timed(model, sample, baseline, steps, batch, device):
            clock[0] += 1.0 if steps == 4 else 0.01
            return original(model, sample, baseline, steps, batch, device)

        with (
            patch.object(experiment, 'explain', side_effect=timed),
            patch.object(experiment, 'perf_counter', side_effect=lambda: clock[0]),
            patch('src.cli.ig_tuning.__main__.perf_counter', return_value=0.0),
        ):
            report = self.run_tuning('--max-config-minutes', '0.15', '--skip-reset', '--sensitivity-seeds')
        self.assertEqual(report['frames_per_class'], 1)
        for name in ('reference', 'steps_2', 'steps_3'):
            rows = load_rows(self.output / f'{name}.safetensors')
            self.assertEqual([r['label'] for r in rows], list(range(5)))

    def test_failed_reference_cannot_select(self):
        original = experiment.explain

        def inaccurate(model, sample, baseline, steps, batch, device):
            result = original(model, sample, baseline, steps, batch, device)
            if steps == 8:
                result.maps['ig_convergence_delta'].fill_(100.0)
            return result

        with patch.object(experiment, 'explain', side_effect=inaccurate):
            report = self.run_tuning()
        self.assertFalse(report['reference_converged'])
        self.assertIsNone(report['selected_steps'])

    def test_undefined_metrics_and_near_zero_gap(self):
        maps = {IG: torch.ones(1, 3, 2, 2), 'ig_convergence_delta': torch.tensor([0.05])}
        result = ir.Explanation(torch.zeros(1, 5), 1, maps)
        sample = {'source_shard': 'val', 'source_index': 0, 'label': 0, 'num_atoms': 3}
        row = diagnostics(result, sample, 0.0, result)
        summary = summarize([row])
        self.assertEqual(summary['near_zero_count'], 1)
        self.assertAlmostEqual(summary['near_zero_max_abs_delta'], 0.05)
        self.assertIsNone(summary['median_error_pct'])
        self.assertFalse(converged(summary))
        self.assertFalse(converged(summarize([diagnostics(result, sample, 10.0, result)])))
