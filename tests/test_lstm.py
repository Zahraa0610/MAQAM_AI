"""Notebook 06: causal windows, split guards, gradients and actual tiny training."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src import ngram as N
from src import taqasim_preprocessing as P
from src.lstm_model import ModelConfig, MaqamLSTM, generate, save_checkpoint, load_checkpoint
from src import lstm_training as L

VOCAB = P.build_vocabulary({0, 2})
A, B = VOCAB['N:+0:d3'], VOCAB['N:+2:d3']


def performance(pid, split='train', maqam='Rast'):
    ids = [A, B, A, B]
    return {'performance_id': pid, 'split': split, 'maqam': maqam,
            'dataset_group': 'Rami', 'token_ids': ids}


def dataset(split='train'):
    performances = [performance(split, split)]
    return L.FrozenExamples(performances, list(P.iter_examples(performances, VOCAB)),
                            VOCAB, split, {split})


def model():
    L.seed_everything(42, 2)
    return MaqamLSTM(ModelConfig(vocab_size=len(VOCAB), pad_id=VOCAB[P.PAD],
                                 bos_id=VOCAB[P.BOS], token_dim=8, hidden_dim=12, dropout=0.2))


class ModelTests(unittest.TestCase):
    def test_shapes_and_invalid_lengths(self):
        m = model().eval()
        x = torch.tensor([[A, B], [B, 0]])
        self.assertEqual(m(x, torch.tensor([2, 1]), torch.tensor([0, 1])).shape, (2, len(VOCAB)))
        self.assertEqual(m.sequence_logits(x, torch.tensor([0, 1])).shape, (2, 2, len(VOCAB)))
        with self.assertRaises(ValueError):
            m(x, torch.tensor([0, 1]), torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            m(torch.zeros((1, 65), dtype=torch.long), torch.tensor([65]), torch.tensor([0]))

    def test_maqam_conditioning_and_gradients(self):
        m = model().eval()
        x = torch.tensor([[A, B], [A, B]])
        y = m(x, torch.tensor([2, 2]), torch.tensor([0, 1]))
        self.assertFalse(torch.allclose(y[0], y[1]))
        torch.nn.functional.cross_entropy(y, torch.tensor([A, B])).backward()
        for parameter in (m.token_embedding.weight, m.maqam_embedding.weight,
                          m.lstm.weight_ih_l0, m.projection.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_right_padding_does_not_change_valid_output_or_pad_embedding(self):
        m = model().eval()
        short = m(torch.tensor([[A, B]]), torch.tensor([2]), torch.tensor([0]))
        padded = m(torch.tensor([[A, B, 0, 0]]), torch.tensor([2]), torch.tensor([0]))
        torch.testing.assert_close(short, padded)
        loss = torch.nn.functional.cross_entropy(padded, torch.tensor([A]), ignore_index=0)
        loss.backward()
        self.assertEqual(m.token_embedding.weight.grad[0].abs().sum().item(), 0)
        self.assertTrue((short[:, [VOCAB[P.PAD], VOCAB[P.BOS]]] < -1e8).all())

    def test_unidirectional_no_future_leakage(self):
        m = model().eval()
        first = m.sequence_logits(torch.tensor([[A, B, A, A]]), torch.tensor([0]))
        changed = m.sequence_logits(torch.tensor([[A, B, B, B]]), torch.tensor([0]))
        torch.testing.assert_close(first[:, :2], changed[:, :2])

    def test_seed_reproduces_parameters(self):
        a, b = model(), model()
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_checkpoint_roundtrip_and_vocabulary_guard(self):
        m = model().eval()
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(m, Path(directory) / 'best.pt', {'vocabulary_sha256': 'known'})
            loaded, metadata = load_checkpoint(path, expected_vocabulary_sha256='known')
            x, lengths, maqams = torch.tensor([[A, B]]), torch.tensor([2]), torch.tensor([0])
            torch.testing.assert_close(m(x, lengths, maqams), loaded(x, lengths, maqams), rtol=0, atol=0)
            self.assertEqual(metadata['vocabulary_sha256'], 'known')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                load_checkpoint(path, expected_vocabulary_sha256='other')


class DataAndTrainingTests(unittest.TestCase):
    def test_exact_causal_contexts_and_eos(self):
        data = dataset()
        self.assertEqual(data.contexts[0, 0].item(), VOCAB[P.BOS])
        self.assertEqual(data.targets[0].item(), A)
        self.assertEqual(data.targets[-1].item(), VOCAB[P.EOS])
        self.assertEqual(data.contexts[2, :3].tolist(), [VOCAB[P.BOS], A, B])
        self.assertEqual(data.targets[2].item(), A)

    def test_reject_held_out_training_performances_even_if_examples_relabelled(self):
        for split in ('validation', 'test'):
            p = performance('held', split)
            examples = list(P.iter_examples([p], VOCAB))
            for e in examples:
                e['split'] = 'train'
            with self.assertRaisesRegex(ValueError, 'Non-training'):
                L.FrozenExamples([p], examples, VOCAB, 'train', {'held'})
        p = performance('held')
        with self.assertRaisesRegex(ValueError, 'membership'):
            L.FrozenExamples([p], list(P.iter_examples([p], VOCAB)), VOCAB, 'train', {'approved'})
        with self.assertRaises(ValueError):
            dataset('test')

    def test_reject_tampered_reference_and_future_context(self):
        p = performance('train')
        original = list(P.iter_examples([p], VOCAB))
        for field, value in [('target_id', B), ('context_start', 1), ('target_position', 3),
                             ('performance_id', 'held'), ('maqam_id', 0)]:
            e = copy.deepcopy(original)
            e[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                L.FrozenExamples([p], e, VOCAB, 'train', {'train'})

    def test_train_rejects_validation_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                L.train_model(model(), dataset('validation'), dataset('validation'), directory,
                              L.TrainingConfig(max_epochs=1), 'test')

    def test_tiny_training_is_reproducible_and_best_checkpoint_reloaded(self):
        train, validation = dataset(), dataset('validation')
        original = train.contexts.clone()
        histories, outputs = [], []
        with tempfile.TemporaryDirectory() as directory:
            for run in ('a', 'b'):
                m, history, metadata = L.train_model(
                    model(), train, validation, Path(directory) / run,
                    L.TrainingConfig(max_epochs=2, batch_size=3, threads=2), 'synthetic')
                self.assertEqual(metadata['training_ids'], ['train'])
                self.assertEqual(metadata['epoch'], min(history, key=lambda r: r['validation_nll'])['epoch'])
                outputs.append(L.evaluate(m, validation))
                histories.append([{k: v for k, v in row.items() if k != 'seconds'} for row in history])
        self.assertEqual(histories[0], histories[1])
        self.assertEqual(outputs[0], outputs[1])
        torch.testing.assert_close(original, train.contexts)

    def test_early_stopping_restores_best_rather_than_last_epoch(self):
        # Prescribed validation degradation verifies stopping independently of
        # whether this tiny synthetic melody happens to overfit in three epochs.
        with tempfile.TemporaryDirectory() as directory, patch.object(
                L, 'evaluate', side_effect=[1.0, 0.9, 0.8, 1.0, 0.7, 1.1]):
            _, history, metadata = L.train_model(
                model(), dataset(), dataset('validation'), directory,
                L.TrainingConfig(max_epochs=5, patience=2, batch_size=3, threads=2), 'synthetic')
        self.assertEqual(len(history), 3)
        self.assertEqual(metadata['epoch'], 1)
        self.assertEqual(metadata['validation_nll'], 0.9)

    def test_full_epoch_state_resumes_exactly_after_interruption(self):
        config = L.TrainingConfig(max_epochs=2, batch_size=3, threads=2)
        training, validation = dataset(), dataset('validation')
        original_evaluate = L.evaluate
        calls = 0

        def interrupt_on_second_epoch(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError('simulated interruption')
            return original_evaluate(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            full, full_history, _ = L.train_model(model(), training, validation,
                                                 Path(directory) / 'full', config, 'synthetic')
            interrupted = Path(directory) / 'interrupted'
            with patch.object(L, 'evaluate', side_effect=interrupt_on_second_epoch):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    L.train_model(model(), training, validation, interrupted, config, 'synthetic')
            resumed, history, _ = L.train_model(model(), training, validation, interrupted,
                                                config, 'synthetic', resume=True)
            for a, b in zip(full.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual([{k: v for k, v in r.items() if k != 'seconds'} for r in history],
                             [{k: v for k, v in r.items() if k != 'seconds'} for r in full_history])

    def test_frozen_inputs_unchanged_after_loading_and_inference(self):
        root = Path(__file__).resolve().parents[1]
        before = L.snapshot_inputs(root)
        data = L.load_frozen_data(root)
        self.assertEqual(len(data['train']), 90571)
        self.assertEqual(len(data['validation']), 11835)
        self.assertFalse(data['train'].authorized_ids & data['validation'].authorized_ids)
        m = MaqamLSTM(ModelConfig()).eval()
        x, lengths, maqams, _, _ = next(iter(L.make_loader(data['validation'], 2)))
        with torch.no_grad():
            self.assertEqual(m(x, lengths, maqams).shape, (2, 374))
        self.assertEqual(before, L.snapshot_inputs(root))

    def test_macro_metrics_equal_performance_weighting(self):
        rows = [{'performance_id': pid, 'maqam': 'Rast', 'dataset_group': 'Rami',
                 'nll': loss, 'correct': loss == 0, 'top5': True}
                for pid, loss in [('a', 0), ('a', 0), ('b', np.log(4))]]
        results = L.grouped_metrics(rows)
        token = next(r for r in results if r['group'] == 'all' and r['weighting'] == 'token')
        macro = next(r for r in results if r['group'] == 'all' and r['weighting'] == 'performance')
        self.assertAlmostEqual(token['cross_entropy_bits'], 2 / 3)
        self.assertAlmostEqual(macro['cross_entropy_bits'], 1)
        self.assertAlmostEqual(macro['perplexity'], 2)


class GenerationTests(unittest.TestCase):
    def test_generation_caps_history_and_preserves_prompt(self):
        m = model()
        prompt = [A, B] * 50
        original = prompt.copy()
        with patch.object(m, 'forward', wraps=m.forward) as forward:
            generate(m, prompt, 1, 3, VOCAB, N.task_rng(42, 'long'))
        self.assertTrue(all(call.args[0].shape == (1, 64) for call in forward.call_args_list))
        self.assertEqual(prompt, original)

    def test_validity_reproducibility_and_silence_policy(self):
        m = model()
        a = generate(m, [A, VOCAB['R:r1']], 1, 32, VOCAB, N.task_rng(42, 'task'))
        b = generate(m, [A, VOCAB['R:r1']], 1, 32, VOCAB, N.task_rng(42, 'task'))
        self.assertEqual(a, b)
        self.assertEqual(len(a['ids']), 32)
        allowed, silence, eos = N.generation_masks(VOCAB)
        self.assertTrue(all(allowed[i] and not eos[i] for i in a['ids']))
        self.assertFalse(any(silence[x] and silence[y] for x, y in zip([VOCAB['R:r1']] + a['ids'], a['ids'])))
        self.assertNotEqual(a['ids'], generate(m, [A], 1, 32, VOCAB, N.task_rng(43, 'task'))['ids'])

    def test_eos_terminates_free_generation_but_not_fixed_length(self):
        m = model()
        with torch.no_grad():
            m.projection.weight.zero_()
            m.projection.bias.zero_()
            m.projection.bias[VOCAB[P.EOS]] = 30
        free = generate(m, [A], 1, 32, VOCAB, N.task_rng(42, 't'), stop_at_eos=True)
        self.assertTrue(free['ended_with_eos'])
        self.assertEqual(free['ids'], [])
        fixed = generate(m, [A], 1, 16, VOCAB, N.task_rng(42, 't'))
        self.assertEqual(len(fixed['ids']), 16)
        self.assertGreater(fixed['mean_masked_eos_probability'], 0.99)

    def test_invalid_generation_arguments(self):
        m = model()
        for prompt, length, temperature in [([], 2, 1), ([0], 2, 1), ([A], -1, 1), ([A], 2, -1)]:
            with self.assertRaises(ValueError):
                generate(m, prompt, 0, length, VOCAB, N.task_rng(0, 't'), temperature)


class MusicalDiagnosticTests(unittest.TestCase):
    def test_boundary_leaps_and_prompt_register(self):
        stats = L.continuation_statistics(['N:+0:d3', 'N:+2:d3'],
                                         ['N:+14:d4', 'R:r1', 'N:+2:d3', P.BREAK])
        self.assertEqual(stats['pitch_range'], 12)
        self.assertEqual(stats['distinct_pitches'], 2)
        self.assertEqual(stats['large_leap_fraction'], 1)
        self.assertEqual(stats['outside_prompt_register_fraction'], 0.5)
        self.assertEqual(stats['rest_frequency'], 0.25)
        self.assertEqual(stats['break_frequency'], 0.25)
        self.assertEqual(stats['duration_bins'], {'d4': 1, 'd3': 1})


if __name__ == '__main__':
    unittest.main()
