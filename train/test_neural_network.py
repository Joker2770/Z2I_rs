import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime
import torch

from common import config
from neural_network import (
    NeuralNetWork,
    NeuralNetWorkWrapper,
    TransformerNeuralNetwork,
    build_network,
)


class NeuralNetworkArchitectureTests(unittest.TestCase):
    def test_default_architecture_remains_cnn(self):
        model = build_network(
            'cnn', num_layers=2, num_channels=16, n=5, action_size=25,
            input_channel_size=4, transformer_width=64, transformer_layers=2,
            transformer_heads=4, transformer_ff_multiplier=4,
        )
        self.assertIsInstance(model, NeuralNetWork)

    def test_transformer_training_outputs_and_gradients(self):
        model = build_network(
            'transformer', num_layers=2, num_channels=16, n=5, action_size=25,
            input_channel_size=4, transformer_width=32, transformer_layers=2,
            transformer_heads=4, transformer_ff_multiplier=2,
        )
        self.assertIsInstance(model, TransformerNeuralNetwork)
        inputs = torch.randn(3, 4, 5, 5)
        log_policy, value = model(inputs)
        self.assertEqual(tuple(log_policy.shape), (3, 25))
        self.assertEqual(tuple(value.shape), (3, 1))
        self.assertTrue(torch.allclose(torch.logsumexp(log_policy, dim=1), torch.zeros(3), atol=1e-6))

        (log_policy.square().mean() + value.square().mean()).backward()
        self.assertIsNotNone(model.blocks[0].qkv.weight.grad)
        self.assertTrue(torch.isfinite(model.blocks[0].qkv.weight.grad).all())

    def test_checkpoint_architecture_mismatch_is_rejected(self):
        with patch.dict(config, {'train_use_gpu': False, 'architecture': 'cnn'}):
            cnn = NeuralNetWorkWrapper(
                lr=1e-3, l2=0.0, num_layers=2, num_channels=16, n=5, action_size=25,
                architecture='cnn',
            )
            transformer = NeuralNetWorkWrapper(
                lr=1e-3, l2=0.0, num_layers=2, num_channels=16, n=5, action_size=25,
                architecture='transformer',
            )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'cnn.pkl'
            torch.save({
                'architecture': 'cnn',
                'network': cnn.neural_network.state_dict(),
                'optim': cnn.optim.state_dict(),
            }, checkpoint)
            with self.assertRaisesRegex(ValueError, 'separate model lineage'):
                transformer.load_model(str(checkpoint.with_suffix('')))
            cnn.load_model(str(checkpoint.with_suffix('')))

    def test_transformer_checkpoint_rejects_attention_head_mismatch(self):
        test_config = {
            'train_use_gpu': False,
            'architecture': 'transformer',
            'transformer_width': 32,
            'transformer_layers': 1,
            'transformer_heads': 4,
            'transformer_ff_multiplier': 2,
        }
        with patch.dict(config, test_config):
            source = NeuralNetWorkWrapper(
                lr=1e-3, l2=0.0, num_layers=2, num_channels=16, n=5, action_size=25,
            )
            with tempfile.TemporaryDirectory() as directory:
                prefix = str(Path(directory) / 'transformer')
                source.save_model(prefix)

                config['transformer_heads'] = 2
                incompatible = NeuralNetWorkWrapper(
                    lr=1e-3, l2=0.0, num_layers=2, num_channels=16, n=5, action_size=25,
                )
                with self.assertRaisesRegex(ValueError, 'differs for heads'):
                    incompatible.load_model(prefix)

    def test_transformer_onnx_export_supports_dynamic_batch(self):
        torch.manual_seed(7)
        model = TransformerNeuralNetwork(
            n=5, action_size=25, input_channel_size=4, width=32, layers=1,
            heads=4, ff_multiplier=2,
        ).eval()
        sample = torch.randn(2, 4, 5, 5)
        with torch.no_grad():
            expected = model(sample)

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / 'transformer.onnx'
            torch.onnx.export(
                model,
                sample[:1],
                str(model_path),
                input_names=['board'],
                output_names=['P', 'V'],
                dynamic_axes={'board': {0: 'batch'}, 'P': {0: 'batch'}, 'V': {0: 'batch'}},
                opset_version=17,
                dynamo=False,
            )
            session = onnxruntime.InferenceSession(
                str(model_path), providers=['CPUExecutionProvider']
            )
            actual = session.run(['P', 'V'], {'board': sample.numpy()})

        np.testing.assert_allclose(actual[0], expected[0].numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(actual[1], expected[1].numpy(), rtol=1e-4, atol=1e-5)

    def test_wrapper_trains_and_exports_transformer_checkpoint(self):
        test_config = {
            'train_use_gpu': False,
            'architecture': 'transformer',
            'transformer_width': 32,
            'transformer_layers': 1,
            'transformer_heads': 4,
            'transformer_ff_multiplier': 2,
        }
        with patch.dict(config, test_config):
            wrapper = NeuralNetWorkWrapper(
                lr=1e-3, l2=0.0, num_layers=2, num_channels=16, n=5, action_size=25,
            )
            sample = (
                np.zeros((5, 5), dtype=np.int32),
                -1,
                1,
                np.full(25, 1 / 25, dtype=np.float32),
                1,
            )
            wrapper.train([sample], batch_size=1, epochs=1)

            with tempfile.TemporaryDirectory() as directory:
                prefix = str(Path(directory) / 'candidate')
                wrapper.save_model(prefix)
                resumed = NeuralNetWorkWrapper(
                    lr=1e-3, l2=0.0, num_layers=2, num_channels=16, n=5, action_size=25,
                )
                resumed.load_model(prefix)
                resumed.train([sample], batch_size=1, epochs=1)
                resumed.save_model(prefix)
                session = onnxruntime.InferenceSession(
                    prefix + '.onnx', providers=['CPUExecutionProvider']
                )
                board = resumed._data_convert(
                    [sample[0]], [sample[1]], [sample[2]]
                ).numpy()
                policy, value = session.run(['P', 'V'], {'board': board})

        self.assertEqual(policy.shape, (1, 25))
        self.assertEqual(value.shape, (1, 1))
        self.assertTrue(np.isfinite(policy).all())
        self.assertTrue(np.isfinite(value).all())


if __name__ == '__main__':
    unittest.main()
