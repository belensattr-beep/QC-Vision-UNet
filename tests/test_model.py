import unittest

import torch
from torch import nn

from src.losses import BCEDice
from src.model import UNet


class ModelChecks(unittest.TestCase):
    def test_parameter_counts(self):
        for base, expected in ((16, 1_942_467), (8, 486_499)):
            model = UNet(base=base)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            self.assertEqual(len(model.encoder), 4)
            self.assertEqual(len(model.decoder), 4)
            self.assertEqual(model.neck[-1].p, 0.2)
            self.assertFalse(any(isinstance(layer, nn.Sigmoid) for layer in model.modules()))

    def test_one_technical_optimizer_step(self):
        # El tensor verifica el autograd de la red, sin fotos ni resultados de inspección.
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        model = UNet(base=8, group_norm=True)
        photos = torch.zeros(1, 2, 32, 32)
        masks = torch.zeros(1, 3, 32, 32)
        masks[0, 2, 10, 10] = 1
        before = model.head.bias.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loss = BCEDice(torch.ones(3))(model(photos), masks)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.head.bias))

    def test_symbolic_shapes_and_gradient_graph(self):
        # El dispositivo meta representa formas y tipos sin almacenar valores.
        for channels, base, group_norm in ((2, 16, False), (1, 8, True)):
            with self.subTest(channels=channels):
                with torch.device("meta"):
                    model = UNet(channels, base, group_norm)
                    logits = model(torch.empty(1, channels, 256, 256))
                    self.assertEqual(logits.shape, (1, 3, 256, 256))
                    loss = BCEDice(torch.empty(3))(logits, torch.empty_like(logits))
                    self.assertEqual(loss.shape, ())
                    gradients = torch.autograd.grad(loss, tuple(model.parameters()))
                    self.assertTrue(all(g.shape == p.shape for g, p in zip(gradients, model.parameters())))

