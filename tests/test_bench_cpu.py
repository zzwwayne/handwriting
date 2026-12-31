import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training environment")
class CpuExperiment(unittest.TestCase):
    def test_models(self):
        import torch

        from training.baselines import model
        from bench_cpu import objective

        torch.set_num_threads(2)
        for name in ["unet", "enet", "fastscnn", "ours", "original"]:
            with self.subTest(name=name):
                net = model(name).cpu()
                y = net(torch.rand(2, 3, 128, 128))
                self.assertEqual(y.shape, (2, 1, 128, 128))
                loss = objective(y, torch.zeros_like(y))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in net.parameters()))
                del net, loss, y

    def test_extra_models(self):
        import torch

        from training import extra_models
        from training.baselines import model
        from bench_cpu import objective
        from training.prepare_references import ROOT, SOURCES

        if not all((ROOT / f"{key}.py").exists() for key, *_ in SOURCES):
            self.skipTest("Run python -m training.prepare_references first")
        torch.set_num_threads(2)
        for name in extra_models.NAMES:
            with self.subTest(name=name):
                net = model(name).cpu().to(memory_format=torch.channels_last)
                x = torch.rand(2, 3, 128, 128).contiguous(
                    memory_format=torch.channels_last
                )
                y = net(x)
                self.assertEqual(y.shape, (2, 1, 128, 128))
                loss = objective(y, torch.ones_like(y))
                loss.backward()
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in net.parameters()
                    )
                )
                with torch.no_grad():
                    z = net.eval()(torch.rand(1, 3, 192, 320))
                    self.assertEqual(z.shape, (1, 1, 192, 320))
                    self.assertTrue(torch.isfinite(z).all())

    def test_counts(self):
        from bench_cpu import metrics

        result = metrics(6, 8, 12)
        self.assertAlmostEqual(result["precision"], 0.75)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["iou"], 6 / 14)
        self.assertAlmostEqual(result["f1"], 0.6)
        self.assertEqual(metrics(0, 0, 10)["f1"], 0)
