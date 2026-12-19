import unittest

import torch
from PIL import Image

from infer_plan import decode, prepare
from models.ops.modules.ms_deform_attn import MSDeformAttn


class InferenceTest(unittest.TestCase):
    def test_coordinates_and_openings(self):
        tensor, offset, scale = prepare(Image.new("RGB", (200, 100)), 100)
        self.assertEqual(offset, (0, 25))
        self.assertEqual(tuple(tensor.shape), (3, 100, 100))
        self.assertTrue((tensor[:, 0, :] == 1).all())
        tokens = [[0, 0.25], [0.5, 0.25], [0.5, 0.5], 1, [0, 0.25], [0.5, 0.25], 2]
        logits = torch.zeros(1, len(tokens), 12)
        logits[0, :2, 4] = 1
        logits[0, 4:6, 9] = 1
        shapes = decode({"gen_out": [tokens], "pred_room_logits": logits}, 100, offset, scale, (200, 100))
        self.assertEqual(shapes[0], {"label": "Bath", "points": [[0, 0], [100, 0], [100, 50]]})
        self.assertEqual(shapes[1], {"label": "Window", "points": [[0, 0], [100, 0]]})

    def test_transparency_and_padding(self):
        image = Image.new("RGBA", (200, 100))
        tensor, offset, scale = prepare(image, 100)
        self.assertTrue((tensor == 1).all())
        tokens = [[0, 0], [0, 0.1], 1, [0.5, 0.5], [0.5, 1], 2]
        logits = torch.zeros(1, len(tokens), 12)
        logits[0, :, 10] = 1
        shapes = decode({"gen_out": [tokens], "pred_room_logits": logits}, 100, offset, scale, image.size)
        self.assertEqual(shapes, [{"label": "Door", "points": [[100, 50], [100, 99]]}])

    @torch.inference_mode()
    def test_attention(self):
        torch.manual_seed(42)
        layer = MSDeformAttn(d_model=8, n_levels=2, n_heads=2, n_points=2).eval()
        inputs = [torch.rand(1, 3, 8), torch.rand(1, 3, 2, 2), torch.rand(1, 5, 8),
                  torch.tensor([[2, 2], [1, 1]]), torch.tensor([0, 4])]
        cpu = layer(*inputs)
        self.assertEqual(tuple(cpu.shape), (1, 3, 8))
        self.assertTrue(cpu.isfinite().all())
        if torch.backends.mps.is_available():
            mps = layer.to("mps")(*(t.to("mps") for t in inputs))
            torch.testing.assert_close(mps.cpu(), cpu, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
