import os
import torch
import torch.nn as nn
from model import ConditionalVAE

class DecoderWrapper(nn.Module):
    def __init__(self, cvae):
        super().__init__()
        self.cvae = cvae

    def forward(self, z, labels):
        return self.cvae.decode(z, labels)

def export():
    os.makedirs("docs", exist_ok=True)
    cvae = ConditionalVAE(latent_dim=8, num_classes=3, enforce_symmetry=True)
    cvae.load_state_dict(torch.load("checkpoints/pixelforge_emoji_128.pth", map_location="cpu"))
    cvae.eval()

    wrapper = DecoderWrapper(cvae)
    dummy_z = torch.randn(1, 8)
    dummy_label = torch.tensor([0], dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (dummy_z, dummy_label),
        "docs/pixelforge_decoder.onnx",
        input_names=["z", "label"],
        output_names=["output"],
        dynamic_axes={"z": {0: "batch"}, "label": {0: "batch"}, "output": {0: "batch"}},
        opset_version=14
    )
    print("Esportato con successo in docs/pixelforge_decoder.onnx!")

if __name__ == "__main__":
    export()
