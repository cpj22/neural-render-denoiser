"""Gradio web demo: pick a noisy render, show noisy | ours | OIDN | clean side by side.

Run from the repository root:
  python -m app.app --checkpoint checkpoints/unet-v2/best.pt --data data/npz --manifest data/splits.json

Options:
  --split test      which split's scenes to offer (default: test, never seen in training)
  --limit 40        how many scenes to list in the dropdown
  --share           also create a temporary public link (gradio.live) for sharing
"""

import argparse
from pathlib import Path
import time

import gradio as gr
import numpy as np
import torch

from src.dataset import DenoisingDataset, read_splits, scene_files
from src.metrics import image_scores, tonemap
from src.model import load_model
from src.train import choose_device


def to_uint8(display_rgb):
    return (np.clip(display_rgb, 0, 1) * 255).round().astype(np.uint8)


def zoom(display_rgb, factor):
    """Nearest-neighbour upscale so small renders are easy to inspect."""
    return np.repeat(np.repeat(display_rgb, factor, axis=0), factor, axis=1)


class Denoiser:
    def __init__(self, checkpoint, files, device):
        self.device = device
        self.model = load_model(checkpoint, device)
        use_aux = self.model.config["in_channels"] == 9
        self.dataset = DenoisingDataset(files, use_aux=use_aux)
        self.names = [Path(f).stem for f in files]

    def run(self, name):
        item = self.dataset[self.names.index(name)]
        inputs = item["input"].unsqueeze(0).to(self.device)
        with torch.inference_mode():
            started = time.perf_counter()
            log_rgb = self.model(inputs)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - started) * 1000
        ours = torch.expm1(log_rgb.clamp_min(0))[0].permute(1, 2, 0).cpu().numpy()
        frames = {
            "noisy": tonemap(item["noisy"].permute(1, 2, 0).numpy()),
            "ours": tonemap(ours),
            "oidn": tonemap(item["oidn"].permute(1, 2, 0).numpy()),
            "clean": tonemap(item["clean"].permute(1, 2, 0).numpy()),
        }
        scores = {k: image_scores(frames[k], frames["clean"]) for k in ("noisy", "ours", "oidn")}
        factor = max(1, 512 // frames["clean"].shape[0])
        images = [to_uint8(zoom(frames[k], factor)) for k in ("noisy", "ours", "oidn", "clean")]
        table = [[label, f"{scores[k]['psnr']:.2f}", f"{scores[k]['ssim']:.4f}"]
                 for label, k in (("Noisy input (4 samples)", "noisy"),
                                  ("Our model", "ours"),
                                  ("Blender OIDN", "oidn"))]
        return (*images, table, f"Our model ran in {ms:.1f} ms on {self.device.type.upper()}.")


def build_ui(denoiser):
    with gr.Blocks(title="Neural Render Denoiser") as demo:
        gr.Markdown(
            "# Neural Render Denoiser\n"
            "Path-traced renders are grainy unless you spend minutes per frame. "
            "Pick a scene: the network cleans a fast **4-sample** render and you can compare it "
            "with Blender's own denoiser (OIDN) and the slow **512-sample** reference. "
            "These scenes were held out from training."
        )
        with gr.Row():
            scene = gr.Dropdown(denoiser.names, value=denoiser.names[0], label="Scene")
            button = gr.Button("Denoise", variant="primary")
        with gr.Row():
            noisy = gr.Image(label="Noisy input (4 samples)", type="numpy")
            ours = gr.Image(label="Our model", type="numpy")
        with gr.Row():
            oidn = gr.Image(label="Blender OIDN (baseline)", type="numpy")
            clean = gr.Image(label="Reference (512 samples)", type="numpy")
        scores = gr.Dataframe(headers=["Method", "PSNR vs reference (dB, higher is better)",
                                       "SSIM (higher is better)"], interactive=False)
        timing = gr.Markdown()
        outputs = [noisy, ours, oidn, clean, scores, timing]
        button.click(denoiser.run, inputs=scene, outputs=outputs)
        scene.change(denoiser.run, inputs=scene, outputs=outputs)
        demo.load(denoiser.run, inputs=scene, outputs=outputs)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/npz")
    parser.add_argument("--manifest", help="Split manifest; if omitted, every scene in --data is listed")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    files = (read_splits(args.data, args.manifest)[args.split] if args.manifest
             else scene_files(args.data))[:args.limit]
    denoiser = Denoiser(args.checkpoint, files, choose_device(args.device))
    build_ui(denoiser).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
