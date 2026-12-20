"""Fine-tune Wan 2.1 T2V 1.3B on short clips with a single GPU.

Modes : train | sample | help
Run   :
    python -m tinyexp.examples.video_generation.wan21_lora_exp mode=help
    CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.video_generation.wan21_lora_exp output_root=/tmp/tinyexp-wan train_cfg.steps=30
    CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.video_generation.wan21_lora_exp output_root=/tmp/tinyexp-wan resume_from=/tmp/tinyexp-wan/wan21_lora_exp/last.ckpt train_cfg.steps=300
    CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample output_root=/tmp/tinyexp-wan
Env   : By default, train on four generated clips of a mint disc sliding across a dark background.
        For your own data, set video_cfg.manifest to a CSV with video,prompt columns. Video paths are relative
        to the CSV. Each clip is resized to the configured dimensions and must cover at least 17 frames at 16 fps
        by default. Use output_root or exp_name to keep different runs separate.
        train_cfg.steps is the total update count, including any steps restored via resume_from.
        If caption caching runs out of VRAM, use train_cfg.text_encoder_on_cpu=true.
        Use sample_cfg.prompt and optionally sample_cfg.adapter_path to sample an adapter in a fresh process.
Needs : tinyexp[video] and one BF16-capable CUDA GPU.
        With PyTorch 2.1 on Python 3.9 to 3.11, use NumPy 1.26.4, Diffusers 0.34.0, PEFT 0.15.0,
        Transformers 4.44.2, and Accelerate 1.10.1.
        First use downloads Wan-AI/Wan2.1-T2V-1.3B-Diffusers from Hugging Face. Set HF_HUB_OFFLINE=1 once cached.
        With a separate local copy, set model_cfg.model_id to its directory in every command.
        Reuse input caches and checkpoints only from runs you trust.
Out   : <output_root>/<exp_name>/{log.txt,inputs.pt,last.ckpt,pytorch_lora_weights.safetensors,base.mp4,lora.mp4}.
        inputs.pt caches video latents and prompt embeddings. The two MP4s use identical prompts and seeds.
"""

import csv
import os
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from tinyexp import TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.exp_mixins import CheckpointCfgMixin, LoggerCfgMixin
from tinyexp.utils import optional_imports

with optional_imports("video", "torch"):
    import torch

DEMO_PROMPT = "A flat mint-green disc slides from left to right over a dark navy background, fixed camera."
ADAPTER_FILE = "pytorch_lora_weights.safetensors"
MAX_TEXT_LENGTH = 512


def _pretrained_dtype(dtype: torch.dtype) -> dict[str, torch.dtype]:
    from diffusers import __version__
    from packaging.version import Version

    # Diffusers added the dtype keyword in 0.40. Python 3.9 still needs the older API.
    keyword = "dtype" if Version(__version__) >= Version("0.40.0") else "torch_dtype"
    return {keyword: dtype}


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    @dataclass
    class ModelCfg:
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        rank: int = 16

        def build_model(self, device: torch.device) -> torch.nn.Module:
            with optional_imports("video", "diffusers", "peft", "transformers"):
                from diffusers import WanTransformer3DModel
                from diffusers.training_utils import cast_training_params
                from huggingface_hub.constants import HF_HUB_OFFLINE
                from peft import LoraConfig

            model = WanTransformer3DModel.from_pretrained(
                self.model_id,
                subfolder="transformer",
                local_files_only=HF_HUB_OFFLINE,
                **_pretrained_dtype(torch.bfloat16),
            )
            model.requires_grad_(False)
            model.add_adapter(
                LoraConfig(r=self.rank, lora_alpha=self.rank, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
            )
            cast_training_params(model, dtype=torch.float32)
            model.enable_gradient_checkpointing()
            return model.to(device).train()

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class VideoCfg:
        manifest: str = ""
        width: int = 832
        height: int = 480
        frames: int = 17
        fps: int = 16

        def clips(self) -> list[tuple[Path, str]]:
            manifest = Path(self.manifest).resolve()
            with manifest.open(newline="", encoding="utf-8-sig") as stream:
                rows = csv.DictReader(stream)
                if not {"video", "prompt"}.issubset(rows.fieldnames or ()):
                    raise ValueError("video_cfg.manifest must have video,prompt columns")  # noqa: TRY003
                clips = []
                for row in rows:
                    video, prompt = (row["video"] or "").strip(), (row["prompt"] or "").strip()
                    if not video or not prompt:
                        raise ValueError(f"{manifest}:{rows.line_num} needs a video path and prompt")  # noqa: TRY003
                    clips.append(((manifest.parent / video).resolve(), prompt))
            if not clips:
                raise ValueError(f"No clips found in {manifest}")  # noqa: TRY003
            return clips

        def read_video(self, path: Path) -> torch.Tensor:
            import imageio.v2 as imageio

            with imageio.get_reader(str(path), format="FFMPEG", fps=self.fps, size=(self.width, self.height)) as reader:
                frames = list(islice(reader, self.frames))
            if len(frames) != self.frames:
                raise ValueError(f"{path} needs at least {self.frames} frames at {self.fps} fps")  # noqa: TRY003
            return torch.from_numpy(np.stack(frames))

        def demo_video(self, index: int) -> torch.Tensor:
            x = torch.arange(self.width).view(1, 1, -1)
            y = torch.arange(self.height).view(1, -1, 1)
            centers = torch.linspace(0.2, 0.8, self.frames).view(-1, 1, 1) * self.width
            radius = self.height * (0.08 + index * 0.01)
            disc = (x - centers).square() + (y - self.height * (0.35 + index * 0.1)).square() <= radius**2
            return torch.where(disc.unsqueeze(-1), torch.ByteTensor([133, 255, 190]), torch.ByteTensor([9, 17, 37]))

    video_cfg: VideoCfg = field(default_factory=VideoCfg)

    @dataclass
    class TrainCfg:
        steps: int = 300
        lr: float = 1e-4
        save_every: int = 50
        seed: int = 42
        text_encoder_on_cpu: bool = False

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class SampleCfg:
        prompt: str = DEMO_PROMPT
        adapter_path: str = ""
        steps: int = 40
        seed: int = 42

    sample_cfg: SampleCfg = field(default_factory=SampleCfg)

    def run(self) -> None:
        if self.mode not in {"train", "sample"}:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "sample", "help"))
        video = self.video_cfg
        if min(video.width, video.height) < 16 or video.width % 16 or video.height % 16:
            raise ValueError("Video width and height must be positive multiples of 16")  # noqa: TRY003
        if video.frames < 5 or (video.frames - 1) % 4 or video.fps < 1:
            raise ValueError("Video frames must be 4n+1 (at least 5) and fps must be positive")  # noqa: TRY003
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("Wan LoRA uses one process with launcher=mp")  # noqa: TRY003
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Wan LoRA requires a CUDA device with BF16 support")  # noqa: TRY003
        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device)
        if self.mode == "train":
            self.train(device)
        elif self.mode == "sample":
            self.sample(device)

    @torch.no_grad()
    def cache_inputs(self, run_dir: Path, device: torch.device, logger) -> tuple[dict, list, list]:
        with optional_imports("video", "diffusers", "transformers"):
            from diffusers import AutoencoderKLWan, WanPipeline
            from huggingface_hub.constants import HF_HUB_OFFLINE

        video = self.video_cfg
        clips = video.clips() if video.manifest else [(None, DEMO_PROMPT)] * 4
        files = []
        for path, prompt in clips:
            if path is not None:
                stat = path.stat()
                files.append((str(path), prompt, stat.st_size, stat.st_mtime_ns))
        signature = {"version": 1, "model": self.model_cfg.model_id, "video": asdict(video), "files": files}
        cache_path = run_dir / "inputs.pt"
        if cache_path.is_file():
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if cached["signature"] == signature:
                logger.info(f"Reusing cached inputs from {cache_path}")
                return signature, cached["latents"], cached["embeddings"]

        logger.info(f"Encoding {len(clips)} clips and captions")
        model_id = self.model_cfg.model_id
        text_device = torch.device("cpu") if self.train_cfg.text_encoder_on_cpu else device
        text_pipe = WanPipeline.from_pretrained(
            model_id, transformer=None, vae=None, local_files_only=HF_HUB_OFFLINE, **_pretrained_dtype(torch.bfloat16)
        )
        text_pipe.text_encoder.to(text_device).eval()
        embeddings = {}
        for _, prompt in clips:
            if prompt not in embeddings:
                encoded, _ = text_pipe.encode_prompt(
                    prompt, do_classifier_free_guidance=False, max_sequence_length=MAX_TEXT_LENGTH, device=text_device
                )
                embeddings[prompt] = encoded.cpu()
        del text_pipe, encoded

        vae = (
            AutoencoderKLWan.from_pretrained(
                model_id, subfolder="vae", local_files_only=HF_HUB_OFFLINE, **_pretrained_dtype(torch.float32)
            )
            .to(device)
            .eval()
        )
        vae.enable_tiling()
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        latents = []
        for index, (path, _) in enumerate(clips):
            frames = video.demo_video(index) if path is None else video.read_video(path)
            pixels = frames.permute(3, 0, 1, 2).unsqueeze(0).to(device, dtype=vae.dtype) / 127.5 - 1
            latent = vae.encode(pixels).latent_dist.mode()
            latents.append(((latent - mean) / std).cpu())
        prompt_embeds = [embeddings[prompt] for _, prompt in clips]
        with TemporaryDirectory(dir=run_dir) as tmp_dir:
            temp_path = Path(tmp_dir) / cache_path.name
            torch.save({"signature": signature, "latents": latents, "embeddings": prompt_embeds}, temp_path)
            temp_path.replace(cache_path)
        return signature, latents, prompt_embeds

    def train(self, device: torch.device) -> None:
        with optional_imports("video", "diffusers", "peft", "transformers"):
            from diffusers import WanPipeline
            from peft import get_peft_model_state_dict, set_peft_model_state_dict

        cfg = self.train_cfg
        if min(cfg.steps, cfg.save_every, self.model_cfg.rank) < 1 or cfg.lr <= 0:
            raise ValueError(  # noqa: TRY003
                "Training steps, save interval, learning rate and LoRA rank must be positive"
            )

        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(str(run_dir))
        self.print_cfg(logger)
        signature, latents, embeddings = self.cache_inputs(run_dir, device, logger)
        if device.type == "cuda":
            logger.info(f"Input cache peak allocated: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        settings = {"inputs": signature, "rank": self.model_cfg.rank, "seed": cfg.seed, "lr": cfg.lr}
        torch.manual_seed(cfg.seed)
        model = self.model_cfg.build_model(device)
        optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=cfg.lr)
        start_step = 0
        if self.resume_from:
            checkpoint = self.checkpoint_cfg.load_checkpoint(self.resume_from, map_location="cpu")
            state = checkpoint["extra_state"]
            if state["settings"] != settings:
                raise ValueError(  # noqa: TRY003
                    "Resume requires the same base model, dataset, video settings, rank, seed and lr"
                )
            start_step = checkpoint["global_step"]
            if start_step > cfg.steps:
                raise ValueError("train_cfg.steps is lower than the checkpoint step")  # noqa: TRY003
            set_peft_model_state_dict(model, state["adapter"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info(f"Resuming from step {start_step}")

        order = torch.randperm(len(latents), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
        started = perf_counter()
        for step in range(start_step + 1, cfg.steps + 1):
            index = order[(step - 1) % len(order)]
            clean = latents[index].to(device)
            text = embeddings[index].to(device)
            generator = torch.Generator(device=device).manual_seed(cfg.seed + step)
            noise = torch.randn(clean.shape, device=device, generator=generator)
            # Shift the sampled logit-normal noise level before flow-matching interpolation.
            sigma = torch.randn(1, device=device, generator=generator).sigmoid()
            sigma = 3 * sigma / (1 + 2 * sigma)
            noisy = torch.lerp(clean, noise, sigma)
            prediction = model(
                hidden_states=noisy.to(model.dtype),
                timestep=sigma * 1000,
                encoder_hidden_states=text,
                return_dict=False,
            )[0]
            loss = torch.nn.functional.mse_loss(prediction.float(), noise - clean)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if step % 10 == 0 or step in {start_step + 1, cfg.steps}:
                logger.info(
                    f"Step {step}/{cfg.steps}  loss={loss.item():.4f}  {(perf_counter() - started) / (step - start_step):.2f} s/step"
                )
            if step % cfg.save_every == 0 or step == cfg.steps:
                self.checkpoint_cfg.save_checkpoint(
                    run_dir=str(run_dir),
                    name=self.checkpoint_cfg.last_ckpt_name,
                    optimizer=optimizer,
                    global_step=step,
                    exp_name=self.exp_name,
                    exp_class=self.exp_class,
                    extra_state={"settings": settings, "adapter": get_peft_model_state_dict(model)},
                )
        if device.type == "cuda":
            logger.info(f"Training peak reserved: {torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB")

        with TemporaryDirectory(dir=run_dir) as tmp_dir:
            WanPipeline.save_lora_weights(
                tmp_dir, transformer_lora_layers=get_peft_model_state_dict(model), weight_name=ADAPTER_FILE
            )
            (Path(tmp_dir) / ADAPTER_FILE).replace(run_dir / ADAPTER_FILE)
        logger.info(f"Exported adapter to {run_dir / ADAPTER_FILE}")

    def sample(self, device: torch.device) -> None:
        with optional_imports("video", "diffusers", "transformers"):
            from diffusers import AutoencoderKLWan, WanPipeline
            from diffusers.utils import export_to_video
            from huggingface_hub.constants import HF_HUB_OFFLINE

        cfg, video = self.sample_cfg, self.video_cfg
        if not cfg.prompt.strip() or cfg.steps < 1:
            raise ValueError("Sampling requires a nonempty prompt and positive step count")  # noqa: TRY003
        run_dir = Path(self.get_run_dir())
        adapter = Path(cfg.adapter_path) if cfg.adapter_path else run_dir / ADAPTER_FILE
        if not adapter.is_file():
            raise FileNotFoundError(  # noqa: TRY003
                f"No adapter at {adapter}. Train first or set sample_cfg.adapter_path."
            )
        logger = self.logger_cfg.build_logger(str(run_dir))
        model_id = self.model_cfg.model_id
        vae = AutoencoderKLWan.from_pretrained(
            model_id, subfolder="vae", local_files_only=HF_HUB_OFFLINE, **_pretrained_dtype(torch.float32)
        )
        vae.enable_tiling()
        pipe = WanPipeline.from_pretrained(
            model_id, vae=vae, local_files_only=HF_HUB_OFFLINE, **_pretrained_dtype(torch.bfloat16)
        )
        pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
        if device.type == "cuda":
            pipe.enable_model_cpu_offload(device=device)
        else:
            pipe.to(device)
        for name, configure_adapter in (("base", pipe.disable_lora), ("lora", pipe.enable_lora)):
            configure_adapter()
            frames = pipe(
                prompt=cfg.prompt,
                width=video.width,
                height=video.height,
                num_frames=video.frames,
                num_inference_steps=cfg.steps,
                generator=torch.Generator().manual_seed(cfg.seed),
                max_sequence_length=MAX_TEXT_LENGTH,
                guidance_scale=5.0,
            ).frames[0]
            export_to_video(frames, str(run_dir / f"{name}.mp4"), fps=video.fps)
            logger.info(f"Wrote {run_dir / f'{name}.mp4'}")
        if device.type == "cuda":
            logger.info(f"Sampling peak reserved: {torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB")


if __name__ == "__main__":
    store_and_run_exp(Exp)
