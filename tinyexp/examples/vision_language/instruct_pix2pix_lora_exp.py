"""Fine-tune InstructPix2Pix on paired images and editing instructions with U-Net LoRA.

Modes : baseline | train | compare | help
Run   :
    python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=help
    python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=baseline
    python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp train_cfg.steps=40
    python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp train_cfg.steps=80 resume_from=./output/instruct_pix2pix_lora_exp/last.ckpt
    python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=compare
Env   : One process. The four built-in edits apply grayscale or sepia to two photos. To use local pairs set data_cfg.manifest
        to a CSV with original_image,edit_prompt,edited_image columns; image paths are relative to the CSV.
        train_cfg.steps counts total updates, including restored steps. Compare reloads the exported adapter
        and uses the same input, prompt, guidance, scheduler and seed for both edits. Keep the same data, model
        and sample settings across commands. Set model_cfg.model_id to a local Diffusers pipeline to run offline.
Needs : tinyexp[video] and one CUDA GPU for the published model. First use
        downloads timbrooks/instruct-pix2pix. mode=help does not import the optional model libraries.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,pytorch_lora_weights.safetensors,baseline.png,comparison.png}.
        Baseline rows: source | base | target. Comparison rows: source | base | LoRA | target, in CSV order.
"""

import csv
import hashlib
import math
import os
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("video", "torch", "PIL"):
    import torch
    from PIL import Image
    from torch.nn import functional as F

ADAPTER_FILE = "pytorch_lora_weights.safetensors"


def read_image(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)


def edit_loss(pipe, scheduler, source, target, prompt: str, device: torch.device, rng: torch.Generator) -> torch.Tensor:
    with torch.no_grad():
        original, edited = pipe.image_processor.preprocess([source, target]).to(device).chunk(2)
        # InstructPix2Pix scales the sampled target latent but conditions on the *unscaled* source mode.
        clean = pipe.vae.encode(edited).latent_dist.sample(generator=rng) * pipe.vae.config.scaling_factor
        image_condition = pipe.vae.encode(original).latent_dist.mode()
        noise = torch.randn(clean.shape, device=device, dtype=clean.dtype, generator=rng)
        t = torch.randint(scheduler.config.num_train_timesteps, (1,), device=device, generator=rng)
        noisy = scheduler.add_noise(clean, noise, t)

        # One draw selects text-only, image-only, neither or both, as in upstream conditioning dropout (p=0.05).
        p = torch.rand((), generator=rng, device=device).item()
        tokens = pipe.tokenizer(
            "" if p < 0.10 else prompt,
            padding="max_length",
            truncation=True,
            max_length=pipe.tokenizer.model_max_length,
            return_tensors="pt",
        )
        text = pipe.text_encoder(tokens.input_ids.to(device))[0]
        if 0.05 <= p < 0.15:
            image_condition = torch.zeros_like(image_condition)
    model_input = torch.cat([noisy, image_condition], dim=1)
    prediction = pipe.unet(model_input, t, encoder_hidden_states=text).sample
    return F.mse_loss(prediction.float(), noise.float())


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    device: str = "cuda"

    @dataclass
    class ModelCfg:
        model_id: str = "timbrooks/instruct-pix2pix"
        rank: int = 4

        def build_pipeline(self, device: torch.device):
            with optional_imports("video", "diffusers", "transformers"):
                from diffusers import StableDiffusionInstructPix2PixPipeline

            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(self.model_id, use_safetensors=True)
            pipe.set_progress_bar_config(disable=True)
            if pipe.unet.config.in_channels != 2 * pipe.vae.config.latent_channels:
                message = "Expected an InstructPix2Pix U-Net with noisy and original-image input channels"
                raise ValueError(message)
            return pipe.to(device)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class DataCfg:
        manifest: str = ""
        resolution: int = 256

        def build_examples(self) -> list[tuple[Path, str, Path]]:
            if self.resolution < 8 or self.resolution % 8:
                raise ValueError("data_cfg.resolution must be a positive multiple of 8")  # noqa: TRY003
            path = (
                Path(self.manifest)
                if self.manifest
                else files("tinyexp.examples") / "assets" / "instruct_pix2pix" / "edits.csv"
            )
            columns = ("original_image", "edit_prompt", "edited_image")
            with path.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                if not set(columns).issubset(reader.fieldnames or ()):
                    raise ValueError(f"{path} needs columns {', '.join(columns)}")  # noqa: TRY003
                examples = []
                for row in reader:
                    source, prompt, target = ((row[key] or "").strip() for key in columns)
                    if not all((source, prompt, target)):
                        raise ValueError(f"{path}:{reader.line_num}: missing image path or edit prompt")  # noqa: TRY003
                    examples.append((path.parent / source, prompt, path.parent / target))
            if not examples:
                raise ValueError(f"{path} contains no editing examples")  # noqa: TRY003
            return examples

    data_cfg: DataCfg = field(default_factory=DataCfg)

    @dataclass
    class TrainCfg:
        steps: int = 80
        lr: float = 1e-4
        save_every: int = 20
        seed: int = 42

        def build_optimizer(self, unet) -> torch.optim.AdamW:
            if min(self.steps, self.save_every) < 1 or not math.isfinite(self.lr) or self.lr <= 0:
                raise ValueError("Train steps, save interval and learning rate must be positive")  # noqa: TRY003
            return torch.optim.AdamW((p for p in unet.parameters() if p.requires_grad), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class SampleCfg:
        steps: int = 20
        seed: int = 42
        count: int = 4

    sample_cfg: SampleCfg = field(default_factory=SampleCfg)

    def run(self) -> None:
        if self.mode not in {"baseline", "train", "compare"}:
            raise UnknownExperimentModeError(self.mode, allowed=("baseline", "train", "compare", "help"))
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("InstructPix2Pix uses one process with launcher=mp")  # noqa: TRY003
        device = torch.device(self.device)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(str(run_dir))
        self.print_cfg(logger)
        examples = self.data_cfg.build_examples()
        if self.mode == "compare" and not (run_dir / ADAPTER_FILE).is_file():
            raise FileNotFoundError(f"Train first: no adapter at {run_dir / ADAPTER_FILE}")  # noqa: TRY003
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pipe = self.model_cfg.build_pipeline(device)
        if self.mode == "train":
            self.train(pipe, examples, device, run_dir, logger)
        elif self.mode == "baseline" or self.mode == "compare":
            self.sample(pipe, examples, device, run_dir, logger)
        if device.type == "cuda":
            logger.info(f"{self.mode} peak CUDA allocated: {torch.cuda.max_memory_allocated(device) / 2**30:.3f} GiB")

    def train(self, pipe, examples, device, run_dir, logger) -> None:
        with optional_imports("video", "diffusers", "peft", "transformers"):
            from diffusers import DDPMScheduler
            from diffusers.utils import convert_state_dict_to_diffusers
            from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

        cfg = self.train_cfg
        scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError("This InstructPix2Pix recipe requires an epsilon-prediction checkpoint")  # noqa: TRY003
        torch.manual_seed(cfg.seed)
        for module in pipe.components.values():
            if isinstance(module, torch.nn.Module):
                module.requires_grad_(False).eval()
        unet = pipe.unet
        unet.add_adapter(
            LoraConfig(
                r=self.model_cfg.rank,
                lora_alpha=self.model_cfg.rank,
                init_lora_weights="gaussian",
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            )
        )
        unet.train().enable_gradient_checkpointing()
        optimizer = cfg.build_optimizer(unet)
        logger.info(
            f"Trainable U-Net LoRA parameters: {sum(p.numel() for p in unet.parameters() if p.requires_grad):,}"
        )
        # Match the actual pairs on resume, even when a manifest is moved to another machine.
        digest = hashlib.sha256()
        for source, prompt, target in examples:
            digest.update(hashlib.sha256(source.read_bytes()).digest())
            digest.update(hashlib.sha256(prompt.encode()).digest())
            digest.update(hashlib.sha256(target.read_bytes()).digest())
        settings = {
            **asdict(self.model_cfg),
            "data": digest.hexdigest(),
            "resolution": self.data_cfg.resolution,
            "lr": cfg.lr,
            "seed": cfg.seed,
        }
        start = 0
        if self.resume_from:
            saved = self.checkpoint_cfg.load_checkpoint(self.resume_from, map_location="cpu")
            start, state = saved["global_step"], saved["extra_state"]
            if state["settings"] != settings or start > cfg.steps:
                message = "Resume with the same model, pairs, rank, seed, LR and at least the saved steps"
                raise ValueError(message)
            set_peft_model_state_dict(unet, state["adapter"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            self.checkpoint_cfg.restore_rng_state(state["rng_state"])
            logger.info(f"Resumed after step {start}")
        order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
        for step in range(start + 1, cfg.steps + 1):
            source, prompt, target = examples[order[(step - 1) % len(order)]]
            size = self.data_cfg.resolution
            loss = edit_loss(
                pipe,
                scheduler,
                read_image(source, size),
                read_image(target, size),
                prompt,
                device,
                torch.Generator(device=device).manual_seed(cfg.seed + step),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step % cfg.save_every == 0 or step == cfg.steps:
                logger.info(f"Step {step}/{cfg.steps}, noise MSE {loss.item():.5f}")
                self.checkpoint_cfg.save_checkpoint(
                    run_dir=str(run_dir),
                    name=self.checkpoint_cfg.last_ckpt_name,
                    optimizer=optimizer,
                    global_step=step,
                    exp_name=self.exp_name,
                    exp_class=self.exp_class,
                    extra_state={
                        "settings": settings,
                        "adapter": get_peft_model_state_dict(unet),
                        "rng_state": self.checkpoint_cfg.capture_rng_state(),
                    },
                )
        with TemporaryDirectory(dir=run_dir) as temp:
            pipe.save_lora_weights(
                temp,
                unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
                weight_name=ADAPTER_FILE,
            )
            (Path(temp) / ADAPTER_FILE).replace(run_dir / ADAPTER_FILE)

    @torch.inference_mode()
    def sample(self, pipe, examples, device, run_dir, logger) -> None:
        cfg, size = self.sample_cfg, self.data_cfg.resolution
        if min(cfg.steps, cfg.count) < 1:
            raise ValueError("Sampling steps and count must be positive")  # noqa: TRY003
        examples = examples[: cfg.count]
        rows = [[read_image(source, size), read_image(target, size)] for source, _, target in examples]
        for adapter in [False, True] if self.mode == "compare" else [False]:
            if adapter:
                pipe.load_lora_weights(str(run_dir), weight_name=ADAPTER_FILE)
            for i, (_, prompt, _) in enumerate(examples):
                output = pipe(
                    prompt=prompt,
                    image=rows[i][0],
                    num_inference_steps=cfg.steps,
                    guidance_scale=7.5,
                    image_guidance_scale=1.5,
                    generator=torch.Generator(device=device).manual_seed(cfg.seed),
                )
                if output.nsfw_content_detected and output.nsfw_content_detected[0]:
                    column = "LoRA" if adapter else "base"
                    logger.warning(f"Row {i + 1}, {column}: the pipeline safety checker returned a black image")
                rows[i].insert(-1, output.images[0])
        grid = Image.new("RGB", (len(rows[0]) * size, len(rows) * size))
        for y, row in enumerate(rows):
            for x, image in enumerate(row):
                grid.paste(image, (x * size, y * size))
        grid.save(run_dir / ("comparison.png" if self.mode == "compare" else "baseline.png"))


if __name__ == "__main__":
    store_and_run_exp(Exp)
