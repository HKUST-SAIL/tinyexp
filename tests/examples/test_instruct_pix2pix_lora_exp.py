"""Check instruction/image conditioning, adapter-only resume and matched sampling on CPU."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageChops

from tinyexp.examples.vision_language.instruct_pix2pix_lora_exp import ADAPTER_FILE, Exp, edit_loss, read_image


def test_demo_pairs_and_csv(tmp_path):
    examples = Exp.DataCfg().build_examples()
    assert len(examples) == 4
    assert len({source for source, _, _ in examples}) == 2
    assert len({prompt for _, prompt, _ in examples}) == 2
    for source, prompt, target in examples:
        assert prompt and source.is_file() and target.is_file()
        with Image.open(source) as a, Image.open(target) as b:
            assert a.size == b.size == (256, 256)
            assert ImageChops.difference(a, b.convert("RGB")).getbbox()
            if "black and white" in prompt:
                assert a.convert("L").tobytes() == b.tobytes()
    manifest = tmp_path / "edits.csv"
    manifest.write_text('original_image,edit_prompt,edited_image\na.png,"Change red to blue, keep the rest.",b.png\n')
    assert Exp.DataCfg(manifest=str(manifest)).build_examples() == [
        (tmp_path / "a.png", "Change red to blue, keep the rest.", tmp_path / "b.png")
    ]
    manifest.write_text("original_image,edit_prompt,edited_image\na.png,,b.png\n")
    with pytest.raises(ValueError, match="missing image path or edit prompt"):
        Exp.DataCfg(manifest=str(manifest)).build_examples()


@pytest.fixture
def cpu_test_device():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            yield torch.device("cpu")
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def tiny_editor(tmp_path, cpu_test_device):
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    vocab = tmp_path / "vocab.json"
    merges = tmp_path / "merges.txt"
    vocab.write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1, "c": 2, "b": 3}))
    merges.write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(vocab_file=str(vocab), merges_file=str(merges), model_max_length=32)
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=4,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            max_position_embeddings=32,
        )
    )
    vae = diffusers.AutoencoderKL(
        block_out_channels=(8, 16),
        norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
    )
    unet = diffusers.UNet2DConditionModel(
        sample_size=16,
        in_channels=8,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(16, 32),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=16,
        attention_head_dim=4,
        norm_num_groups=4,
    )
    path = tmp_path / "model"
    diffusers.StableDiffusionInstructPix2PixPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=diffusers.EulerAncestralDiscreteScheduler(num_train_timesteps=32, beta_schedule="scaled_linear"),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).save_pretrained(path)
    return str(path)


@torch.no_grad()
def test_denoising_inputs_match_the_instruct_recipe(tiny_editor, cpu_test_device):
    from diffusers import DDPMScheduler

    device = cpu_test_device
    pipe = Exp.ModelCfg(model_id=tiny_editor).build_pipeline(device)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    path, prompt, target_path = Exp.DataCfg().build_examples()[0]
    source, target = read_image(path, 32), read_image(target_path, 32)
    condition = pipe.vae.encode(pipe.image_processor.preprocess(source)).latent_dist.mode()
    posterior = pipe.vae.encode(pipe.image_processor.preprocess(target)).latent_dist
    covered = set()
    for seed in range(200):
        rng = torch.Generator().manual_seed(seed)
        clean = posterior.sample(generator=rng) * pipe.vae.config.scaling_factor
        noise = torch.randn(clean.shape, generator=rng)
        t = torch.randint(scheduler.config.num_train_timesteps, (1,), generator=rng)
        p = torch.rand(1, generator=rng).item()
        drop_text, drop_image = p < 0.10, 0.05 <= p < 0.15
        if (drop_text, drop_image) in covered:
            continue
        ids = pipe.tokenizer(
            "" if drop_text else prompt,
            padding="max_length",
            truncation=True,
            max_length=pipe.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids
        text = pipe.text_encoder(ids)[0]
        noisy = scheduler.add_noise(clean, noise, t)
        inputs = torch.cat([noisy, condition * int(not drop_image)], dim=1)
        expected = torch.nn.functional.mse_loss(pipe.unet(inputs, t, text).sample, noise)
        actual = edit_loss(pipe, scheduler, source, target, prompt, device, torch.Generator().manual_seed(seed))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        covered.add((drop_text, drop_image))
        if len(covered) == 4:
            break
    assert len(covered) == 4


def test_lora_freeze_resume_and_comparison(tmp_path, tiny_editor, cpu_test_device, monkeypatch):
    exp = Exp(output_root=str(tmp_path), exp_name="split", device="cpu")
    exp.model_cfg.model_id = tiny_editor
    local_pairs = tmp_path / "local-pairs"
    shutil.copytree(Exp.DataCfg().build_examples()[0][0].parent, local_pairs)
    exp.data_cfg.manifest = str(local_pairs / "edits.csv")
    exp.data_cfg.resolution = 32
    exp.sample_cfg.count, exp.sample_cfg.steps = 1, 2
    exp.train_cfg.steps = 1
    exp.train_cfg.lr = 0.002  # Make the two-step adapter visible even after uint8 quantization.
    exp.mode = "baseline"
    exp.run()
    pipe = exp.model_cfg.build_pipeline(cpu_test_device)
    base_params = [
        (p, p.detach().clone()) for module in (pipe.vae, pipe.text_encoder, pipe.unet) for p in module.parameters()
    ]
    exp.mode = "train"
    with monkeypatch.context() as patch:
        patch.setattr(exp.model_cfg, "build_pipeline", lambda device: pipe)
        exp.run()
    for param, before in base_params:
        assert not param.requires_grad and torch.equal(param, before)
    assert all("lora_" in name for name, p in pipe.unet.named_parameters() if p.requires_grad)
    run = tmp_path / "split"
    assert (run / ADAPTER_FILE).is_file()
    ckpt = run / "last.ckpt"
    first = exp.checkpoint_cfg.load_checkpoint(str(ckpt), map_location="cpu")
    assert first["global_step"] == 1 and "model_state_dict" not in first
    moved = shutil.copytree(local_pairs, tmp_path / "moved-pairs")
    exp.data_cfg.manifest = str(moved / "edits.csv")
    exp.train_cfg.steps, exp.resume_from = 2, str(ckpt)
    exp.run()
    resumed = exp.checkpoint_cfg.load_checkpoint(str(ckpt), map_location="cpu")
    exp.exp_name, exp.resume_from = "continuous", ""
    exp.run()
    full = exp.checkpoint_cfg.load_checkpoint(str(tmp_path / "continuous/last.ckpt"), map_location="cpu")
    assert full["global_step"] == resumed["global_step"] == 2
    torch.testing.assert_close(resumed["extra_state"]["adapter"], full["extra_state"]["adapter"], rtol=0, atol=0)
    torch.testing.assert_close(resumed["optimizer_state_dict"], full["optimizer_state_dict"], rtol=0, atol=0)
    assert any(
        not torch.equal(p, first["extra_state"]["adapter"][k]) for k, p in resumed["extra_state"]["adapter"].items()
    )
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "tinyexp.examples.vision_language.instruct_pix2pix_lora_exp",
            "mode=compare",
            f"model_cfg.model_id={tiny_editor}",
            f"output_root={tmp_path}",
            "exp_name=split",
            "device=cpu",
            f"data_cfg.manifest={exp.data_cfg.manifest}",
            "data_cfg.resolution=32",
            "sample_cfg.count=1",
            "sample_cfg.steps=2",
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"},
    )
    with Image.open(run / "baseline.png") as baseline, Image.open(run / "comparison.png") as comparison:
        assert baseline.size == (96, 32) and comparison.size == (128, 32)
        assert baseline.crop((0, 0, 64, 32)).tobytes() == comparison.crop((0, 0, 64, 32)).tobytes()
        assert baseline.crop((64, 0, 96, 32)).tobytes() == comparison.crop((96, 0, 128, 32)).tobytes()
        assert ImageChops.difference(comparison.crop((32, 0, 64, 32)), comparison.crop((64, 0, 96, 32))).getbbox()
