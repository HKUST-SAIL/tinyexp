"""Exercise Wan LoRA training, resume and MP4 export with tiny local weights."""

from pathlib import Path

import pytest
import torch

from tinyexp.examples.video_generation.wan21_lora_exp import ADAPTER_FILE, DEMO_PROMPT, Exp


@pytest.fixture
def tiny_wan(tmp_path: Path) -> Path:
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    pytest.importorskip("ftfy")
    pytest.importorskip("imageio_ffmpeg")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel

    pad, unknown = "<pad>", "<unk>"
    tokenizer = Tokenizer(WordLevel({pad: 0, unknown: 1, "disc": 2}, unk_token=unknown))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token=pad, unk_token=unknown)
    text_encoder = UMT5EncoderModel(UMT5Config(vocab_size=3, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2))
    vae = diffusers.AutoencoderKLWan(base_dim=4, num_res_blocks=1)
    transformer = diffusers.WanTransformer3DModel(
        num_attention_heads=1, attention_head_dim=16, ffn_dim=32, num_layers=1, text_dim=16, freq_dim=16
    )
    scheduler = diffusers.UniPCMultistepScheduler(
        use_flow_sigmas=True, prediction_type="flow_prediction", flow_shift=3.0
    )
    model_dir = tmp_path / "model"
    diffusers.WanPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, vae=vae, scheduler=scheduler, transformer=transformer
    ).save_pretrained(model_dir)
    return model_dir


@pytest.mark.filterwarnings("error:`torch_dtype` is deprecated:FutureWarning")
def test_wan_lora_resume_and_sample(tmp_path: Path, tiny_wan: Path) -> None:
    import imageio.v2 as imageio

    train = Exp(output_root=str(tmp_path), exp_name="run")
    train.model_cfg.model_id = str(tiny_wan)
    train.model_cfg.rank = 2
    train.video_cfg.height = train.video_cfg.width = 32
    train.video_cfg.frames = 5
    train.train_cfg.steps = 1
    sample = Exp(output_root=train.output_root, exp_name=train.exp_name, mode="sample")
    sample.model_cfg.model_id = train.model_cfg.model_id
    sample.video_cfg.height = sample.video_cfg.width = 32
    sample.video_cfg.frames = 5
    sample.sample_cfg.steps = 2
    device = torch.device("cpu")
    run_dir = Path(train.get_run_dir())
    manifest = tmp_path / "clips.csv"
    images = train.video_cfg.demo_video(0).repeat_interleave(2, dim=0).numpy()
    imageio.mimwrite(tmp_path / "clip.mp4", images, fps=32)
    manifest.write_text(f'video,prompt\nclip.mp4,"{DEMO_PROMPT}"\n', encoding="utf-8")
    train.video_cfg.manifest = str(manifest)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train.train(device)
        assert (run_dir / ADAPTER_FILE).is_file()
        cache_path = run_dir / "inputs.pt"
        cache_timestamp = cache_path.stat().st_mtime_ns
        inputs = torch.load(cache_path, weights_only=True)
        assert inputs["embeddings"][0].dtype == torch.bfloat16
        assert inputs["latents"][0].dtype == torch.float32
        checkpoint_path = run_dir / "last.ckpt"
        first = torch.load(checkpoint_path, weights_only=True)
        assert first["global_step"] == 1
        assert "model_state_dict" not in first

        train.resume_from = str(checkpoint_path)
        train.train_cfg.steps = 2
        train.train(device)
        resumed = torch.load(checkpoint_path, weights_only=True)
        assert resumed["global_step"] == 2
        assert cache_path.stat().st_mtime_ns == cache_timestamp
        assert any(
            not torch.equal(weights, resumed["extra_state"]["adapter"][key])
            for key, weights in first["extra_state"]["adapter"].items()
        )

        sample.sample(device)
        for name in ("base.mp4", "lora.mp4"):
            with imageio.get_reader(run_dir / name) as video:
                assert video.count_frames() == 5
                assert video.get_data(0).shape == (32, 32, 3)
    finally:
        torch.set_num_threads(threads)
