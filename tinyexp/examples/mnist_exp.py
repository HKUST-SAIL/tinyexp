"""MNIST baseline: CPU or DDP image classification with checkpoints, resume and logging.

Start here when writing a new experiment: config sections (``XXXCfg``) on top, ``run()`` below.

Modes : train | eval | help    (eval requires resume_from=<ckpt>)
Run   :
    python -m tinyexp.examples.mnist_exp mode=help
    python -m tinyexp.examples.mnist_exp                  # default: 2 Ray workers x 4 CPUs (needs 8 CPUs)
    python -m tinyexp.examples.mnist_exp launcher=mp      # one CPU training process, no Ray
    python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1
    torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp
    python -m tinyexp.examples.mnist_exp mode=eval resume_from=./output/mnist_exp/best.ckpt
    python -m tinyexp.examples.mnist_exp trackio_cfg.enable_trackio=true    # local metrics in output_root/trackio
    python -m tinyexp.examples.mnist_exp launcher=mp swanlab_cfg.enable_swanlab=true    # needs tinyexp[swanlab]
Env   : none; global rank 0 downloads MNIST to dataloader_cfg.data_root (./data/) on first run while the other
        ranks wait, then read it; with several nodes, data_root must be shared or already populated
Note  : always trains 3 epochs (not configurable); raise dataloader_cfg.train_batch_size_per_device for a faster run
Needs : tinyexp[pytorch] for launcher=mp; tinyexp[pytorch,ray] for the default run. Add trackio for local metrics.
        Both DDP commands use two CUDA GPUs. Only Ray needs a GPU reservation per worker.
Out   : <output_root>/<exp_name>/{log.txt,predictions.png,last.ckpt,best.ckpt}; Trackio in <output_root>/trackio/
"""

import datetime
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from tinyexp import TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownAcceleratorTypeError, UnknownExperimentModeError
from tinyexp.exp_mixins import CheckpointCfgMixin, GeneralTrackCfgMixin, LoggerCfgMixin, RayCfgMixin
from tinyexp.utils import optional_imports

with optional_imports("pytorch", "torch", "torchvision", "PIL"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from PIL import Image, ImageDraw
    from torch.optim.lr_scheduler import StepLR
    from torchvision import datasets, transforms

    from tinyexp.tiny_engine.accelerator import AcceleratorProtocol


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        self.loss = F.nll_loss

    def forward(self, x, target=None, onnx_exporting=False) -> torch.Tensor:
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        if onnx_exporting:
            return x
        output = F.log_softmax(x, dim=1)

        if self.training and target is not None:
            return self.loss(output, target)
        else:
            return output


@dataclass(repr=False)
class Exp(TinyExp, RayCfgMixin, CheckpointCfgMixin, GeneralTrackCfgMixin, LoggerCfgMixin):
    @dataclass
    class RayCfg(RayCfgMixin.RayCfg):
        ray_num_worker: int = 2
        ray_num_cpus_per_worker: int = 4  # Main process plus train/validation dataloader workers.
        ray_num_gpus_per_worker: float = 0.0  # 0.0 means do not use GPU

    ray_cfg: RayCfg = field(default_factory=RayCfg)
    mode: str = "train"
    launcher: str = "ray"
    seed: int = 42

    @dataclass
    class AcceleratorCfg:
        accelerator: str = "cpu"
        mixed_precision: str = "none"

        def build_accelerator(self) -> AcceleratorProtocol:
            from tinyexp.tiny_engine import accelerator as backends

            if self.accelerator == "cpu":
                accelerator = backends.CPUAccelerator(mixed_precision=self.mixed_precision)
            elif self.accelerator == "ddp":
                accelerator = backends.DDPAccelerator(mixed_precision=self.mixed_precision)
            else:
                raise UnknownAcceleratorTypeError(self.accelerator)
            return accelerator

    accelerator_cfg: AcceleratorCfg = field(default_factory=AcceleratorCfg)

    @dataclass
    class DataloaderCfg:
        data_root: str = "./data/"
        train_batch_size_per_device: int = 32
        train_data_worker_per_gpu: int = 2
        val_data_worker_per_gpu: int = 1

        def _build_mnist_dataset(self, accelerator, *, train: bool, transform):
            if accelerator.rank == 0:
                dataset = datasets.MNIST(self.data_root, train=train, download=True, transform=transform)

            accelerator.wait_for_everyone()

            if accelerator.rank != 0:
                dataset = datasets.MNIST(self.data_root, train=train, download=False, transform=transform)
            return dataset

        def build_train_dataloader(self, accelerator):
            transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
            ds_train = self._build_mnist_dataset(accelerator, train=True, transform=transform)
            sampler = torch.utils.data.DistributedSampler(
                ds_train, num_replicas=accelerator.world_size, rank=accelerator.rank
            )
            dl_train = torch.utils.data.DataLoader(
                ds_train,
                batch_size=self.train_batch_size_per_device,
                shuffle=False,
                num_workers=self.train_data_worker_per_gpu,
                drop_last=True,
                sampler=sampler,
            )
            return dl_train

        def build_val_dataloader(self, accelerator):
            transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
            ds_val = self._build_mnist_dataset(accelerator, train=False, transform=transform)
            ds_val = torch.utils.data.Subset(
                ds_val,
                range(accelerator.rank, len(ds_val), accelerator.world_size),
            )
            dl_val = torch.utils.data.DataLoader(
                ds_val,
                batch_size=self.train_batch_size_per_device,
                shuffle=False,
                num_workers=self.val_data_worker_per_gpu,
                drop_last=False,
            )
            return dl_val

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class OptimizerCfg:
        lr_per_img: float = 1.0 / 64.0  # single image learning rate

        def build_optimizer(self, module, dataloader, accelerator):
            optimizer = optim.Adadelta(
                module.parameters(),
                lr=self.lr_per_img * dataloader.batch_size * accelerator.world_size,
            )
            return optimizer

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class ModuleCfg:
        def build_module(self):
            return Net()

    module_cfg: ModuleCfg = field(default_factory=ModuleCfg)

    @dataclass
    class LrSchedulerCfg:
        def build_lr_scheduler(self, optimizer):
            return StepLR(optimizer, step_size=1, gamma=0.7)

    lr_scheduler_cfg: LrSchedulerCfg = field(default_factory=LrSchedulerCfg)

    # ------------------------------ bellowing is the execution part --------------------- #
    def run(self) -> None:
        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            self._run(accelerator)
        finally:
            accelerator.destroy()

    def _run(self, accelerator: AcceleratorProtocol) -> None:
        run_dir = self.get_run_dir()
        logger = self.logger_cfg.build_logger(save_dir=run_dir, distributed_rank=accelerator.rank)
        cfg_dict = self.print_cfg(logger)

        with ExitStack() as tracker_cleanup:
            trackers = []
            for build in (
                self.wandb_cfg.build_wandb,
                partial(self.trackio_cfg.build_trackio, output_root=self.output_root),
                partial(self.swanlab_cfg.build_swanlab, output_root=self.output_root),
            ):
                tracker = build(accelerator=accelerator, config=cfg_dict, project="Baselines", name=self.exp_name)
                if tracker is not None:
                    trackers.append(tracker)
                    if accelerator.is_main_process:
                        tracker_cleanup.callback(tracker.finish)

            if self.mode == "train":
                self._train(
                    accelerator=accelerator,
                    logger=logger,
                    run_dir=run_dir,
                    trackers=trackers,
                )
            elif self.mode == "eval":
                if not self.resume_from:
                    raise ValueError("resume_from is required when mode='eval'")  # noqa: TRY003
                self._evaluate(
                    accelerator=accelerator,
                    logger=logger,
                    module_or_module_path=self.resume_from,
                    trackers=trackers,
                )
            else:
                raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))

    def _evaluate(
        self, accelerator, logger, module_or_module_path, val_dataloader=None, trackers=(), step=None
    ) -> float:
        if isinstance(module_or_module_path, str):
            module = Net()
            checkpoint = self.checkpoint_cfg.load_checkpoint(
                module_or_module_path,
                model=module,
                map_location=accelerator.device,
            )
            step = checkpoint.get("global_step")
            module = accelerator.prepare(module)
        else:
            module = module_or_module_path

        if val_dataloader is None:
            val_dataloader = self.dataloader_cfg.build_val_dataloader(accelerator)

        # Ranks may have different eval batch counts when the dataset is not divisible.
        module = accelerator.unwrap_model(module)
        module.eval()
        accurate = torch.tensor(0, dtype=torch.long, device=accelerator.device)
        seen = torch.tensor(0, dtype=torch.long, device=accelerator.device)

        for batch_index, batch in enumerate(val_dataloader):
            features, labels = (item.to(accelerator.device) for item in batch)
            with torch.no_grad():
                preds = module(features)
            predictions = preds.argmax(dim=-1)
            accurate += (predictions == labels).sum()
            seen += labels.numel()
            if accelerator.is_main_process and batch_index == 0 and features.ndim == 4:
                _save_predictions(Path(self.get_run_dir()) / "predictions.png", features, predictions, labels)

        global_accurate = accelerator.reduce(accurate, reduction="sum")
        global_seen = accelerator.reduce(seen, reduction="sum")
        eval_metric = global_accurate.item() / global_seen.item() if global_seen.item() else 0.0

        accelerator.wait_for_everyone()
        nowtime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"{nowtime} --> eval_metric= {100 * eval_metric:.2f}%")

        if accelerator.is_main_process:
            for tracker in trackers:
                tracker.log({"val_metric": eval_metric}, step=step)

        return eval_metric

    def _train(self, accelerator, logger, run_dir: str, trackers=()) -> None:  # noqa: C901
        torch.manual_seed(self.seed)
        train_dataloader = self.dataloader_cfg.build_train_dataloader(accelerator)
        val_dataloader = self.dataloader_cfg.build_val_dataloader(accelerator)
        ori_module = self.module_cfg.build_module()
        # Keep the optimizer attached to the final device-side parameters.
        ori_module.to(accelerator.device)
        ori_optimizer = self.optimizer_cfg.build_optimizer(ori_module, train_dataloader, accelerator)
        lr_scheduler = self.lr_scheduler_cfg.build_lr_scheduler(ori_optimizer)

        module, optimizer = accelerator.prepare(ori_module, ori_optimizer)
        start_epoch = 0
        global_step = 0
        best_metric = None
        if self.resume_from:
            checkpoint = self.checkpoint_cfg.load_checkpoint(
                self.resume_from,
                model=accelerator.unwrap_model(module),
                optimizer=optimizer,
                scheduler=lr_scheduler,
                map_location=accelerator.device,
            )
            start_epoch = int(checkpoint.get("epoch", -1)) + 1
            global_step = int(checkpoint.get("global_step", 0))
            best_metric = checkpoint.get("best_metric")
            rng_state = (checkpoint.get("extra_state") or {}).get("rng_state")
            if rng_state is not None and getattr(accelerator, "world_size", 1) == 1:
                self.checkpoint_cfg.restore_rng_state(rng_state)

        train_sampler = getattr(train_dataloader, "sampler", None)
        if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(start_epoch)
        train_iter = iter(train_dataloader)

        for epoch in range(start_epoch, 3):
            if epoch != start_epoch and train_sampler is not None and hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            module.train()

            steps_per_epoch = len(train_dataloader)
            for step_in_epoch in range(steps_per_epoch):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_dataloader)
                    batch = next(train_iter)

                features, labels = (item.to(accelerator.device) for item in batch)
                with accelerator.autocast():
                    preds = module(features)
                    loss = nn.CrossEntropyLoss()(preds, labels)

                optimizer.zero_grad()
                accelerator.backward(loss)
                accelerator.optimizer_step(optimizer)
                global_step += 1
                if global_step % 20 == 0 or step_in_epoch + 1 == steps_per_epoch:
                    loss_value = loss.item()
                    lr = optimizer.param_groups[0]["lr"]
                    logger.info(f"epoch {epoch} loss: {loss_value: .4f} lr: {lr: .4f}")
                    if accelerator.is_main_process:
                        for tracker in trackers:
                            tracker.log({"epoch": epoch, "loss": loss_value, "lr": lr}, step=global_step)
            eval_metric = self._evaluate(
                accelerator=accelerator,
                logger=logger,
                module_or_module_path=module,
                val_dataloader=val_dataloader,
                trackers=trackers,
                step=global_step,
            )
            lr_scheduler.step()
            is_best = best_metric is None or eval_metric > best_metric
            if is_best:
                best_metric = eval_metric

            if accelerator.is_main_process:
                checkpoint_extra_state = None
                if getattr(accelerator, "world_size", 1) == 1:
                    checkpoint_extra_state = {"rng_state": self.checkpoint_cfg.capture_rng_state()}
                self.checkpoint_cfg.save_checkpoint(
                    run_dir=run_dir,
                    name=self.checkpoint_cfg.last_ckpt_name,
                    model=accelerator.unwrap_model(module),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    epoch=epoch,
                    global_step=global_step,
                    best_metric=best_metric,
                    exp_name=self.exp_name,
                    exp_class=self.exp_class,
                    extra_state=checkpoint_extra_state,
                )
                if is_best:
                    self.checkpoint_cfg.save_checkpoint(
                        run_dir=run_dir,
                        name=self.checkpoint_cfg.best_ckpt_name,
                        model=accelerator.unwrap_model(module),
                        optimizer=optimizer,
                        scheduler=lr_scheduler,
                        epoch=epoch,
                        global_step=global_step,
                        best_metric=best_metric,
                        exp_name=self.exp_name,
                        exp_class=self.exp_class,
                        extra_state=checkpoint_extra_state,
                    )


def _save_predictions(path: Path, images: torch.Tensor, predictions: torch.Tensor, labels: torch.Tensor) -> None:
    # Undo the MNIST normalization for the first ten test images.
    digits = images[:10].cpu().mul(0.3081).add(0.1307).clamp(0, 1)
    columns = min(5, len(digits))
    grid = Image.new("RGB", (columns * 64, ((len(digits) + columns - 1) // columns) * 88), "white")
    draw = ImageDraw.Draw(grid)
    for i, digit in enumerate(digits):
        x, y = i % columns * 64 + 4, i // columns * 88 + 4
        grid.paste(transforms.functional.to_pil_image(digit).resize((56, 56)), (x, y))
        pred, truth = predictions[i].item(), labels[i].item()
        draw.text((x, y + 57), f"Pred: {pred}", fill="#00745b" if pred == truth else "#b32222")
        draw.text((x, y + 69), f"True: {truth}", fill="#152c38")
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.resize((grid.width * 2, grid.height * 2), Image.Resampling.NEAREST).save(path)


# import hydra
# @hydra.main(version_base=None, config_name="cfg")
# def simple_launch_exp(cfg: DictConfig) -> None:
#     from omegaconf import DictConfig, OmegaConf
#     print(OmegaConf.to_yaml(cfg))
#     exp_class = hydra.utils.get_class(cfg.exp_class)
#     exp_class().set_cfg(cfg).run()

if __name__ == "__main__":
    store_and_run_exp(Exp)
