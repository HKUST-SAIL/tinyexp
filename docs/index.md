# TinyExp

![Task gallery: digit and shape classification, two unlabeled crops for DINOv1, DDPM airplanes, pix2pix facades, a coffee photo edited with InstructPix2Pix, MiniMind chats, Wan video frames, four new views of a duck rendered with Gaussian splats, and a reconstructed cow mesh.](assets/task-gallery.svg)

| What do you want to do? | Start here |
| --- | --- |
| Train on CPU | [Classify MNIST digits](getting-started.md#install-and-run-mnist) or [try ResNet-50 on bundled shapes](getting-started.md#try-resnet-50-without-imagenet) |
| Learn features from unlabeled images | [Pretrain DINOv1 and evaluate the frozen teacher with a linear probe](dinov1.md) |
| Fine-tune or align a language model | [Train MiniMind on four chats](getting-started.md#fine-tune-minimind-on-one-gpu) or [choose a recipe for chats, ranked replies or rewards](minimind.md) |
| Compare image generation methods | [Vary DDPM guidance](ddpm.md), [compare Flow Matching with DDPM](flow_matching.md), or [compare one- and five-step Improved MeanFlow samples](meanflow.md#cifar-10-results) |
| Turn a facade label map into a photograph | [Train pix2pix offline on CPU](pix2pix.md#run-on-cpu-without-downloads) or [reproduce the gallery output with published weights](pix2pix.md#reproduce-the-published-generator-output) |
| Edit an image with a sentence | [Try grayscale and sepia edits with InstructPix2Pix LoRA](instruct_pix2pix.md) |
| Reconstruct a scene from images | [Train 256px Gaussian splats on one GPU](gaussian_splat.md#higher-quality-on-one-gpu), [try the small CPU scene](gaussian_splat.md#run-offline-on-cpu), or [fit a colored triangle mesh](mesh_fit.md) |
| Choose a parallel training strategy | [Compare DeiT-S memory use and throughput for TP and DDP](vit_tp.md) |
| Launch workers locally or across nodes | [Choose a launcher and find its command](running-modes.md#mode-matrix) |
| Write an experiment | [See how the experiment class fits together](getting-started.md#how-it-works), then [look up its interfaces](modules.md) |

<a id="what-you-get"></a><a id="running-experiments"></a><a id="features"></a>

## Design philosophy

TinyExp keeps a PyTorch experiment’s configuration, training loop and launch command in the same file. Your loop decides when to evaluate and save checkpoints. [See how responsibilities are divided](philosophy.md).

<a id="install-the-codex-skill"></a><a id="use-the-tinyexp-agent-skill"></a>

## Documentation for Coding Agents

[Set up the TinyExp skill](coding-agents.md#use-the-tinyexp-agent-skill) or [look up the documentation checks and invariants](coding-agents.md#documentation-checks-and-invariants).
