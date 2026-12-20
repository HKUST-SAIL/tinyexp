# 让编程助手使用 TinyExp

| 工作场景 | 从哪里开始？ |
| --- | --- |
| 在源码仓库里工作 | 根目录的 `AGENTS.md` 按任务列出应阅读的文件或文档字符串。 |
| 已经安装了 TinyExp | `SKILL.md` 介绍相同的使用约定。参见[使用 TinyExp 技能](#use-the-tinyexp-agent-skill)。 |
| 运行内置实验 | 实验文件开头的文档字符串列出了运行模式、命令、环境、数据、硬件和输出。 |

例如，在当前 Python 环境中运行下面的命令，就能读到手写数字分类实验的运行说明。

```bash
python -c "import tinyexp.examples.mnist_exp as m; print(m.__doc__)"
```

<a id="documentation-checks-and-invariants"></a>

## 怎样检查文档与代码是否一致？

| 测试文件 | 检查内容 |
| --- | --- |
| `tests/examples/test_examples_help_smoke.py` | 检查[实验目录](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md)是否链接到全部实验、各示例是否处理列出的模式，并校验运行说明、根目录下的各份 README、实验目录、`SKILL.md` 和 `docs/**/*.md` 中命令的配置项名称和值类型。 |
| 同文件的 `test_documentation_assets_are_used` | 对照 Markdown 和 HTML 链接检查本地资源与 Pages 媒体清单，排除 `.tape` 源文件，保留已发布的 PyPI 页面使用的图片。 |
| `tests/test_tinyexp_artifacts.py` | 公开模块有文档字符串。在新进程中执行 `import tinyexp` 后，torch、wandb、trackio 和 swanlab 仍未加载。 |

维护代码时，请保留文档依赖的几项约定。

- `CheckpointCfg` 在需要时才导入 torch，`WandbCfg` 在需要时才导入 wandb。`TrackioCfg` 和 `SwanlabCfg` 也延迟导入对应工具。SwanLab 是可选依赖。
- 已发布的配置组件仍能从 `tinyexp.exp_mixins.basic_mixins` 导入。
- 保持 `tinyexp/__init__.py` 的位置，包根目录不放 YAML 文件。Hydra 在 `pkg://tinyexp` 下需要读取 ConfigStore 中的 `cfg` 条目。
- 从 `examples/` 移到库内的代码会计入覆盖率，变更代码的覆盖率目标为 80%。

以下细节可以帮助助手准确回答使用问题。

- `RedisCfg` 和 `CheckpointCfg` 的说明没有逐项列出默认值。用 `mode=help` 可以查看全部值。
- `tinyexp-run-with-redis` 从 `--` 后的命令读取 `redis_cfg.*` 中的端口和内存限制，再把实际连接设置追加到命令中。
- `launcher=ray` 时主控进程负责启停 Redis，辅助命令会拒绝这种组合。`launcher=mp` 时由辅助命令管理。详见 [Redis 缓存](running-modes.zh-CN.md#redis-setup)。
- MNIST 固定训练三轮。想减少训练步数，可以增大 `dataloader_cfg.train_batch_size_per_device`。
- 以往试验中，新会话通常只读文档就能完成涉及多项功能的任务。每次约读 1 万到 2.1 万个字符，其中 `AGENTS.md` 和 `tinyexp` 模块说明约占 7,500 个字符。原先设想的 1.2 万字符不适合作为硬上限。即使任务相同，各次阅读量也有差异，例如同一个加速器任务两次分别读了约 2.07 万和 1.24 万个字符。

<a id="install-the-codex-skill"></a><a id="use-the-tinyexp-agent-skill"></a>

## 使用 TinyExp 技能

在源码仓库里，直接请助手阅读根目录的 `SKILL.md` 即可。例如，可以对它说「请按 `SKILL.md` 的说明，帮我在 CPU 上运行 MNIST 示例。」这种用法无需安装技能。

要在其他项目里复用，请把 `SKILL.md` 复制到助手技能目录中的 `tinyexp/SKILL.md`。如果助手使用 `~/.agents/skills/`，在仓库根目录运行以下命令。

```bash
mkdir -p ~/.agents/skills/tinyexp
cp SKILL.md ~/.agents/skills/tinyexp/SKILL.md
```

如果助手需要重新加载技能，请刷新技能列表或开启新会话，然后请它使用 `tinyexp` 技能。
