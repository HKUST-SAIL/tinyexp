# 模块与接口

第一次写实验，可以从 [MNIST 实验的结构](getting-started.zh-CN.md#how-it-works)开始。需要查参数或方法时，按下表跳转。接口签名、示例和英文说明直接取自源码中的文档字符串。

| 想做什么？ | 查哪个模块？ |
| --- | --- |
| 定义实验、修改配置、启动运行 | [TinyExp 实验基类](#tinyexp) |
| 配置工作进程、日志或检查点 | [可组合的配置组件](#tinyexp.exp_mixins.basic_mixins) |
| 选择计算设备，编写跨设备通用的训练循环 | [加速器](#tinyexp.tiny_engine.accelerator) · [训练循环接口](#tinyexp.tiny_engine.accelerator.base_accelerator) |
| 读取数据并决定取样顺序 | [数据集与采样器](#tinyexp.dataset) |
| 处理配置或启动错误 | [异常类型](#tinyexp.exceptions) |
| 查找多个实验共用的方法 | [实用工具](#tinyexp.utils) |

::: tinyexp

::: tinyexp.exp_mixins.basic_mixins

::: tinyexp.tiny_engine.accelerator

::: tinyexp.tiny_engine.accelerator.base_accelerator

::: tinyexp.dataset

::: tinyexp.exceptions

::: tinyexp.utils
