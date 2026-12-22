# SpaVLA: From Explicit 3D Spatial Understanding to Robotic Manipulation

[![Project Page](assets/badges/project.svg)](https://blinleaf.github.io/spavla/)
[![arXiv 2612.11628](assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.11628)
[![Blog Post](assets/badges/blog.svg)](https://blinleaf.github.io/blog/2026/spavla/)
[![Benchmark: SimplerEnv-Spatial](assets/badges/benchmark.svg)](https://github.com/blinleaf/SimplerEnv-Spatial)
[![Dataset: ManiSpatial-565K](assets/badges/dataset.svg)](https://huggingface.co/datasets/binwang02/ManiSpatial-565K)
[![Models: SpaVLA-6B](assets/badges/models.svg)](https://huggingface.co/binwang02/SpaVLA-6B)

![SpaVLA teaser](assets/teaser.jpg)

[English](README.md) · 简体中文 · [在线文档](https://blinleaf.github.io/spavla/docs/#zh-home) · [上手教程](TUTORIAL.zh-CN.md) · [下载与目录](TUTORIAL.zh-CN.md#downloads)

SpaVLA 把三维空间理解用于机器人控制。它从 RGB 图像中提取多层几何特征，同时融入视觉语言模型和动作专家。执行空间指令时，模型先根据首帧回答“抓哪个”或“放哪里”，再结合这个回答和最新画面，逐段预测动作。

## 运行 SpaVLA

首次使用请先[准备环境和文件](TUTORIAL.zh-CN.md#paths)。之后在项目根目录运行对应命令。

| 任务 | 启动命令 | 看什么结果 |
| --- | --- | --- |
| [Fractal 单图推理](model/README.zh-CN.md#inference) | `bash run.sh demo` | 首帧回答和四步动作 |
| [在 ManiSpatial-565K 上微调](model/README.zh-CN.md#training) | `bash run.sh train` | 训练日志和微调后的策略权重 |
| [评测 SpaVLA](model/README.zh-CN.md#evaluation) | `bash run.sh eval` | 20 个任务、1,440 次试验的成功率 |
| [生成场景图](scene_graph_pipeline/README.zh-CN.md#quick) | `bash run.sh graph` | 场景图、实例掩码和校验报告 |

只想用自己的图片试试，可以直接[传入图片和指令](model/README.zh-CN.md#client)。如果要给自己的演示添加空间问答，接着看[标注与导出](annotation_pipeline/README.zh-CN.md)。

## 三个模块如何衔接

```text
RGB + actions + states + object names
             │
             ▼
scene_graph_pipeline/ ── JSON + NPZ ──▶ annotation_pipeline/
                                              │
                                       LeRobot v3.0 / v2.1
                                              │
ManiSpatial-565K ──────────────────────────────┴──▶ model/ ──▶ actions
```

ManiSpatial-565K 将 565,305 条问答关联到 54,000 条机器人演示。每条问题都能定位到对应的轨迹、相机和帧。已有数据集时，可以直接从 `model/` 开始。自建数据时，可以[查看一条 Bridge 演示如何生成场景图](TUTORIAL.zh-CN.md#bridge)。

| 数据源 | 轨迹数 | 问答数 | 训练数据帧率 |
| --- | ---: | ---: | ---: |
| Bridge | 21,025 | 211,689 | 5 Hz |
| Fractal | 29,047 | 323,545 | 3 Hz |
| DROID | 3,928 | 30,071 | 5 Hz |

项目代码采用 [Apache 2.0](LICENSE) 许可，ManiSpatial 的问答标注采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 许可。第三方模型、补丁与数据集请同时参阅 [NOTICE](NOTICE) 及对应的上游许可。

## 引用

```bibtex
@article{wang2026spavla,
  title   = {SpaVLA: From Explicit 3D Spatial Understanding to Robotic Manipulation},
  author  = {Wang, Bin and Chen, Xinyi and Ma, Mengchen and Zhang, Pingrui and Zhong, Weipeng and Xu, Xiaoxu and Lin, Jingli and Yang, Shuai and Cao, Jiafei and Wang, Jingbo and Li, Kailin and Zhang, Weinan},
  journal = {arXiv preprint arXiv:2612.11628},
  year    = {2026}
}
```
