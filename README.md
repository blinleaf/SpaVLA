# SpaVLA: From Explicit 3D Spatial Understanding to Robotic Manipulation

[![Project Page](assets/badges/project.svg)](https://blinleaf.github.io/spavla/)
[![arXiv 2612.11628](assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.11628)
[![Blog Post](assets/badges/blog.svg)](https://blinleaf.github.io/blog/2026/spavla/)
[![Benchmark: SimplerEnv-Spatial](assets/badges/benchmark.svg)](https://github.com/blinleaf/SimplerEnv-Spatial)
[![Dataset: ManiSpatial-565K](assets/badges/dataset.svg)](https://huggingface.co/datasets/binwang02/ManiSpatial-565K)
[![Models: SpaVLA-6B](assets/badges/models.svg)](https://huggingface.co/binwang02/SpaVLA-6B)

![SpaVLA teaser](assets/teaser.jpg)

English · [简体中文](README.zh-CN.md) · [Documentation](https://blinleaf.github.io/spavla/docs/#en-home) · [Quickstart](TUTORIAL.md) · [Downloads](TUTORIAL.md#downloads)

SpaVLA uses 3D geometry to turn spatial instructions into robot actions. Both the vision-language model and the action expert use multi-level geometric features extracted from RGB images. In spatial mode the model answers “Which object?” or “Where should it go?” on the first frame. The policy then uses that answer and the latest image to plan each new action chunk.

## Run SpaVLA

[Set up the environment and files](TUTORIAL.md#paths) once. From the repository root, run the command for your task.

| Task | Command | What to look for |
| --- | --- | --- |
| [Predict on a Fractal frame](model/README.md#inference) | `bash run.sh demo` | The first-frame answer and four 7D actions |
| [Fine-tune on Fractal](model/README.md#training) | `bash run.sh train-smoke` | Loss and gradient norm for one training step |
| [Evaluate SpaVLA](model/README.md#evaluation) | `bash run.sh eval` | Success rates across 20 tasks and 1,440 episodes |
| [Build a scene graph](scene_graph_pipeline/README.md#quick) | `bash run.sh graph` | A graph, instance masks and a validation report |

To use an image of your own, pass [an image and a prompt](model/README.md#client). To add spatial supervision to your demonstrations, follow [annotation and export](annotation_pipeline/README.md).

## How the three modules fit together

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

ManiSpatial-565K links 565,305 questions to 54,000 robot demonstrations. A question references a trajectory, camera and frame indices. If you have the dataset, you can start in `model/`. If you are generating new data, follow [one Bridge recording from video to graph](TUTORIAL.md#bridge).

| Source | Episodes | QA pairs | Training rate |
| --- | ---: | ---: | ---: |
| Bridge | 21,025 | 211,689 | 5 Hz |
| Fractal | 29,047 | 323,545 | 3 Hz |
| DROID | 3,928 | 30,071 | 5 Hz |

The code is licensed under [Apache 2.0](LICENSE) and the ManiSpatial QA annotations under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [NOTICE](NOTICE) and the upstream terms for external models, patches and datasets.

## Citation

```bibtex
@article{wang2026spavla,
  title   = {SpaVLA: From Explicit 3D Spatial Understanding to Robotic Manipulation},
  author  = {Wang, Bin and Chen, Xinyi and Ma, Mengchen and Zhang, Pingrui and Zhong, Weipeng and Xu, Xiaoxu and Lin, Jingli and Yang, Shuai and Cao, Jiafei and Wang, Jingbo and Li, Kailin and Zhang, Weinan},
  journal = {arXiv preprint arXiv:2612.11628},
  year    = {2026}
}
```
