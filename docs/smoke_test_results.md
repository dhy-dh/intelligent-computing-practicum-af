# 运行验证记录

## 当前最终验收（2026-07-18）

- `pytest`：33 项全部通过。
- `ruff check src tests scripts main.py`：全部通过。
- PySide6 离屏实例化：成功创建 3 个结果优先实验页和 1 个独立参数设置页。
- 设置页按 A/B、C/D、E/F 分为 3 个可滚动分区，共 5 组参数卡片。
- A–F 机器验收：全部通过。

## 早期联调记录（2026-07-14）

## 自动化测试

- `pytest`：9 项全部通过。
- `ruff check src tests main.py`：全部通过。
- `python -m compileall -q src tests main.py`：全部通过。
- PySide6 离屏实例化：当时成功创建 3 个实验页签；当前版本已升级为 3 个实验页加 1 个设置页。

## 真实数据联调

- DOTA8：成功准备 4 张训练图、4 张验证图、133 个旋转目标。
- 标注边界修复：官方切片边缘标注中 4 个文件、17 行、29 个坐标被裁剪到 `[0,1]`；记录见 `data/processed/dota8/label_boundary_repair.json`。
- 数据清洗：无损坏图、无漏标签、无非法框、无重复图。
- Albumentations 增强：1 份/图时得到 8 张训练图、236 个保留目标，成功生成 YOLO OBB、COCO 和 JSONL 溯源。
- ONNX Mosaic 快速风格模型：下载成功，1024×1024 图像 CPU 单次网络前向约 1162 ms，视觉结果正常。

## Rotated YOLOv8 GPU 烟雾训练

- GPU：NVIDIA GeForce RTX 5070 Laptop GPU（8 GB）。
- 配置：DOTA8、YOLOv8n-OBB、640 像素、batch 2、1 epoch。
- 验证结果：Precision 0.9335、Recall 0.9167、mAP50 0.9672、mAP50–95 0.7994。
- 权重：`runs/obb/runs/smoke/dota8_1epoch/weights/best.pt`（这是修正输出路径前的烟雾测试目录）。

训练时 Windows 曾在额外 DataLoader 子进程中报告 `WinError 1455`（页面文件太小），但主进程完成训练和验证。程序现默认 `--workers 0` 规避子进程额外加载 CUDA DLL；如当前系统仍无法再次导入 PyTorch，请重启后增大 Windows 虚拟内存，再进行正式长训练。
