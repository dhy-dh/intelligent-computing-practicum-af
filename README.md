# 智能计算综合实训 A–F 图像工作台

本项目按课程技术文档完整实现任务 A–F。系统包含统一 CLI、三个结果优先的 PySide6 实验页、独立参数设置页、数据清洗与溯源、模型训练/评估、质量门禁和完整 LaTeX 实验报告。

当前正式实验同时使用完整 HRSC2016 与 Oxford-IIIT Pet：前者含1070张遥感图、2976个船舶实例，训练/验证/测试为436/181/453张；后者含7390张宠物图、37个品种及逐图 trimap，原始训练/验证为5913/1477张。全量质量审计后，任务 A 使用5867/1468个可靠像素标注，55个官方列表外或无前景掩膜样本被可追溯隔离；任务 B 仍处理全部7390张。项目同时保留 DOTA8 联调集和 DOTA-v1 原始包接口。

## 1. 环境与启动

推荐 Windows/Linux、Python 3.10–3.12、NVIDIA GPU。当前验收环境为 Python 3.12.10、PyTorch 2.11.0+cu128、RTX 5070 Laptop GPU。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[ui,generation,gpu,dev]"
```

启动桌面工作台：

```powershell
python main.py ui
```

界面顶部包含三个实验主页和最后一个“参数设置”页。实验主页用于运行、查看结果、翻页和缩放；模型路径、输入输出目录、阈值、训练轮数、生成数量等集中在设置页。每个实验命令栏右侧也有“参数设置”快捷入口，修改后返回实验页即可直接生效。任务 B 在结果页直接显示单图/批量的 ms/帧、P95 和 GPU 峰值显存；任务 F 默认展示 FID、KID、当前图 SSIM、ms/帧、GPU 显存、模型来源和人工评分卡片，完整 JSON 技术溯源通过单独按钮查看。

运行质量检查：

```powershell
python -m ruff check .
python -m pytest -q
python scripts/verify_delivery.py --output docs/final_acceptance.json --require-report
```

最终验收状态：Ruff 通过、33 项 pytest 通过、PySide6“3 个实验页 + 1 个设置页”离屏启动/退出通过，A–F 机器验收全部通过。

## 2. 数据文件

原始数据位于 `data/raw/task_c/`：

- `HRSC2016_dataset.zip.zip`：完整课程版 HRSC2016，含 1680 个 XML 文件，解析出 1070 张有效图和 2976 个船舶实例；
- `hrsc2016/images.zip`：HRSC 图像包；
- `dotav1/DOTAv1.zip`：DOTA-v1，2806 张遥感图、15 类；
- `dota8/dota8.zip`：8 张小型 OBB 联调集。
- `oxford_iiit_pet/The Oxford-IIIT Pet.zip`：7390张宠物图、37个品种；
- `oxford_iiit_pet/annotations.tar.gz`：7390张像素级 trimap 与3686个头部 XML 框。

数据准备命令：

```powershell
python main.py extract-hrsc --source data/raw/task_c/HRSC2016_dataset.zip.zip --output data/interim/hrsc2016
python main.py prepare-hrsc --source data/interim/hrsc2016 --output data/processed/hrsc2016
python main.py prepare-dota --source data/raw/task_c/dota8/dota8.zip --variant dota8 --output data/processed/dota8
python main.py prepare-dota --source data/raw/task_c/dotav1/DOTAv1.zip --variant dotav1 --output data/processed/dotav1
python main.py prepare-pets `
  --images-archive "data/raw/oxford_iiit_pet/The Oxford-IIIT Pet.zip" `
  --annotations-archive data/raw/oxford_iiit_pet/annotations.tar.gz `
  --output data/processed/oxford_iiit_pet
```

所有下载权重均使用断点续传、重试、跨进程锁、临时文件和 SHA-256 校验，避免网络中断产生“看似存在但内容损坏”的权重文件。

## 3. 任务 A：高精度前景分割与背景融合

任务 A 包含两条正式路线：遥感船舶使用 OBB 检测器生成旋转框/点提示后调用 MobileSAM；宠物场景先审计全部7390个图像--trimap 对，使用5867张可靠训练标注微调二分类 DeepLabV3-ResNet50，并在1468张可靠验证标注上报告 mIoU、Dice、Boundary F1。55个异常标注不会被误当作背景监督，其路径、哈希和隔离原因保存在 `segmentation_excluded.jsonl`。两条路线都支持形态学清理、羽化、Alpha 和 Poisson 融合。

```powershell
python main.py segment --image data/processed/hrsc2016/images/test/100000003.bmp `
  --backend sam --detector-weights runs/hrsc/train/weights/best.pt `
  --sam-weights mobile_sam.pt --device cuda:0 --blend alpha `
  --output runs/segmentation/hrsc_sam_alpha

python main.py segment --image data/processed/hrsc2016/images/test/100000003.bmp `
  --backend sam --detector-weights runs/hrsc/train/weights/best.pt `
  --sam-weights mobile_sam.pt --device cuda:0 --blend poisson `
  --output runs/segmentation/hrsc_sam_poisson

python main.py train-pet-seg --data data/processed/oxford_iiit_pet `
  --output runs/segmentation/oxford_pet_train --epochs 10 --batch 8 `
  --size 320 --device cuda:0
python main.py evaluate-pet-seg `
  --weights runs/segmentation/oxford_pet_train/best.pt `
  --data data/processed/oxford_iiit_pet `
  --output runs/segmentation/oxford_pet_evaluation/metrics.json --device cuda:0
python main.py segment --backend pet `
  --pet-weights runs/segmentation/oxford_pet_train/best.pt `
  --image data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg `
  --output runs/segmentation/oxford_pet_demo --blend alpha --device cuda:0
```

输出原图、二值/羽化掩膜、透明前景、融合结果和四联图。示例 Alpha 推理 825.75 ms、显存峰值 293.24 MB。由于 HRSC 没有像素级真值，额外用 OBB 做保守几何代理审计：掩膜位于 OBB 内的精度 97.15%，覆盖 OBB 面积 70.80%，IoU 69.36%；该指标不能替代像素级分割 mIoU。

Oxford-IIIT Pet 最佳检查点来自第9轮，在全部1468张质量合格验证标注上独立复评：mIoU 0.985295、Dice 0.990147、Boundary F1 0.946393、像素准确率 0.993390。检查点 SHA-256 为 `4c3924b02e5541661026e1999458c18b8bcb937ff528be9d4e5d718b889a7b0f`。

## 4. 任务 B：快速神经风格迁移

采用一次前向推理的 Fast Neural Style Transfer，不对每张输入做迭代优化。支持 5 个预训练风格（`candy`、`mosaic`、`pointilism`、`rain-princess`、`udnie`）、0--100 强度滑块、多尺度内容特征注入、掩膜内外双风格、目录批处理对比网格、摄像头 EMA/光流一致性和原图/参考图/结果三联实时预览。

```powershell
python main.py style-download --style mosaic
python main.py style `
  --source data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg `
  --style mosaic --strength 0.9 --content-preserve 0.15 --content-levels 2 `
  --reference models/style/references/mosaic.jpg `
  --output runs/style/oxford_pet_demo
python main.py style --source data/processed/oxford_iiit_pet/images/val `
  --style mosaic --strength 0.9 --content-preserve 0.15 --content-levels 2 `
  --reference models/style/references/mosaic.jpg `
  --output runs/style/oxford_pet_val_mosaic
python main.py style --source data/processed/oxford_iiit_pet/images/train `
  --style mosaic --strength 0.9 --content-preserve 0.15 --content-levels 2 `
  --reference models/style/references/mosaic.jpg `
  --output runs/style/oxford_pet_train_mosaic
python main.py style --source input.jpg --style mosaic --strength 0.9 `
  --content-preserve 0.15 --content-levels 2 `
  --reference models/style/references/mosaic.jpg `
  --output runs/style/demo
python main.py style --source input_folder --style candy --output runs/style/batch `
  --reference models/style/references/candy.jpg
python main.py style --source input.jpg --style mosaic --secondary-style candy `
  --mask region.png --output runs/style/spatial
python main.py style-webcam --style udnie --temporal-mode flow `
  --reference models/style/references/udnie.jpg
```

在 RTX 5070/ONNX Runtime CUDA 正式单图清单中，CUDA 内核预热 271.3 ms、稳态前向 4.533 ms/帧；两者分开记录，避免隐藏冷启动成本（首次安装后曾观测约 4.9 秒冷启动）。Windows WDDM 无法提供单进程显存时，前端明确标注使用整卡 NVML 显存回退值，本次为 655.84 MB。`style_manifest.json` 原子记录模型、后端、参数、层数、预热/稳态耗时和显存口径。

完整测试目录 453 张批处理的纯前向均值/中位数/P95 分别为 17.17/19.99/26.28 ms，输出 `runs/style/hrsc_gpu_batch/comparison_grid.png` 与逐图清单；单图最低 2.51 ms、最高 30.27 ms。

Oxford-IIIT Pet 全部7390张均已完成 mosaic 风格迁移：train 5913张的均值/中位数/P95 为5.99/5.64/8.70 ms，val 1477张为6.18/6.15/8.79 ms；两套结果均包含逐图清单和原图/参考图/结果对比网格。

本机摄像头 0 已完成两帧光流链路实测：640×480 读取成功，第二帧模型前向 2.862 ms，指标保存在 `runs/style/webcam_smoke/metrics.json`；测试帧在验证后删除，不落盘保存私人画面。

## 5. 任务 C：有向目标检测

内部统一旋转框表示为 `(cx, cy, w, h, angle_radians)`，训练模型为 Ultralytics Rotated YOLOv8。自定义评估使用凸多边形精确旋转 IoU和 101 点插值 AP。

```powershell
python main.py train-obb --data data/processed/hrsc2016/data.yaml --weights yolov8n-obb.pt `
  --epochs 50 --imgsz 1024 --batch 4 --device 0 --workers 0 `
  --project runs/hrsc --name train
python main.py predict-obb --weights runs/hrsc/train/weights/best.pt `
  --image demo.jpg --output runs/hrsc/prediction.png
python main.py evaluate-obb --weights runs/hrsc/train/weights/best.pt `
  --data data/processed/hrsc2016/data.yaml --split test `
  --output runs/hrsc/test_evaluation
```

正式测试集 453 张：自定义 `mAP@0.5 = 0.9490`，`mAP@0.5:0.95 = 0.6764`；验证集 181 张对应 0.9707/0.7142。预测同时输出旋转框 PNG 和 JSON（类别、置信度、角度、中心尺寸和四角坐标）。

## 6. 任务 D：错误归因与可解释性

按照精确旋转 IoU 将预测划分为 TP/FP/FN，对正确、误检和漏检案例提取 Eigen-CAM，统计目标框内/外响应比并生成框图、热力图、左右对比图、JSON 和 Markdown 建议报告。

```powershell
python main.py analyze-obb --weights runs/hrsc/train/weights/best.pt `
  --data data/processed/hrsc2016/data.yaml --split test `
  --output runs/hrsc/test_analysis --cases 5 --imgsz 1024 --device 0
```

全测试集统计：TP 1172、FP 222、FN 56；按图像主错误类型分为正确 278、FP 139、FN 29，另有 7 张背景正确图。正确/FP/FN 各抽取 5 个 CAM 案例，报告据此给出困难负样本、阈值扫描、小目标和高旋转 IoU 回归等改进建议。

## 7. 任务 E：清洗、增强与溯源

清洗检查覆盖损坏图、标签缺失、非法旋转框、空图、类别分布、分辨率和 SHA-256 重复图。Albumentations 同步变换图像与四角点，再拟合回 OBB；包含翻转、旋转、缩放/平移/错切、亮度对比度、HSV、灰度和噪声。

```powershell
python main.py clean-dataset --data data/processed/hrsc2016/data.yaml `
  --output runs/augmentation/hrsc_cleaning_report.json
python main.py augment-dataset --data data/processed/hrsc2016/data.yaml `
  --output data/processed/hrsc2016_augmented --copies 1
```

原始数据审计：有效，0 错误、0 重复。增强后训练集由 436 张增至 872 张，并输出 YOLO OBB、COCO 多边形、`provenance.jsonl`、数据集清单和前端可加载的 `augmentation_preview.png`；每条溯源记录含源文件/输出哈希、随机种子和变换摘要。

## 8. 任务 F：小样本生成与质量门禁

实现了三条路线，其中宠物迁移学习是新的正式生成主线：

1. **宠物正式主线：**从 NVIDIA 官方网络下载 `afhqcat.pkl` 与 `afhqdog.pkl`，不是随机初始化；按猫/狗拆分本地 Oxford-IIIT Pet，利用 trimap 前景范围生成主体对齐的 512×512 训练图，分别在 AFHQ Cat/AFHQ Dog 权重上执行 StyleGAN2-ADA 迁移微调。猫狗模型、训练集、输出目录和前端预览完全隔离；
2. **遥感研究对照：**亮度条件 StableDCGAN 使用谱归一化、DiffAugment、hinge loss、周期 R1、EMA、断点恢复与 OBB 船舶中心裁剪。其输出保留为失败分析对照，不作为最终生成主线；
3. **带标注扩充主线：**几何不变的前馈风格生成，标签逐字节复用并做哈希审计，避免生成外观破坏 OBB 几何。

宠物预训练迁移流程：

```powershell
python main.py pet-gan-prepare `
  --manifest data/processed/oxford_iiit_pet/manifest.jsonl `
  --output data/processed/oxford_iiit_pet_stylegan --resolution 512

python main.py pet-gan-train --species cat `
  --data data/processed/oxford_iiit_pet_stylegan/cat/oxford_cat_512.zip `
  --base-model models/generation/stylegan2_ada/afhqcat.pkl `
  --output runs/generation/oxford_pet/cat/train_smoke --kimg 1 --batch 1 `
  --snap 1 --workers 1 --seed 42

python main.py pet-gan-train --species dog `
  --data data/processed/oxford_iiit_pet_stylegan/dog/oxford_dog_512.zip `
  --base-model models/generation/stylegan2_ada/afhqdog.pkl `
  --output runs/generation/oxford_pet/dog/train_smoke --kimg 1 --batch 1 `
  --snap 1 --workers 1 --seed 43

python main.py pet-gan-generate --species cat `
  --checkpoint runs/generation/oxford_pet/cat/train_smoke/00003-oxford_cat_512-mirror-paper512-gamma2-kimg1-batch1-ada-target0.6-color-resumecustom-freezed4/network-snapshot-000001.pkl `
  --output runs/generation/oxford_pet/cat/generated --count 64 --seed 0 --trunc 0.7
```

每张生成图的 JSONL 溯源记录类别、种子、截断强度、微调检查点路径与 SHA-256、StyleGAN2-ADA 上游提交、Python/PyTorch/CUDA/GPU 环境和后处理链，并直接嵌入微调血缘：官方基础权重来源/哈希、本地训练 ZIP/哈希、微调配置以及训练溯源文件哈希。前端可以切换猫/狗、从官方权重开始微调、逐张缩放查看、显示批次及单图指标、人工打 1–5 分并按分数归档。

本机已完成的正式短程迁移实验为每类 1 kimg（1000 张图像曝光），不是从零训练。猫/狗分别耗时 1166.64/1180.45 秒；猫检查点 SHA-256 为 `9cbeb01a777789ae25ff3bc8d775ba1c9c562713734e50d200a12e192a61bc3e`，狗为 `a21735749a11889722a15c79e3c7eb98696e865b4c38a216c36f7bc69a5c3688`。以相同种子 0–63 和相同 64 张真实验证图比较：

- 猫：FID 116.0595→115.1124（下降 0.82%），KID 0.049702→0.047872（下降 3.68%），最近邻 SSIM 0.226735→0.232672（提高 2.62%）；
- 狗：FID 183.0173→180.5793（下降 1.33%），KID 0.092707→0.089508（下降 3.45%），最近邻 SSIM 0.218703→0.221800（提高 1.42%）。

这是 64 对 64 的同协议相对比较，证明微调方向有效，但不作为大样本绝对 FID 声明。完整数据见 `runs/generation/oxford_pet/transfer_comparison.json`，对比图见 `runs/generation/oxford_pet/pretrained_vs_finetuned.png`。若需要更充分训练，可从上述 `network-snapshot-000001.pkl` 继续，而不必重新下载或从零开始。

原遥感 GAN 对照流程仍可复现：

```powershell
python main.py gan-prepare-crops --images data/processed/hrsc2016/images/train `
  --labels data/processed/hrsc2016/labels/train `
  --output data/processed/hrsc2016_gan_ship_crops/train `
  --output-size 256 --context 0.35 --max-per-image 2
python main.py gan-train --images data/processed/hrsc2016_gan_ship_crops/train `
  --epochs 300 --batch 16 --size 128 --device cuda:0 `
  --output runs/generation/hrsc_cgan_ship_crops_128
python main.py gan-generate `
  --checkpoint runs/generation/hrsc_cgan_ship_crops_128/epoch_0300.pt `
  --count 200 --seed 42 --device cuda:0 `
  --output runs/generation/hrsc_cgan_ship_crops_128_best
python main.py style-generate-dataset --data data/processed/hrsc2016/data.yaml `
  --output data/processed/hrsc2016_style_generated --style mosaic
python main.py style-evaluate-paired `
  --metadata data/processed/hrsc2016_style_generated/generation_metadata.jsonl `
  --output runs/generation/style_paired_quality.json --max-images 200
python main.py gan-evaluate --real data/processed/hrsc2016/images/train `
  --generated runs/generation/style_only `
  --output runs/generation/style_fid_kid_ssim.json --max-images 200 --device cuda:0
```

质量结论：

- 风格生成：200 张配对 SSIM 均值 0.6032、P05 0.3811、PSNR 13.71 dB、OBB 标签哈希一致率 100%，质量门禁通过；
- 分布指标：FID 276.75、KID 0.2222、最近邻 SSIM 0.4061；FID 较高符合有意域外观迁移，不能单独作为几何正确性的判据；
- 旧64×64亮度条件 GAN 从300轮续训到500轮后，FID 333.88→333.30、KID 0.2676→0.2576，提升有限；
- 新128×128船舶中心条件 GAN 使用714张可追溯裁剪训练，最佳300轮检查点在同一船舶中心真实集上取得 FID 273.33、KID 0.1838、最近邻 SSIM 0.4315；相对旧模型同分布基线 FID 320.53/KID 0.2496，分别下降14.7%/26.4%，且通过多样性门禁；
- 继续训练到500轮后 FID/KID 回升到287.13/0.1970，因此正式选择 `epoch_0300.pt` 而非最后一轮。视觉船体纹理明显改善，但局部伪影仍未满足生产准入，继续作为实验生成结果隔离保存。

FID 使用标准 Inception-v3 2048 维池化特征，并用经验协方差的等价低秩奇异值公式计算协方差平方根迹，避免小样本下 2048×2048 秩亏矩阵的数值不稳定。

## 9. 工程可靠性

- 统一 CLI 和 PySide6 四页导航覆盖 A–F：三个实验主页只保留常用命令、结果、指标、翻页与缩放，模型/路径/阈值/训练参数集中到独立设置页；
- 权重下载支持续传、重试、哈希、进程锁；
- JSON、检查点和溯源记录使用临时文件后原子替换；
- GAN 可恢复模型、优化器与 RNG 状态；
- 数据增强和生成固定种子、记录哈希、可审计复现；
- `scripts/verify_delivery.py` 对 A–F 关键指标和文件实施自动质量门禁；
- Windows DataLoader 默认 `workers=0`，同时兼容 Linux/GPU 和 CPU 退化运行。

## 10. 主要产物

- `runs/segmentation/hrsc_sam_alpha/`、`hrsc_sam_poisson/`：任务 A；
- `runs/segmentation/oxford_pet_train/`、`oxford_pet_evaluation/`、`oxford_pet_demo/`：任务 A 宠物训练、全验证集指标和融合示例；
- `runs/style/hrsc_gpu_demo/`、`hrsc_gpu_batch/`、`hrsc_spatial_demo/`：任务 B 遥感结果；
- `runs/style/oxford_pet_demo/`、`oxford_pet_train_mosaic/`、`oxford_pet_val_mosaic/`：任务 B 宠物单图及全部 7390 张批处理结果；
- `runs/hrsc/train/`、`test_evaluation/`：任务 C；
- `runs/hrsc/test_analysis/`：任务 D；
- `data/processed/hrsc2016_augmented/`：任务 E；
- `data/processed/hrsc2016_style_generated/`、`runs/generation/`：任务 F 遥感对照；
- `data/processed/oxford_iiit_pet_stylegan/`、`models/generation/stylegan2_ada/`、`runs/generation/oxford_pet/`：任务 F 宠物数据、网上基础权重、微调检查点、64 张生成批次、指标与溯源；
- `docs/final_acceptance.json`：机器可读验收报告；
- `output/report/智能计算综合实训_A-F_实验报告.tex`：完整 LaTeX 报告。

在安装 TeX Live/MiKTeX 后，从 `output/report` 目录连续运行两次 XeLaTeX 即可生成目录与交叉引用：

```powershell
xelatex -interaction=nonstopmode 智能计算综合实训_A-F_实验报告.tex
xelatex -interaction=nonstopmode 智能计算综合实训_A-F_实验报告.tex
```

演示视频属于技术文档中的可选项，程序已提供完整 UI，最终提交前可自行录制 2–3 分钟操作视频。
