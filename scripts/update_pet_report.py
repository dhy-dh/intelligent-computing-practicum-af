from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "output" / "report" / "generated"


def _load(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"Required Oxford Pet result is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(text.rstrip() + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _pct(value: Any) -> str:
    return f"{100.0 * float(value):.2f}\\%"


def _ms(value: Any) -> str:
    return f"{float(value):.2f} ms/图"


def main() -> int:
    metrics = _load("runs/segmentation/oxford_pet_evaluation/metrics.json")
    train = _load("runs/style/oxford_pet_train_mosaic/style_manifest.json")
    val = _load("runs/style/oxford_pet_val_mosaic/style_manifest.json")
    single = _load("runs/style/oxford_pet_demo/style_manifest.json")

    if int(metrics["images"]) != 1468:
        raise ValueError(f"Expected 1468 quality-screened validation masks, got {metrics['images']}")
    if int(train["count"]) != 5913 or int(val["count"]) != 1477:
        raise ValueError(
            "Oxford Pet style manifests must cover train=5913 and val=1477; "
            f"got train={train['count']}, val={val['count']}"
        )

    a_fragment = rf"""
\subsection{{Oxford-IIIT Pet 真实掩膜结果}}

以下指标由最佳检查点在 1468 张通过质量筛选的验证图上重新前向计算。全量 1477 张验证图均经过审计，其中 9 张因不在官方有效列表或 trimap 无前景像素而隔离；trimap 不确定边界不参与混淆矩阵，因而结果是像素级真实标注而非检测框代理。

\begin{{table}}[H]\centering
\begin{{tabularx}}{{\linewidth}}{{p{{4.2cm}}p{{3cm}}Y}}
\toprule
\textbf{{指标}} & \textbf{{结果}} & \textbf{{评估范围}}\\
\midrule
前景 IoU & {float(metrics['foreground_iou']):.4f} & 宠物前景像素\\
背景 IoU & {float(metrics['background_iou']):.4f} & 非宠物背景像素\\
mIoU & {float(metrics['mean_iou']):.4f} & 前景与背景 IoU 宏平均\\
Dice & {float(metrics['dice']):.4f} & 前景重叠质量\\
Precision / Recall & {float(metrics['precision']):.4f} / {float(metrics['recall']):.4f} & 前景像素查准率/查全率\\
像素准确率 & {_pct(metrics['pixel_accuracy'])} & 所有有效标注像素\\
Boundary F1 & {float(metrics['boundary_f1']):.4f} & 2 像素容差边界匹配\\
\bottomrule
\end{{tabularx}}
\end{{table}}

\reportfig{{runs/segmentation/oxford_pet_evaluation/evaluation_preview.png}}{{Oxford-IIIT Pet 验证样例：原图、真实前景、预测前景与预测叠加}}
\reportfig{{runs/segmentation/oxford_pet_demo/comparison.png}}{{宠物任意输入图的原图、实际背景、掩膜、RGBA 前景和 Alpha 融合五联结果}}
"""

    backend = str(train.get("backend", single.get("inference_backend", "前馈模型")))
    b_fragment = rf"""
\subsection{{Oxford-IIIT Pet 全量批处理结果}}

任务 B 对 Oxford-IIIT Pet 的训练、验证目录全部执行一次前馈风格迁移，共 7390 张，未抽样替代。两个划分分别保存逐图耗时记录、输出路径、对比网格和汇总清单。

\begin{{table}}[H]\centering
\begin{{tabularx}}{{\linewidth}}{{p{{3.4cm}}YY}}
\toprule
\textbf{{指标}} & \textbf{{train}} & \textbf{{val}}\\
\midrule
实际处理图像 & {int(train['count'])} & {int(val['count'])}\\
平均前向耗时 & {_ms(train['mean_elapsed_ms'])} & {_ms(val['mean_elapsed_ms'])}\\
中位数前向耗时 & {_ms(train['median_elapsed_ms'])} & {_ms(val['median_elapsed_ms'])}\\
P95 前向耗时 & {_ms(train['p95_elapsed_ms'])} & {_ms(val['p95_elapsed_ms'])}\\
推理后端 & \multicolumn{{2}}{{l}}{{{backend}}}\\
\bottomrule
\end{{tabularx}}
\end{{table}}

\reportfig{{runs/style/oxford_pet_train_mosaic/comparison_grid.png}}{{Oxford-IIIT Pet 训练划分批量风格迁移对比网格}}
\reportfig{{runs/style/oxford_pet_val_mosaic/comparison_grid.png}}{{Oxford-IIIT Pet 验证划分批量风格迁移对比网格}}
"""

    _atomic_write(GENERATED / "oxford_pet_a_results.tex", a_fragment)
    _atomic_write(GENERATED / "oxford_pet_b_results.tex", b_fragment)
    print(
        json.dumps(
            {
                "a_metrics": metrics,
                "b_train_count": train["count"],
                "b_val_count": val["count"],
                "generated": [
                    str(GENERATED / "oxford_pet_a_results.tex"),
                    str(GENERATED / "oxford_pet_b_results.tex"),
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
