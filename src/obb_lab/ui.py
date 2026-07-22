from __future__ import annotations

import html
import json
import traceback
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)


STYLE_REFERENCE_DIR = Path("models/style/references")
STYLE_NAMES = ("mosaic", "candy", "udnie", "rain-princess", "pointilism")


def style_reference_path(style: str) -> Path | None:
    """Return the matching preview image for a style name or model path."""
    model_name = Path(style.strip()).stem.lower().replace("_", "-")
    for name in STYLE_NAMES:
        if model_name == name or model_name.startswith(f"{name}-"):
            return STYLE_REFERENCE_DIR / f"{name}.jpg"
    return None


class Worker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, job: Callable[[], Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job = job

    def run(self) -> None:
        try:
            self.succeeded.emit(self.job())
        except Exception:
            self.failed.emit(traceback.format_exc())


class ImagePane(QLabel):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 220)
        self.setStyleSheet("border:1px solid #888; background:#202124; color:#ddd")
        self._path: Path | None = None

    def set_path(self, path: str | Path) -> None:
        self._path = Path(path)
        pixmap = QPixmap(str(self._path))
        if pixmap.isNull():
            self.setText(f"无法预览：{self._path}")
            return
        self.setPixmap(
            pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def set_array(self, rgb: Any) -> None:
        import numpy as np

        array = np.ascontiguousarray(rgb)
        image = QImage(
            array.data,
            array.shape[1],
            array.shape[0],
            array.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._path = None
        self.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().resizeEvent(event)
        if self._path:
            self.set_path(self._path)


class ZoomableImagePane(QGraphicsView):
    """Fit-to-window image view with slider/buttons and Ctrl+wheel zoom support."""

    zoomChanged = Signal(int)

    def __init__(self, text: str) -> None:
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setMinimumSize(320, 220)
        self.setStyleSheet("border:1px solid #888; background:#202124; color:#ddd")
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # fitInView() can toggle automatic scrollbars, which emits another resize event
        # and can create an endless fit/resize loop for large side-by-side previews.
        # Hidden scrollbars keep the viewport stable while ScrollHandDrag still pans.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._placeholder = text
        self._path: Path | None = None
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._zoom_percent = 100
        self._applying_zoom = False
        self._show_placeholder(text)

    @property
    def zoom_percent(self) -> int:
        return self._zoom_percent

    def _show_placeholder(self, text: str) -> None:
        self._scene.clear()
        self._pixmap_item = None
        item = self._scene.addText(text)
        item.setDefaultTextColor(Qt.GlobalColor.lightGray)

    def set_path(self, path: str | Path) -> None:
        self._path = Path(path)
        pixmap = QPixmap(str(self._path))
        if pixmap.isNull():
            self._show_placeholder(f"无法预览：{self._path}")
            return
        self._set_pixmap(pixmap)

    def set_array(self, rgb: Any) -> None:
        import numpy as np

        array = np.ascontiguousarray(rgb)
        image = QImage(
            array.data,
            array.shape[1],
            array.shape[0],
            array.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._path = None
        self._set_pixmap(QPixmap.fromImage(image))

    def _set_pixmap(self, pixmap: QPixmap) -> None:
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self._apply_zoom()

    def clear(self, text: str | None = None) -> None:
        self._path = None
        self._show_placeholder(text or self._placeholder)

    def set_zoom(self, percent: int) -> None:
        selected = max(25, min(400, int(percent)))
        if selected == self._zoom_percent:
            return
        self._zoom_percent = selected
        self._apply_zoom()
        self.zoomChanged.emit(selected)

    def fit_to_window(self) -> None:
        self.set_zoom(100)
        self._apply_zoom()

    def _apply_zoom(self) -> None:
        if self._pixmap_item is None or self._applying_zoom:
            return
        self._applying_zoom = True
        try:
            self.resetTransform()
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
            factor = self._zoom_percent / 100.0
            self.scale(factor, factor)
        finally:
            self._applying_zoom = False

    def wheelEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            step = 10 if event.angleDelta().y() > 0 else -10
            self.set_zoom(self._zoom_percent + step)
            event.accept()
            return
        super().wheelEvent(event)

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().resizeEvent(event)
        self._apply_zoom()


def _zoom_controls(view: ZoomableImagePane) -> tuple[QWidget, QSlider, QLabel]:
    controls = QWidget()
    layout = QHBoxLayout(controls)
    layout.setContentsMargins(0, 0, 0, 0)
    zoom_out = QPushButton("－")
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(25, 400)
    slider.setValue(100)
    slider.setMinimumWidth(150)
    label = QLabel("100%")
    label.setMinimumWidth(50)
    zoom_in = QPushButton("＋")
    fit = QPushButton("适应窗口")
    zoom_out.clicked.connect(lambda: slider.setValue(slider.value() - 10))
    zoom_in.clicked.connect(lambda: slider.setValue(slider.value() + 10))
    fit.clicked.connect(view.fit_to_window)

    def update(percent: int) -> None:
        label.setText(f"{percent}%")
        view.set_zoom(percent)

    slider.valueChanged.connect(update)
    view.zoomChanged.connect(slider.setValue)
    layout.addWidget(QLabel("缩放（Ctrl+滚轮）"))
    layout.addWidget(zoom_out)
    layout.addWidget(slider, 1)
    layout.addWidget(label)
    layout.addWidget(zoom_in)
    layout.addWidget(fit)
    return controls, slider, label


def _path_row(edit: QLineEdit, mode: str = "file") -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    button = QPushButton("浏览")

    def browse() -> None:
        if mode == "dir":
            value = QFileDialog.getExistingDirectory(row, "选择目录", edit.text() or ".")
        elif mode == "save":
            value, _ = QFileDialog.getSaveFileName(row, "选择输出文件", edit.text() or ".")
        else:
            value, _ = QFileDialog.getOpenFileName(row, "选择文件", edit.text() or ".")
        if value:
            edit.setText(value)

    button.clicked.connect(browse)
    layout.addWidget(edit, 1)
    layout.addWidget(button)
    return row


def _percent_slider(value: int) -> tuple[QWidget, QSlider, QLabel]:
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100)
    slider.setValue(value)
    label = QLabel(f"{value}%")
    label.setMinimumWidth(45)
    slider.valueChanged.connect(lambda current: label.setText(f"{current}%"))
    layout.addWidget(slider, 1)
    layout.addWidget(label)
    return container, slider, label


class StyleWebcamDialog(QDialog):
    """PySide6 embedded original/reference/result real-time preview."""

    def __init__(
        self,
        engine: Any,
        reference: Path | None,
        strength: float,
        content_preserve: float,
        content_levels: int,
        temporal_mode: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        import cv2

        self.setWindowTitle("任务 B：实时三联风格迁移（关闭窗口即可退出）")
        self.resize(1420, 650)
        self.engine = engine
        self.strength = strength
        self.content_preserve = content_preserve
        self.content_levels = content_levels
        self.temporal_mode = temporal_mode
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            raise RuntimeError("无法打开摄像头 0")
        self.engine.reset_temporal_state()
        self.reference_rgb = None
        if reference and reference.is_file():
            from PIL import Image

            import numpy as np

            self.reference_rgb = np.asarray(Image.open(reference).convert("RGB"))
        layout = QVBoxLayout(self)
        panes = QWidget()
        pane_layout = QHBoxLayout(panes)
        self.original_pane = ImagePane("原始视频")
        self.reference_pane = ImagePane("风格参考图")
        self.result_pane = ImagePane("迁移结果")
        for pane in (self.original_pane, self.reference_pane, self.result_pane):
            pane_layout.addWidget(pane, 1)
        if self.reference_rgb is not None:
            self.reference_pane.set_array(self.reference_rgb)
        self.metrics = QLabel("正在初始化摄像头……")
        self.metrics.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(panes, 1)
        layout.addWidget(self.metrics)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        self.timer.start(1)

    def _next_frame(self) -> None:
        import cv2

        ok, frame = self.capture.read()
        if not ok:
            self.metrics.setText("摄像头读取失败")
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.engine.transfer(
            rgb,
            strength=self.strength,
            content_preserve=self.content_preserve,
            content_levels=self.content_levels,
            temporal_mode=self.temporal_mode,
            max_side=640,
        )
        self.original_pane.set_array(rgb)
        self.result_pane.set_array(result.styled_rgb)
        fps = 1000.0 / max(result.elapsed_ms, 1e-6)
        self.metrics.setText(
            f"推理 {result.elapsed_ms:.1f} ms/帧（{fps:.1f} FPS） | "
            f"GPU 显存 {result.gpu_memory_mb:.1f} MB（{result.gpu_memory_scope}） | "
            f"{result.inference_backend} | "
            f"时序优化：{self.temporal_mode}"
        )

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self.timer.stop()
        self.capture.release()
        self.engine.reset_temporal_state()
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("智能计算综合实验 A-F 工作台")
        self.resize(1500, 980)
        self._workers: set[Worker] = set()
        self._webcam_dialog: StyleWebcamDialog | None = None
        self.tabs = QTabWidget()
        self.experiment_one_page = self._experiment_one()
        self.experiment_two_page = self._experiment_two()
        self.experiment_three_page = self._experiment_three()
        self.tabs.addTab(self.experiment_one_page, "实验一 · 分割与风格")
        self.tabs.addTab(self.experiment_two_page, "实验二 · 检测与解释")
        self.tabs.addTab(self.experiment_three_page, "实验三 · 增强与生成")
        self.settings_page = self._settings_page()
        self.tabs.addTab(self.settings_page, "参数设置")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setPlaceholderText("运行日志和指标将在这里显示")
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.addWidget(self.tabs, 4)
        layout.addWidget(self.log, 1)
        self.setCentralWidget(body)
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #f5f7fa; color: #202124;
                                   font-family: "Microsoft YaHei UI", "Segoe UI"; }
            QTabWidget::pane { border: 1px solid #d6dbe3; background: #ffffff; border-radius: 8px; }
            QTabBar::tab { padding: 10px 22px; margin: 3px 2px 0 0; border-radius: 6px; }
            QTabBar::tab:selected { background: #e8f1fb; color: #0f5fa8; font-weight: 600; }
            QTabBar::tab:hover:!selected { background: #edf0f4; }
            QGroupBox { background: #ffffff; border: 1px solid #dfe3e8; border-radius: 8px;
                        margin-top: 12px; padding: 10px; font-weight: 600; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
            QPushButton { background: #ffffff; border: 1px solid #c8ced8; border-radius: 5px;
                          padding: 7px 13px; min-height: 20px; }
            QPushButton:hover { background: #edf5fd; border-color: #5596d1; }
            QPushButton:pressed { background: #dcecfb; }
            QPushButton#settingsButton { background: #eef1f5; color: #364152; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
                background: #ffffff; border: 1px solid #cfd5dd; border-radius: 4px; padding: 4px;
            }
            QScrollArea { border: 0; background: transparent; }
            QLabel#pageDescription { color: #667085; }
            """
        )
        self.statusBar().showMessage("就绪")

    def _command_bar(
        self,
        title: str,
        description: str,
        settings_index: int,
        actions: list[tuple[str, Callable[[], None]]],
    ) -> QGroupBox:
        card = QGroupBox(title)
        layout = QHBoxLayout(card)
        if description:
            label = QLabel(description)
            label.setObjectName("pageDescription")
            label.setWordWrap(True)
            layout.addWidget(label, 1)
        for text, callback in actions:
            button = QPushButton(text)
            button.clicked.connect(callback)
            layout.addWidget(button)
        if not description:
            layout.addStretch(1)
        settings = QPushButton("参数设置")
        settings.setObjectName("settingsButton")
        settings.clicked.connect(lambda: self._open_settings(settings_index))
        layout.addWidget(settings)
        return card

    @staticmethod
    def _result_card(title: str, content: QWidget) -> QGroupBox:
        card = QGroupBox(title)
        layout = QVBoxLayout(card)
        layout.addWidget(content)
        return card

    def _settings_section(
        self,
        description: str,
        experiment_index: int,
        groups: tuple[QGroupBox, ...],
    ) -> QWidget:
        page = QWidget()
        page_layout = QVBoxLayout(page)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(4, 2, 4, 2)
        label = QLabel(description)
        label.setObjectName("pageDescription")
        label.setWordWrap(True)
        back = QPushButton(f"返回实验{experiment_index + 1}")
        back.clicked.connect(lambda: self.tabs.setCurrentIndex(experiment_index))
        header_layout.addWidget(label, 1)
        header_layout.addWidget(back)
        page_layout.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_body = QWidget()
        scroll_layout = QVBoxLayout(scroll_body)
        for group in groups:
            scroll_layout.addWidget(group)
        scroll_layout.addStretch(1)
        scroll.setWidget(scroll_body)
        page_layout.addWidget(scroll, 1)
        return page

    def _settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("参数设置")
        heading.setStyleSheet("font-size: 22px; font-weight: 650; color: #1f2937; padding: 8px 4px 0 4px")
        summary = QLabel(
            "这里集中管理模型、路径、阈值和训练参数。三个实验主页只保留常用操作、结果预览、翻页与缩放。"
        )
        summary.setObjectName("pageDescription")
        layout.addWidget(heading)
        layout.addWidget(summary)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.addTab(
            self._settings_section(
                "任务 A/B：分割后端、融合参数、风格模型、空间掩膜和视频一致性设置。",
                0,
                self._settings_one_groups,
            ),
            "实验一 · A/B",
        )
        self.settings_tabs.addTab(
            self._settings_section(
                "任务 C/D：检测权重、图片目录、训练参数、置信度和分析模式。",
                1,
                self._settings_two_groups,
            ),
            "实验二 · C/D",
        )
        self.settings_tabs.addTab(
            self._settings_section(
                "任务 E/F：增强份数、宠物微调数据、模型、生成参数和人工评分设置。",
                2,
                self._settings_three_groups,
            ),
            "实验三 · E/F",
        )
        layout.addWidget(self.settings_tabs, 1)
        return page

    def _open_settings(self, section_index: int) -> None:
        self.settings_tabs.setCurrentIndex(section_index)
        self.tabs.setCurrentWidget(self.settings_page)

    def _experiment_one(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        segmentation = QGroupBox("任务 A：语义分割、前景提取与融合")
        form = QFormLayout(segmentation)
        self.ab_preset = QComboBox()
        self.ab_preset.addItem("Oxford-IIIT Pet 宠物", "pet")
        self.ab_preset.addItem("HRSC2016 遥感船舶", "hrsc")
        self.seg_image = QLineEdit("data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg")
        self.seg_background = QLineEdit()
        self.seg_output = QLineEdit("runs/segmentation/oxford_pet_demo")
        self.seg_backend = QComboBox()
        self.seg_backend.addItem("宠物专用：Oxford Pet DeepLabV3", "pet")
        self.seg_backend.addItem("高精度：Rotated YOLO + MobileSAM", "sam")
        self.seg_backend.addItem("通用语义：DeepLabV3", "deeplab")
        self.seg_pet_data = QLineEdit("data/processed/oxford_iiit_pet")
        self.seg_pet_weights = QLineEdit("runs/segmentation/oxford_pet_train/best.pt")
        self.seg_detector = QLineEdit("runs/hrsc/train/weights/best.pt")
        self.seg_sam = QLineEdit("mobile_sam.pt")
        self.seg_threshold = QDoubleSpinBox()
        self.seg_threshold.setRange(0.05, 0.95)
        self.seg_threshold.setSingleStep(0.05)
        self.seg_threshold.setValue(0.45)
        self.seg_feather = QSpinBox()
        self.seg_feather.setRange(0, 51)
        self.seg_feather.setSingleStep(2)
        self.seg_feather.setValue(9)
        self.seg_blend = QComboBox()
        self.seg_blend.addItems(["alpha", "poisson"])
        form.addRow("A/B 演示数据", self.ab_preset)
        form.addRow("输入图像", _path_row(self.seg_image))
        form.addRow("新背景（可选）", _path_row(self.seg_background))
        form.addRow("输出目录", _path_row(self.seg_output, "dir"))
        form.addRow("分割后端", self.seg_backend)
        form.addRow("宠物数据目录", _path_row(self.seg_pet_data, "dir"))
        form.addRow("宠物分割权重", _path_row(self.seg_pet_weights))
        form.addRow("旋转检测权重", _path_row(self.seg_detector))
        form.addRow("MobileSAM 权重", _path_row(self.seg_sam))
        form.addRow("掩膜阈值", self.seg_threshold)
        form.addRow("羽化半径", self.seg_feather)
        form.addRow("融合方式", self.seg_blend)
        seg_button = QPushButton("运行分割与融合")
        seg_button.clicked.connect(self._run_segmentation)
        seg_preview = QPushButton("查看已有五联结果")
        seg_preview.clicked.connect(self._preview_segmentation)
        pet_eval = QPushButton("评估宠物 mIoU/Dice")
        pet_eval.clicked.connect(self._run_pet_evaluation)
        seg_buttons = QWidget()
        seg_buttons_layout = QHBoxLayout(seg_buttons)
        seg_buttons_layout.setContentsMargins(0, 0, 0, 0)
        seg_buttons_layout.addWidget(seg_button)
        seg_buttons_layout.addWidget(seg_preview)
        seg_buttons_layout.addWidget(pet_eval)
        form.addRow(seg_buttons)
        self.seg_metrics = QPlainTextEdit()
        self.seg_metrics.setReadOnly(True)
        self.seg_metrics.setMaximumHeight(105)
        self.seg_metrics.setPlaceholderText("Oxford Pet 的 mIoU、Dice、Boundary F1 将在这里显示")

        style = QGroupBox("任务 B：快速神经风格迁移")
        style_form = QFormLayout(style)
        self.style_source = QLineEdit("data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg")
        self.style_name = QComboBox()
        self.style_name.setEditable(True)
        self.style_name.addItems(STYLE_NAMES)
        self.style_secondary = QComboBox()
        self.style_secondary.setEditable(True)
        self.style_secondary.addItems(["", "candy", "udnie", "mosaic", "rain-princess", "pointilism"])
        self.style_reference = QLineEdit("models/style/references/mosaic.jpg")
        self.style_mask = QLineEdit()
        self.style_output = QLineEdit("runs/style/oxford_pet_ui_demo")
        strength_row, self.style_strength, self.style_strength_label = _percent_slider(90)
        content_row, self.style_content, self.style_content_label = _percent_slider(15)
        self.style_content_levels = QSpinBox()
        self.style_content_levels.setRange(0, 5)
        self.style_content_levels.setValue(2)
        self.style_content_levels.setToolTip("0=关闭；1 保留细边缘；更高层同时保留更粗尺度结构")
        self.style_temporal = QComboBox()
        self.style_temporal.addItem("光流约束（推荐）", "flow")
        self.style_temporal.addItem("指数时序平滑", "ema")
        style_form.addRow("输入图像/目录", _path_row(self.style_source))
        style_form.addRow("风格名或 .onnx/.t7 模型", self.style_name)
        style_form.addRow("掩膜外第二风格（可选）", self.style_secondary)
        style_form.addRow("风格示意图（随主风格自动切换）", _path_row(self.style_reference))
        style_form.addRow("空间掩膜（白=主风格，黑=第二风格）", _path_row(self.style_mask))
        style_form.addRow("输出目录", _path_row(self.style_output, "dir"))
        style_form.addRow("风格强度滑块", strength_row)
        style_form.addRow("内容保留度", content_row)
        style_form.addRow("内容特征注入层数", self.style_content_levels)
        style_form.addRow("视频帧间一致性", self.style_temporal)
        buttons = QWidget()
        button_layout = QHBoxLayout(buttons)
        button_layout.setContentsMargins(0, 0, 0, 0)
        style_button = QPushButton("处理图像/批量目录")
        style_button.clicked.connect(self._run_style)
        webcam_button = QPushButton("打开前台实时三联摄像头")
        webcam_button.clicked.connect(self._run_webcam)
        style_preview = QPushButton("查看已有三联/网格")
        style_preview.clicked.connect(self._preview_style)
        button_layout.addWidget(style_button)
        button_layout.addWidget(webcam_button)
        button_layout.addWidget(style_preview)
        style_form.addRow(buttons)
        self.ab_preset.currentIndexChanged.connect(self._apply_ab_preset)

        previews = QWidget()
        preview_layout = QHBoxLayout(previews)
        self.input_preview = ImagePane("原始图像")
        self.reference_preview = ImagePane("背景 / 风格参考图")
        self.output_preview = ImagePane("完整结果预览")
        preview_layout.addWidget(self.input_preview)
        preview_layout.addWidget(self.reference_preview)
        preview_layout.addWidget(self.output_preview)
        self.style_name.currentTextChanged.connect(self._apply_style_reference)
        self._apply_style_reference(self.style_name.currentText())
        self.style_metrics = QLabel("运行任务 B 后显示推理耗时与 GPU 显存")
        self.style_metrics.setWordWrap(True)
        self.style_metrics.setMinimumHeight(72)
        self.style_metrics.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._settings_one_groups = (segmentation, style)
        layout.addWidget(
            self._command_bar(
                "任务 A · 前景提取与融合",
                "",
                0,
                [
                    ("运行分割与融合", self._run_segmentation),
                    ("加载已有结果", self._preview_segmentation),
                    ("评估宠物指标", self._run_pet_evaluation),
                ],
            )
        )
        layout.addWidget(
            self._command_bar(
                "任务 B · 快速风格迁移",
                "",
                0,
                [
                    ("处理图像/目录", self._run_style),
                    ("实时摄像头", self._run_webcam),
                    ("加载三联/网格", self._preview_style),
                ],
            )
        )
        layout.addWidget(previews, 1)
        result_cards = QWidget()
        result_layout = QHBoxLayout(result_cards)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.addWidget(self._result_card("任务 A 真实掩膜指标", self.seg_metrics), 1)
        result_layout.addWidget(self._result_card("任务 B 推理性能", self.style_metrics), 1)
        layout.addWidget(result_cards)
        return page

    def _experiment_two(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        group = QGroupBox("任务 C/D：Rotated YOLOv8、旋转 IoU mAP、TP/FP/FN 与 Eigen-CAM")
        form = QFormLayout(group)
        self.obb_data = QLineEdit("data/processed/hrsc2016/data.yaml")
        self.obb_weights = QLineEdit("runs/hrsc/train/weights/best.pt")
        self.obb_image = QLineEdit("data/processed/hrsc2016/images/test/100000003.bmp")
        self.obb_input_folder = QLineEdit("data/processed/hrsc2016/images/test")
        self.obb_output = QLineEdit("runs/hrsc")
        self.obb_epochs = QSpinBox()
        self.obb_epochs.setRange(1, 1000)
        self.obb_epochs.setValue(50)
        self.obb_imgsz = QSpinBox()
        self.obb_imgsz.setRange(128, 2048)
        self.obb_imgsz.setSingleStep(32)
        self.obb_imgsz.setValue(1024)
        self.obb_conf = QDoubleSpinBox()
        self.obb_conf.setRange(0.001, 0.99)
        self.obb_conf.setDecimals(3)
        self.obb_conf.setValue(0.25)
        self.obb_split = QComboBox()
        self.obb_split.addItems(["test", "val", "train"])
        self.obb_view_mode = QComboBox()
        self.obb_view_mode.addItem("检测框结果", "prediction")
        self.obb_view_mode.addItem("当前图片错误分析 + Eigen-CAM", "analysis")
        form.addRow("数据集 YAML", _path_row(self.obb_data))
        form.addRow("权重", _path_row(self.obb_weights))
        form.addRow("待检测图像", _path_row(self.obb_image))
        form.addRow("待检测图片文件夹", _path_row(self.obb_input_folder, "dir"))
        form.addRow("输出目录", _path_row(self.obb_output, "dir"))
        form.addRow("训练轮数", self.obb_epochs)
        form.addRow("输入尺寸", self.obb_imgsz)
        form.addRow("置信度", self.obb_conf)
        form.addRow("评估/分析划分", self.obb_split)
        form.addRow("右侧显示内容", self.obb_view_mode)
        buttons = QWidget()
        button_layout = QHBoxLayout(buttons)
        button_layout.setContentsMargins(0, 0, 0, 0)
        for text, callback in [
            ("训练", self._run_obb_train),
            ("检测并画旋转框", self._run_obb_predict),
            ("批量检测当前文件夹", self._run_obb_batch_predict),
            ("计算旋转 IoU mAP", self._run_obb_evaluate),
            ("当前图片错误与热力图", self._run_obb_image_analysis),
            ("全数据集错误统计", self._run_obb_analysis),
            ("查看已有正式结果", self._preview_obb_results),
        ]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            button_layout.addWidget(button)
        form.addRow(buttons)
        self.obb_metrics = QPlainTextEdit()
        self.obb_metrics.setReadOnly(True)
        self.obb_metrics.setMaximumHeight(150)
        self.obb_metrics.setPlaceholderText("mAP、TP/FP/FN、正确/错误归因统计将在这里显示")
        previews = QWidget()
        preview_layout = QHBoxLayout(previews)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.obb_input_preview = ImagePane("原始图像")
        self.obb_preview = ZoomableImagePane("旋转框检测结果 / CAM 分析")
        preview_layout.addWidget(self.obb_input_preview, 1)
        preview_layout.addWidget(self.obb_preview, 1)
        browser = QWidget()
        browser_layout = QHBoxLayout(browser)
        browser_layout.setContentsMargins(0, 0, 0, 0)
        previous_button = QPushButton("上一张原图（PgUp）")
        previous_button.clicked.connect(lambda: self._step_obb_input(-1))
        next_button = QPushButton("下一张原图（PgDn）")
        next_button.clicked.connect(lambda: self._step_obb_input(1))
        refresh_button = QPushButton("刷新图片列表")
        refresh_button.clicked.connect(self._refresh_obb_input_folder)
        self.obb_page_jump = QSpinBox()
        self.obb_page_jump.setRange(1, 1)
        self.obb_page_jump.setSuffix(" 页")
        self.obb_page_jump.setMaximumWidth(95)
        self.obb_page_jump.setEnabled(False)
        self.obb_page_jump.editingFinished.connect(self._jump_obb_input)
        obb_jump_button = QPushButton("跳转")
        obb_jump_button.clicked.connect(self._jump_obb_input)
        self.obb_input_position = QLabel("0 / 0")
        self.obb_input_position.setMinimumWidth(280)
        self.obb_input_position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        zoom_out = QPushButton("－")
        zoom_out.clicked.connect(lambda: self.obb_zoom_slider.setValue(self.obb_zoom_slider.value() - 10))
        self.obb_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.obb_zoom_slider.setRange(25, 400)
        self.obb_zoom_slider.setValue(100)
        self.obb_zoom_slider.setMinimumWidth(180)
        self.obb_zoom_label = QLabel("100%")
        self.obb_zoom_label.setMinimumWidth(50)
        zoom_in = QPushButton("＋")
        zoom_in.clicked.connect(lambda: self.obb_zoom_slider.setValue(self.obb_zoom_slider.value() + 10))
        fit_button = QPushButton("适应窗口")
        fit_button.clicked.connect(self.obb_preview.fit_to_window)
        browser_layout.addWidget(previous_button)
        browser_layout.addWidget(next_button)
        browser_layout.addWidget(refresh_button)
        browser_layout.addWidget(self.obb_input_position, 1)
        browser_layout.addWidget(QLabel("页码"))
        browser_layout.addWidget(self.obb_page_jump)
        browser_layout.addWidget(obb_jump_button)
        browser_layout.addWidget(QLabel("右图缩放（Ctrl+滚轮）"))
        browser_layout.addWidget(zoom_out)
        browser_layout.addWidget(self.obb_zoom_slider)
        browser_layout.addWidget(self.obb_zoom_label)
        browser_layout.addWidget(zoom_in)
        browser_layout.addWidget(fit_button)
        self.obb_zoom_slider.valueChanged.connect(self._set_obb_zoom)
        self.obb_preview.zoomChanged.connect(self.obb_zoom_slider.setValue)
        self.obb_view_mode.currentIndexChanged.connect(self._refresh_obb_current_visual)
        self._obb_input_files: list[Path] = []
        self._obb_input_index = -1
        self.obb_image.textChanged.connect(self._select_obb_image)
        self.obb_input_folder.textChanged.connect(self._load_obb_input_folder)
        self._load_obb_input_folder(self.obb_input_folder.text())
        self._obb_previous_shortcut = QShortcut(QKeySequence("PgUp"), page)
        self._obb_previous_shortcut.activated.connect(lambda: self._step_obb_input(-1))
        self._obb_next_shortcut = QShortcut(QKeySequence("PgDown"), page)
        self._obb_next_shortcut.activated.connect(lambda: self._step_obb_input(1))
        self._settings_two_groups = (group,)
        layout.addWidget(
            self._command_bar(
                "任务 C/D · 旋转检测与错误解释",
                "",
                1,
                [
                    ("检测当前图", self._run_obb_predict),
                    ("批量检测文件夹", self._run_obb_batch_predict),
                    ("当前图错误 + CAM", self._run_obb_image_analysis),
                    ("加载正式结果", self._preview_obb_results),
                ],
            )
        )
        layout.addWidget(self._result_card("检测指标与错误分析摘要", self.obb_metrics))
        layout.addWidget(previews, 1)
        layout.addWidget(browser)
        return page

    def _experiment_three(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        augmentation = QGroupBox("任务 E：数据清洗、同步增强、YOLO/COCO 与增强溯源")
        form = QFormLayout(augmentation)
        self.aug_data = QLineEdit("data/processed/hrsc2016/data.yaml")
        self.aug_output = QLineEdit("data/processed/hrsc2016_augmented")
        self.aug_copies = QSpinBox()
        self.aug_copies.setRange(1, 20)
        self.aug_copies.setValue(2)
        form.addRow("数据集 YAML", _path_row(self.aug_data))
        form.addRow("增强输出目录", _path_row(self.aug_output, "dir"))
        form.addRow("每图增强份数", self.aug_copies)
        aug_buttons = QWidget()
        aug_layout = QHBoxLayout(aug_buttons)
        aug_layout.setContentsMargins(0, 0, 0, 0)
        clean_button = QPushButton("数据质量检查")
        clean_button.clicked.connect(self._run_clean)
        augment_button = QPushButton("同步增强并记录溯源")
        augment_button.clicked.connect(self._run_augment)
        aug_preview_button = QPushButton("查看增强与同步框")
        aug_preview_button.clicked.connect(self._preview_augmentation)
        aug_layout.addWidget(clean_button)
        aug_layout.addWidget(augment_button)
        aug_layout.addWidget(aug_preview_button)
        form.addRow(aug_buttons)

        generation = QGroupBox("任务 F：AFHQ 预训练权重 + Oxford 宠物微调、质量评估与人工筛选")
        gen_form = QFormLayout(generation)
        self.gen_species = QComboBox()
        self.gen_species.addItem("猫（AFHQ Cat → Oxford 猫）", "cat")
        self.gen_species.addItem("狗（AFHQ Dog → Oxford 狗）", "dog")
        self.gen_manifest = QLineEdit("data/processed/oxford_iiit_pet/manifest.jsonl")
        self.gen_dataset = QLineEdit(
            "data/processed/oxford_iiit_pet_stylegan/cat/oxford_cat_512.zip"
        )
        self.gen_real = QLineEdit("data/processed/oxford_iiit_pet_stylegan/cat/val")
        self.gen_base_checkpoint = QLineEdit("models/generation/stylegan2_ada/afhqcat.pkl")
        self.gen_checkpoint = QLineEdit("models/generation/stylegan2_ada/afhqcat.pkl")
        self.gen_output = QLineEdit("runs/generation/oxford_pet/cat")
        self.gen_epochs = QSpinBox()
        self.gen_epochs.setRange(1, 10000)
        self.gen_epochs.setValue(50)
        self.gen_epochs.setToolTip("1 kimg 表示判别器累计看到 1000 张训练图像")
        self.gen_size = QComboBox()
        self.gen_size.addItem("512（与 AFHQ 官方权重一致）", 512)
        self.gen_size.setEnabled(False)
        self.gen_resume = QCheckBox("从当前微调检查点继续；未勾选时从网上下载的 AFHQ 权重开始")
        self.gen_count = QSpinBox()
        self.gen_count.setRange(1, 10000)
        self.gen_count.setValue(64)
        self.gen_seed = QSpinBox()
        self.gen_seed.setRange(0, 2_000_000_000)
        self.gen_seed.setValue(0)
        self.gen_truncation = QDoubleSpinBox()
        self.gen_truncation.setRange(0.1, 1.5)
        self.gen_truncation.setSingleStep(0.05)
        self.gen_truncation.setDecimals(2)
        self.gen_truncation.setValue(0.70)
        self.gen_truncation.setToolTip("较低值更稳定、更接近平均宠物外观；较高值增加多样性")
        self.review_image = QLineEdit(
            "runs/generation/oxford_pet/cat/generated/generated_00000.png"
        )
        self.review_score = QSpinBox()
        self.review_score.setRange(1, 5)
        self.review_score.setValue(3)
        self.review_score.setToolTip("1–2 分自动归入剔除目录，3 分待复核，4–5 分归入通过目录")
        self.review_note = QLineEdit()
        gen_form.addRow("生成类别", self.gen_species)
        gen_form.addRow("Oxford 数据清单", _path_row(self.gen_manifest))
        gen_form.addRow("微调训练集 ZIP", _path_row(self.gen_dataset))
        gen_form.addRow("真实评估图像目录", _path_row(self.gen_real, "dir"))
        gen_form.addRow("网上 AFHQ 基础权重", _path_row(self.gen_base_checkpoint))
        gen_form.addRow("当前生成/续训权重", _path_row(self.gen_checkpoint))
        gen_form.addRow("输出根目录", _path_row(self.gen_output, "dir"))
        gen_form.addRow("微调训练量（kimg）", self.gen_epochs)
        gen_form.addRow("生成分辨率", self.gen_size)
        gen_form.addRow("微调起点", self.gen_resume)
        gen_form.addRow("生成数量", self.gen_count)
        gen_form.addRow("随机种子起点", self.gen_seed)
        gen_form.addRow("截断强度 ψ", self.gen_truncation)
        gen_buttons = QWidget()
        gen_layout = QHBoxLayout(gen_buttons)
        gen_layout.setContentsMargins(0, 0, 0, 0)
        for text, callback in [
            ("准备猫/狗微调数据", self._run_pet_gan_prepare),
            ("从预训练权重微调", self._run_gan_train),
            ("生成宠物并写入溯源", self._run_gan_generate),
            ("计算 FID/KID/SSIM", self._run_gan_evaluate),
        ]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            gen_layout.addWidget(button)
        gen_form.addRow(gen_buttons)
        gen_form.addRow("待人工筛选图像", _path_row(self.review_image))
        gen_form.addRow("人工评分（1–5）", self.review_score)
        gen_form.addRow("筛选备注", self.review_note)
        review_buttons = QWidget()
        review_layout = QHBoxLayout(review_buttons)
        review_layout.setContentsMargins(0, 0, 0, 0)
        preview = QPushButton("加载生成目录并逐张查看")
        preview.clicked.connect(self._preview_generated_image)
        reject = QPushButton("1 分剔除")
        reject.clicked.connect(lambda: self._run_review(1))
        save_score = QPushButton("保存评分并按分数归档")
        save_score.clicked.connect(lambda: self._run_review(self.review_score.value()))
        accept = QPushButton("5 分通过")
        accept.clicked.connect(lambda: self._run_review(5))
        review_layout.addWidget(preview)
        review_layout.addWidget(reject)
        review_layout.addWidget(save_score)
        review_layout.addWidget(accept)
        gen_form.addRow(review_buttons)
        self.gen_metrics = QTextBrowser()
        self.gen_metrics.setOpenExternalLinks(False)
        self.gen_metrics.setMaximumHeight(250)
        self.gen_metrics.setPlaceholderText(
            "加载生成结果后显示当前图质量、推理性能与模型来源"
        )
        previews = QWidget()
        preview_layout = QHBoxLayout(previews)
        self.aug_preview = ZoomableImagePane("单组原图 / 增强图 / 同步旋转框")
        self.gen_preview = ZoomableImagePane("生成图像 / 人工筛选预览")
        preview_layout.addWidget(self.aug_preview, 1)
        preview_layout.addWidget(self.gen_preview, 1)
        preview_controls = QWidget()
        preview_controls_layout = QHBoxLayout(preview_controls)
        preview_controls_layout.setContentsMargins(0, 0, 0, 0)
        aug_controls = QWidget()
        aug_controls_layout = QVBoxLayout(aug_controls)
        aug_controls_layout.setContentsMargins(0, 0, 0, 0)
        aug_navigation = QWidget()
        aug_navigation_layout = QHBoxLayout(aug_navigation)
        aug_navigation_layout.setContentsMargins(0, 0, 0, 0)
        aug_previous = QPushButton("上一组")
        aug_previous.clicked.connect(lambda: self._step_augmentation(-1))
        aug_next = QPushButton("下一组")
        aug_next.clicked.connect(lambda: self._step_augmentation(1))
        self.aug_page_jump = QSpinBox()
        self.aug_page_jump.setRange(1, 1)
        self.aug_page_jump.setSuffix(" 页")
        self.aug_page_jump.setMaximumWidth(95)
        self.aug_page_jump.setEnabled(False)
        self.aug_page_jump.editingFinished.connect(self._jump_augmentation)
        aug_jump_button = QPushButton("跳转")
        aug_jump_button.clicked.connect(self._jump_augmentation)
        self.aug_position = QLabel("0 / 0")
        self.aug_position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        aug_navigation_layout.addWidget(aug_previous)
        aug_navigation_layout.addWidget(self.aug_position, 1)
        aug_navigation_layout.addWidget(aug_next)
        aug_navigation_layout.addWidget(self.aug_page_jump)
        aug_navigation_layout.addWidget(aug_jump_button)
        aug_zoom_controls, self.aug_zoom_slider, self.aug_zoom_label = _zoom_controls(self.aug_preview)
        aug_controls_layout.addWidget(aug_navigation)
        aug_controls_layout.addWidget(aug_zoom_controls)
        gen_controls_container = QWidget()
        gen_controls_layout = QVBoxLayout(gen_controls_container)
        gen_controls_layout.setContentsMargins(0, 0, 0, 0)
        gen_navigation = QWidget()
        gen_navigation_layout = QHBoxLayout(gen_navigation)
        gen_navigation_layout.setContentsMargins(0, 0, 0, 0)
        gen_previous = QPushButton("上一张")
        gen_previous.clicked.connect(lambda: self._step_generated_image(-1))
        gen_next = QPushButton("下一张")
        gen_next.clicked.connect(lambda: self._step_generated_image(1))
        self.gen_page_jump = QSpinBox()
        self.gen_page_jump.setRange(1, 1)
        self.gen_page_jump.setSuffix(" 页")
        self.gen_page_jump.setMaximumWidth(95)
        self.gen_page_jump.setEnabled(False)
        self.gen_page_jump.editingFinished.connect(self._jump_generated_image)
        gen_jump_button = QPushButton("跳转")
        gen_jump_button.clicked.connect(self._jump_generated_image)
        self.gen_position = QLabel("0 / 0")
        self.gen_position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        gen_navigation_layout.addWidget(gen_previous)
        gen_navigation_layout.addWidget(self.gen_position, 1)
        gen_navigation_layout.addWidget(gen_next)
        gen_navigation_layout.addWidget(self.gen_page_jump)
        gen_navigation_layout.addWidget(gen_jump_button)
        gen_zoom_controls, self.gen_zoom_slider, self.gen_zoom_label = _zoom_controls(self.gen_preview)
        gen_controls_layout.addWidget(gen_navigation)
        gen_controls_layout.addWidget(gen_zoom_controls)
        preview_controls_layout.addWidget(aug_controls, 1)
        preview_controls_layout.addWidget(gen_controls_container, 1)
        self._aug_records: list[dict[str, Any]] = []
        self._aug_index = -1
        self._load_augmentation_records(Path(self.aug_output.text()) / "provenance.jsonl")
        self._gen_records: list[dict[str, Any]] = []
        self._gen_index = -1
        self._gen_quality: dict[str, dict[str, Any]] = {}
        self._gen_reviews: dict[str, dict[str, Any]] = {}
        self._gen_global_metrics: dict[str, Any] = {}
        self._gen_batch_counts: dict[str, int] = {}
        self._current_gen_payload: dict[str, Any] = {}
        self._gen_directory: Path | None = None
        self.gen_species.currentIndexChanged.connect(self._apply_pet_generation_preset)
        self._apply_pet_generation_preset()
        self._settings_three_groups = (augmentation, generation)
        layout.addWidget(
            self._command_bar(
                "任务 E · 数据清洗与同步增强",
                "",
                2,
                [
                    ("检查数据", self._run_clean),
                    ("生成增强", self._run_augment),
                    ("加载增强结果", self._preview_augmentation),
                ],
            )
        )
        layout.addWidget(
            self._command_bar(
                "任务 F · 宠物生成与质量筛选",
                "",
                2,
                [
                    ("生成宠物", self._run_gan_generate),
                    ("计算质量", self._run_gan_evaluate),
                    ("加载生成结果", self._preview_generated_image),
                    ("保存当前评分", lambda: self._run_review(self.review_score.value())),
                ],
            )
        )
        layout.addWidget(previews, 1)
        layout.addWidget(preview_controls)
        gen_summary = QGroupBox("任务 F 当前图质量摘要")
        gen_summary_layout = QVBoxLayout(gen_summary)
        gen_summary_layout.addWidget(self.gen_metrics)
        provenance_button = QPushButton("查看完整技术溯源")
        provenance_button.clicked.connect(self._show_full_generation_provenance)
        gen_summary_layout.addWidget(provenance_button, 0, Qt.AlignmentFlag.AlignRight)
        layout.addWidget(gen_summary)
        return page

    def _start(self, title: str, job: Callable[[], Any], done: Callable[[Any], None] | None = None) -> None:
        self.statusBar().showMessage(f"运行中：{title}")
        self.log.appendPlainText(f"\n>>> {title}")
        worker = Worker(job, self)
        self._workers.add(worker)

        def success(value: Any) -> None:
            self.log.appendPlainText(json.dumps(value, ensure_ascii=False, indent=2, default=str))
            self.statusBar().showMessage(f"完成：{title}")
            if done:
                done(value)

        def failure(error: str) -> None:
            self.log.appendPlainText(error)
            self.statusBar().showMessage(f"失败：{title}")
            QMessageBox.critical(self, title, error[-3000:])

        worker.succeeded.connect(success)
        worker.failed.connect(failure)
        worker.finished.connect(lambda: self._workers.discard(worker))
        worker.start()

    @staticmethod
    def _required(edit: QLineEdit, name: str) -> Path:
        value = Path(edit.text().strip())
        if not edit.text().strip():
            raise ValueError(f"请填写{name}")
        return value

    @staticmethod
    def _sync_page_jump(control: QSpinBox, index: int, count: int) -> None:
        previous = control.blockSignals(True)
        control.setRange(1, max(1, count))
        control.setValue(index + 1 if count else 1)
        control.setEnabled(count > 0)
        control.blockSignals(previous)

    def _run_segmentation(self) -> None:
        image = self._required(self.seg_image, "输入图像")
        background = Path(self.seg_background.text()) if self.seg_background.text().strip() else None
        output = Path(self.seg_output.text())
        self.input_preview.set_path(image)
        if background and background.is_file():
            self.reference_preview.set_path(background)

        def job() -> Any:
            from .segmentation import ForegroundSegmenter, PromptedSAMSegmenter

            backend = self.seg_backend.currentData()
            if backend == "sam":
                detector = self._required(self.seg_detector, "旋转检测权重")
                sam = self._required(self.seg_sam, "MobileSAM 权重")
                engine = PromptedSAMSegmenter(detector, sam, detector_conf=0.15, imgsz=1024)
            elif backend == "pet":
                from .pet_segmentation import PetForegroundSegmenter

                engine = PetForegroundSegmenter(self._required(self.seg_pet_weights, "宠物分割权重"))
            else:
                engine = ForegroundSegmenter()
            result = engine.segment(
                image,
                background,
                self.seg_threshold.value(),
                self.seg_feather.value(),
                blend_mode=self.seg_blend.currentText(),
            )
            return engine.save_result(result, output)

        def done(value: Any) -> None:
            files = value["files"]
            self.reference_preview.set_path(files["background"])
            self.output_preview.set_path(files["comparison"])

        self._start("任务 A 分割与融合", job, done)

    def _apply_ab_preset(self) -> None:
        if self.ab_preset.currentData() == "pet":
            sample = "data/processed/oxford_iiit_pet/images/val/Abyssinian_10.jpg"
            self.seg_image.setText(sample)
            self.seg_output.setText("runs/segmentation/oxford_pet_demo")
            self.seg_backend.setCurrentIndex(self.seg_backend.findData("pet"))
            self.style_source.setText(sample)
            self.style_output.setText("runs/style/oxford_pet_ui_demo")
        else:
            sample = "data/processed/hrsc2016/images/test/100000003.bmp"
            self.seg_image.setText(sample)
            self.seg_output.setText("runs/segmentation/ui_demo")
            self.seg_backend.setCurrentIndex(self.seg_backend.findData("sam"))
            self.style_source.setText(sample)
            self.style_output.setText("runs/style/ui_demo")

    def _apply_style_reference(self, style: str) -> None:
        """Keep the triptych reference field and center preview in sync with the main style."""
        reference = style_reference_path(style)
        if reference is None or not reference.is_file():
            return
        self.style_reference.setText(str(reference))
        self.reference_preview.set_path(reference)
        self.statusBar().showMessage(f"已切换风格示意图：{reference.stem}")

    def _run_pet_evaluation(self) -> None:
        weights = self._required(self.seg_pet_weights, "宠物分割权重")
        data = self._required(self.seg_pet_data, "宠物数据目录")
        output = Path("runs/segmentation/oxford_pet_evaluation/metrics.json")

        def job() -> Any:
            from .pet_segmentation import evaluate_pet_checkpoint

            return evaluate_pet_checkpoint(weights, data, output)

        def done(value: Any) -> None:
            self.seg_metrics.setPlainText(json.dumps(value, ensure_ascii=False, indent=2))
            preview = output.with_name("evaluation_preview.png")
            if preview.is_file():
                self.output_preview.set_path(preview)

        self._start("任务 A Oxford Pet 真实掩膜评估", job, done)

    def _run_style(self) -> None:
        source = self._required(self.style_source, "输入图像或目录")
        output = Path(self.style_output.text())
        style_name = self.style_name.currentText().strip()
        secondary_name = self.style_secondary.currentText().strip()
        reference = Path(self.style_reference.text()) if self.style_reference.text().strip() else None
        mask = Path(self.style_mask.text()) if self.style_mask.text().strip() else None
        strength = self.style_strength.value() / 100.0
        content = self.style_content.value() / 100.0
        content_levels = self.style_content_levels.value()
        if source.is_file():
            self.input_preview.set_path(source)
        if reference and reference.is_file():
            self.reference_preview.set_path(reference)

        def job() -> Any:
            from PIL import Image

            from .style_transfer import (
                FastStyleTransfer,
                blend_spatial_styles,
                download_style_model,
                style_triptych,
            )

            model = Path(style_name)
            if not model.exists():
                model = download_style_model(style_name, Path("models/style"))
            engine = FastStyleTransfer(model)
            engine.warmup()
            secondary_engine = None
            if secondary_name:
                secondary_model = Path(secondary_name)
                if not secondary_model.exists():
                    secondary_model = download_style_model(secondary_name, Path("models/style"))
                secondary_engine = FastStyleTransfer(secondary_model)
                secondary_engine.warmup()
                if mask is None:
                    raise ValueError("选择第二风格后必须提供空间掩膜")
            if source.is_dir():
                manifest = engine.process_folder(
                    source,
                    output,
                    strength,
                    content,
                    content_levels,
                    reference,
                    secondary_engine,
                    mask,
                )
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                return {
                    "manifest": str(manifest),
                    "preview": payload.get("comparison_grid", ""),
                    "count": payload.get("count", 0),
                    "mean_elapsed_ms": payload.get("mean_elapsed_ms", 0.0),
                    "median_elapsed_ms": payload.get("median_elapsed_ms", 0.0),
                    "p95_elapsed_ms": payload.get("p95_elapsed_ms", 0.0),
                    "peak_gpu_memory_mb": payload.get("peak_gpu_memory_mb", 0.0),
                    "gpu_memory_scope": payload.get("gpu_memory_scope", "unavailable"),
                    "inference_backend": payload.get("backend", payload.get("inference_backend", "")),
                }
            result = engine.transfer(
                source,
                strength=strength,
                content_preserve=content,
                content_levels=content_levels,
                spatial_mask=mask if secondary_engine is None else None,
            )
            secondary_elapsed = 0.0
            if secondary_engine is not None and mask is not None:
                secondary = secondary_engine.transfer(
                    source,
                    strength=strength,
                    content_preserve=content,
                    content_levels=content_levels,
                )
                result.styled_rgb = blend_spatial_styles(result.styled_rgb, secondary.styled_rgb, mask)
                secondary_elapsed = secondary.elapsed_ms
            output.mkdir(parents=True, exist_ok=True)
            result_path = output / f"{source.stem}_{engine.model_name}.png"
            Image.fromarray(result.styled_rgb).save(result_path)
            preview_path = result_path
            if reference and reference.exists():
                original = Image.open(source).convert("RGB")
                ref = Image.open(reference).convert("RGB")
                triptych = style_triptych(original, ref, result.styled_rgb)
                preview_path = output / f"{source.stem}_{engine.model_name}_triptych.png"
                Image.fromarray(triptych).save(preview_path)
            return {
                "output": str(result_path),
                "preview": str(preview_path),
                "elapsed_ms": result.elapsed_ms + secondary_elapsed,
                "gpu_memory_mb": result.gpu_memory_mb,
                "gpu_memory_scope": result.gpu_memory_scope,
                "inference_backend": result.inference_backend,
                "warmup_ms": engine.warmup_ms,
                "content_levels": content_levels,
                "spatial_multi_style": secondary_engine is not None,
            }

        def done(value: dict[str, Any]) -> None:
            self.output_preview.set_path(value.get("preview", value.get("output", "")))
            self._show_style_performance(value)

        self._start("任务 B 快速风格迁移", job, done)

    def _show_style_performance(self, value: dict[str, Any]) -> None:
        if "elapsed_ms" in value:
            elapsed = float(value.get("elapsed_ms", 0.0))
            gpu = float(value.get("gpu_memory_mb", 0.0))
            backend = html.escape(str(value.get("inference_backend", "未记录")))
            scope = self._gpu_scope_text(str(value.get("gpu_memory_scope", "未记录")))
            self.style_metrics.setText(
                f"<div style='font-size:18px'><b>{elapsed:.2f} ms/帧</b>"
                f"&nbsp;&nbsp; <b>{gpu:.1f} MB GPU 显存</b></div>"
                f"<div style='color:#667085;margin-top:5px'>{backend} · {scope}</div>"
            )
            return
        mean = float(value.get("mean_elapsed_ms", 0.0))
        p95 = float(value.get("p95_elapsed_ms", 0.0))
        gpu = float(value.get("peak_gpu_memory_mb", 0.0))
        count = int(value.get("count", 0))
        backend = html.escape(str(value.get("inference_backend", value.get("backend", "批量前馈"))))
        scope = self._gpu_scope_text(str(value.get("gpu_memory_scope", "未记录")))
        self.style_metrics.setText(
            f"<div style='font-size:18px'><b>{mean:.2f} ms/帧（平均）</b>"
            f"&nbsp;&nbsp; <b>{gpu:.1f} MB 峰值显存</b></div>"
            f"<div style='color:#667085;margin-top:5px'>{count} 张 · P95 {p95:.2f} ms/帧 · "
            f"{backend} · {scope}</div>"
        )

    @staticmethod
    def _gpu_scope_text(scope: str) -> str:
        if scope == "generation subprocess" or scope == "current process":
            return "当前推理进程"
        if "whole GPU" in scope:
            return "整块 GPU 占用（Windows WDDM，包含其他进程）"
        if scope == "unavailable" or not scope:
            return "显存来源未记录"
        return html.escape(scope)

    def _preview_segmentation(self) -> None:
        candidates = [
            Path(self.seg_output.text()) / "comparison.png",
            Path("runs/segmentation/oxford_pet_demo/comparison.png"),
            Path("runs/segmentation/hrsc_sam_alpha/comparison.png"),
            Path("runs/segmentation/hrsc_sam_poisson/comparison.png"),
        ]
        image = next((path for path in candidates if path.is_file()), None)
        if image:
            self.output_preview.set_path(image)
            pet_metrics = Path("runs/segmentation/oxford_pet_evaluation/metrics.json")
            if pet_metrics.is_file():
                self.seg_metrics.setPlainText(pet_metrics.read_text(encoding="utf-8"))
            background = image.with_name("background.png")
            if background.is_file():
                self.reference_preview.set_path(background)
            self.statusBar().showMessage(f"已加载任务 A 五联图：{image}")
        else:
            QMessageBox.warning(self, "任务 A 结果", "未找到 comparison.png，请先运行分割。")

    def _preview_style(self) -> None:
        root = Path(self.style_output.text())
        candidates = [
            root / "comparison_grid.png",
            *sorted(root.glob("*_triptych.png")),
            Path("runs/style/oxford_pet_val_mosaic/comparison_grid.png"),
            Path("runs/style/oxford_pet_demo/Abyssinian_10_mosaic-9_triptych.png"),
            Path("runs/style/hrsc_gpu_demo/100000003_mosaic-9_triptych.png"),
            Path("runs/style/hrsc_demo/100000003_mosaic-9_triptych.png"),
        ]
        image = next((path for path in candidates if path.is_file()), None)
        if image:
            self.output_preview.set_path(image)
            manifests = [
                root / "style_manifest.json",
                Path("runs/style/oxford_pet_val_mosaic/style_manifest.json"),
                Path("runs/style/oxford_pet_train_mosaic/style_manifest.json"),
            ]
            manifest = next((path for path in manifests if path.is_file()), None)
            if manifest:
                self._show_style_performance(json.loads(manifest.read_text(encoding="utf-8")))
            self.statusBar().showMessage(f"已加载任务 B 结果：{image}")
        else:
            QMessageBox.warning(self, "任务 B 结果", f"未在 {root} 找到三联图或批量网格。")

    def _run_webcam(self) -> None:
        style_name = self.style_name.currentText().strip()
        reference = Path(self.style_reference.text()) if self.style_reference.text().strip() else None

        def job() -> Any:
            from .style_transfer import FastStyleTransfer, download_style_model

            model = Path(style_name)
            if not model.exists():
                model = download_style_model(style_name, Path("models/style"))
            engine = FastStyleTransfer(model)
            engine.warmup()
            return {"model": str(model), "engine": engine, "warmup_ms": engine.warmup_ms}

        def done(value: Any) -> None:
            self._webcam_dialog = StyleWebcamDialog(
                value["engine"],
                reference,
                self.style_strength.value() / 100.0,
                self.style_content.value() / 100.0,
                self.style_content_levels.value(),
                str(self.style_temporal.currentData()),
                self,
            )
            self._webcam_dialog.show()

        self._start("任务 B 准备实时风格模型", job, done)

    def _run_obb_train(self) -> None:
        def job() -> Any:
            from .detector import OBBDetector

            return OBBDetector(self.obb_weights.text()).train(
                Path(self.obb_data.text()), self.obb_epochs.value(), self.obb_imgsz.value(), 4, "0",
                Path(self.obb_output.text()), "train",
            )

        self._start("任务 C 训练 Rotated YOLOv8", job)

    @staticmethod
    def _obb_image_files(folder: Path) -> list[Path]:
        supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        if not folder.is_dir():
            return []
        return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in supported)

    def _load_obb_input_folder(self, value: str) -> None:
        folder = Path(value.strip())
        files = self._obb_image_files(folder)
        selected = Path(self.obb_image.text().strip())
        self._obb_input_files = files
        if not files:
            self._obb_input_index = -1
            self._sync_page_jump(self.obb_page_jump, -1, 0)
            self.obb_input_position.setText("0 / 0（文件夹中没有支持的图片）")
            self.obb_preview.clear("请选择包含图片的文件夹")
            return
        self._show_obb_input(files.index(selected) if selected in files else 0)

    def _refresh_obb_input_folder(self) -> None:
        self._load_obb_input_folder(self.obb_input_folder.text())
        self.statusBar().showMessage(f"已刷新待检测图片，共 {len(self._obb_input_files)} 张")

    def _select_obb_image(self, value: str) -> None:
        image = Path(value.strip())
        if not image.is_file():
            return
        if image.parent != Path(self.obb_input_folder.text().strip()):
            previous = self.obb_input_folder.blockSignals(True)
            self.obb_input_folder.setText(str(image.parent))
            self.obb_input_folder.blockSignals(previous)
            self._load_obb_input_folder(str(image.parent))
            return
        if image not in self._obb_input_files:
            self._load_obb_input_folder(str(image.parent))
        if image in self._obb_input_files:
            self._show_obb_input(self._obb_input_files.index(image), update_field=False)

    def _show_obb_input(self, index: int, update_field: bool = True) -> None:
        if not self._obb_input_files:
            return
        self._obb_input_index = index % len(self._obb_input_files)
        self._sync_page_jump(self.obb_page_jump, self._obb_input_index, len(self._obb_input_files))
        image = self._obb_input_files[self._obb_input_index]
        if update_field:
            previous = self.obb_image.blockSignals(True)
            self.obb_image.setText(str(image))
            self.obb_image.blockSignals(previous)
        self.obb_input_preview.set_path(image)
        self.obb_input_position.setText(
            f"{self._obb_input_index + 1} / {len(self._obb_input_files)}  {image.name}"
        )
        cached = self._cached_obb_visual(image)
        if cached is not None:
            self.obb_preview.set_path(cached)
        else:
            mode = self.obb_view_mode.currentData()
            action = "检测并画旋转框" if mode == "prediction" else "当前图片错误与热力图"
            self.obb_preview.clear(f"当前图片尚无对应结果，请点击“{action}”")
        self.statusBar().showMessage(f"待检测图片：{image}")

    def _step_obb_input(self, step: int) -> None:
        if not self._obb_input_files:
            self._refresh_obb_input_folder()
        if not self._obb_input_files:
            return
        self._show_obb_input(self._obb_input_index + step)

    def _jump_obb_input(self) -> None:
        if self._obb_input_files:
            self._show_obb_input(self.obb_page_jump.value() - 1)

    def _obb_prediction_path(self, image: Path) -> Path:
        suffix = image.suffix.lower().lstrip(".") or "image"
        return Path(self.obb_output.text().strip()) / "predictions" / f"{image.stem}_{suffix}_prediction.png"

    def _cached_obb_prediction(self, image: Path) -> Path | None:
        prediction = self._obb_prediction_path(image)
        if prediction.is_file():
            return prediction
        legacy_image = Path(self.obb_output.text().strip()) / "prediction.png"
        legacy_record = legacy_image.with_suffix(".json")
        if not legacy_image.is_file() or not legacy_record.is_file():
            return None
        try:
            source = Path(json.loads(legacy_record.read_text(encoding="utf-8"))["source"])
            return legacy_image if source.resolve() == image.resolve() else None
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            return None

    def _obb_analysis_dir(self, image: Path) -> Path:
        suffix = image.suffix.lower().lstrip(".") or "image"
        return Path(self.obb_output.text().strip()) / "image_analysis" / f"{image.stem}_{suffix}"

    def _cached_obb_visual(self, image: Path) -> Path | None:
        if self.obb_view_mode.currentData() == "analysis":
            comparison = self._obb_analysis_dir(image) / "comparison.png"
            return comparison if comparison.is_file() else None
        return self._cached_obb_prediction(image)

    def _refresh_obb_current_visual(self) -> None:
        image = Path(self.obb_image.text().strip())
        if image.is_file() and image in self._obb_input_files:
            self._show_obb_input(self._obb_input_files.index(image), update_field=False)

    def _set_obb_zoom(self, percent: int) -> None:
        self.obb_zoom_label.setText(f"{percent}%")
        self.obb_preview.set_zoom(percent)

    def _find_obb_source_for_result(self, result: Path) -> Path | None:
        if result.name == "prediction.png":
            selected = Path(self.obb_image.text().strip())
            return selected if selected.is_file() else None
        stem = result.stem
        if stem.endswith("_comparison"):
            stem = stem[: -len("_comparison")]
        for prefix in ("false_positive_", "false_negative_", "correct_"):
            if stem.startswith(prefix):
                stem = stem[len(prefix) :]
                break
        image_root = Path("data/processed/hrsc2016/images")
        if not image_root.is_dir():
            return None
        return next((path for path in image_root.glob(f"*/{stem}.*") if path.is_file()), None)

    def _run_obb_predict(self) -> None:
        image = self._required(self.obb_image, "待检测图像")
        output = self._obb_prediction_path(image)
        weights = self.obb_weights.text()
        confidence = self.obb_conf.value()
        image_size = self.obb_imgsz.value()
        self.obb_input_preview.set_path(image)

        def job() -> Any:
            from .detector import OBBDetector

            return OBBDetector(weights).predict_and_save(image, output, confidence, imgsz=image_size)

        def done(value: Any) -> None:
            self.obb_view_mode.setCurrentIndex(self.obb_view_mode.findData("prediction"))
            self.obb_preview.set_path(output)
            self.obb_metrics.setPlainText(json.dumps(value, ensure_ascii=False, indent=2, default=str))

        self._start("任务 C 旋转框检测", job, done)

    def _run_obb_batch_predict(self) -> None:
        self._refresh_obb_input_folder()
        if not self._obb_input_files:
            QMessageBox.warning(self, "任务 C 批量检测", "所选文件夹中没有可检测图片。")
            return
        images = list(self._obb_input_files)
        jobs = [(image, self._obb_prediction_path(image)) for image in images]
        weights = self.obb_weights.text()
        confidence = self.obb_conf.value()
        image_size = self.obb_imgsz.value()
        input_folder = Path(self.obb_input_folder.text())
        manifest = Path(self.obb_output.text()) / "predictions" / "batch_prediction_manifest.json"

        def job() -> Any:
            from .detector import OBBDetector
            from .reliability import atomic_write_json

            detector = OBBDetector(weights)
            records = []
            for source, output in jobs:
                payload = detector.predict_and_save(source, output, confidence, imgsz=image_size)
                records.append(
                    {
                        "source": str(source.resolve()),
                        "output": str(output.resolve()),
                        "detections": len(payload["detections"]),
                    }
                )
            summary = {
                "input_folder": str(input_folder.resolve()),
                "count": len(records),
                "confidence": confidence,
                "imgsz": image_size,
                "records": records,
            }
            atomic_write_json(manifest, summary)
            return summary

        def done(value: Any) -> None:
            self.obb_metrics.setPlainText(json.dumps(value, ensure_ascii=False, indent=2, default=str))
            current = Path(self.obb_image.text())
            prediction = self._cached_obb_prediction(current)
            if prediction is not None:
                self.obb_view_mode.setCurrentIndex(self.obb_view_mode.findData("prediction"))
                self.obb_preview.set_path(prediction)

        self._start(f"任务 C 批量检测 {len(images)} 张图片", job, done)

    def _run_obb_evaluate(self) -> None:
        split = self.obb_split.currentText()
        output = Path(self.obb_output.text()) / f"{split}_evaluation"

        def job() -> Any:
            from .evaluation import evaluate_model

            return evaluate_model(
                self.obb_weights.text(), Path(self.obb_data.text()), output,
                split=split, conf=0.001, imgsz=self.obb_imgsz.value(),
            )

        self._start(
            "任务 C 旋转 IoU mAP",
            job,
            lambda value: self.obb_metrics.setPlainText(
                json.dumps(value, ensure_ascii=False, indent=2, default=str)
            ),
        )

    def _run_obb_image_analysis(self) -> None:
        image = self._required(self.obb_image, "待分析图像")
        output = self._obb_analysis_dir(image)
        weights = self.obb_weights.text()
        data = Path(self.obb_data.text())
        confidence = self.obb_conf.value()
        image_size = self.obb_imgsz.value()

        def job() -> Any:
            from .analysis import analyze_image

            return analyze_image(weights, data, image, output, confidence, imgsz=image_size)

        def done(value: Any) -> None:
            current = Path(self.obb_image.text().strip())
            if current.resolve() != image.resolve():
                self.statusBar().showMessage(f"热力图已完成，但当前已切换到其他图片：{image.name}")
                return
            self.obb_view_mode.setCurrentIndex(self.obb_view_mode.findData("analysis"))
            self.obb_input_preview.set_path(image)
            self.obb_preview.set_path(value["files"]["comparison"])
            self.obb_metrics.setPlainText(json.dumps(value, ensure_ascii=False, indent=2, default=str))

        self._start(f"任务 D 当前图片错误与 Eigen-CAM：{image.name}", job, done)

    def _run_obb_analysis(self) -> None:
        split = self.obb_split.currentText()
        output = Path(self.obb_output.text()) / f"{split}_analysis"

        def job() -> Any:
            from .analysis import analyze_errors

            return analyze_errors(
                self.obb_weights.text(), Path(self.obb_data.text()), output,
                split=split, conf=self.obb_conf.value(), imgsz=self.obb_imgsz.value(),
            )

        def done(value: Any) -> None:
            self.obb_metrics.setPlainText(json.dumps(value, ensure_ascii=False, indent=2, default=str))
            self.statusBar().showMessage(f"全 {split} 集错误统计完成；当前图片保持不变")

        self._start("任务 D 全数据集错误统计", job, done)

    def _preview_obb_results(self) -> None:
        root = Path(self.obb_output.text())
        split = self.obb_split.currentText()
        metric_candidates = [
            root / f"{split}_evaluation" / "rotated_map.json",
            root / "evaluation" / "rotated_map.json",
            root / f"{split}_analysis" / "analysis.json",
            root / "analysis" / "analysis.json",
        ]
        payloads = []
        for candidate in metric_candidates:
            if candidate.is_file():
                payloads.append({candidate.name: json.loads(candidate.read_text(encoding="utf-8"))})
        if payloads:
            self.obb_metrics.setPlainText(json.dumps(payloads, ensure_ascii=False, indent=2))
        current = Path(self.obb_image.text())
        image = self._cached_obb_visual(current) if current.is_file() else None
        if image:
            self.obb_preview.set_path(image)
            self.obb_input_preview.set_path(current)
            self.statusBar().showMessage(f"已加载正式结果：{image}")
        elif not payloads:
            QMessageBox.warning(self, "任务 C/D 结果", f"当前图片在 {root} 下没有对应结果。")

    def _run_clean(self) -> None:
        def job() -> Any:
            from .augmentation import clean_yolo_obb_dataset

            return clean_yolo_obb_dataset(Path(self.aug_data.text()), Path("runs/augmentation/cleaning_report.json"))

        self._start("任务 E 数据质量检查", job)

    def _run_augment(self) -> None:
        output = Path(self.aug_output.text())
        data = Path(self.aug_data.text())
        copies = self.aug_copies.value()

        def job() -> Any:
            from .augmentation import augment_yolo_obb_dataset

            augmented_data = augment_yolo_obb_dataset(data, output, copies, 42)
            return {
                "data": str(augmented_data),
                "provenance": str(output / "provenance.jsonl"),
                "preview": str(output / "augmentation_preview.png"),
            }

        self._start(
            "任务 E 同步增强",
            job,
            lambda value: self._load_augmentation_records(Path(value["provenance"])),
        )

    def _preview_augmentation(self) -> None:
        output = Path(self.aug_output.text())
        provenance = output / "provenance.jsonl"
        if not provenance.is_file():
            QMessageBox.warning(self, "任务 E 增强预览", f"未找到增强结果：\n{output}")
            return
        self._load_augmentation_records(provenance)

    def _load_augmentation_records(self, provenance: Path) -> None:
        """Load valid provenance rows and immediately display the first pair."""
        records: list[dict[str, Any]] = []
        if provenance.is_file():
            with provenance.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        required = ("source_image", "source_label", "output_image", "output_label")
                        if all(Path(record[key]).is_file() for key in required):
                            records.append(record)
                    except (KeyError, OSError, TypeError, json.JSONDecodeError) as error:
                        self.log.appendPlainText(
                            f"任务 E 忽略无效溯源记录 {provenance.name}:{line_number}：{error}"
                        ) if hasattr(self, "log") else None
        self._aug_records = records
        self._aug_index = 0 if records else -1
        if records:
            self._show_augmentation_record(0)
            self.statusBar().showMessage(f"任务 E 已加载 {len(records)} 组增强对比：{provenance}")
        else:
            self._sync_page_jump(self.aug_page_jump, -1, 0)
            self.aug_position.setText("0 / 0")
            self.aug_preview.clear("未找到可用的原图 / 增强图溯源记录")

    def _show_augmentation_record(self, index: int) -> None:
        if not self._aug_records:
            return
        from .augmentation import render_augmentation_pair

        self._aug_index = index % len(self._aug_records)
        self._sync_page_jump(self.aug_page_jump, self._aug_index, len(self._aug_records))
        record = self._aug_records[self._aug_index]
        pair = render_augmentation_pair(record)
        self.aug_preview.set_array(pair)
        source_name = Path(record["source_image"]).name
        output_name = Path(record["output_image"]).name
        self.aug_position.setText(
            f"{self._aug_index + 1} / {len(self._aug_records)}  {source_name} → {output_name}"
        )
        self.aug_position.setToolTip(
            f"原图：{record['source_image']}\n增强图：{record['output_image']}\n"
            f"随机种子：{record.get('seed', '未记录')}"
        )

    def _step_augmentation(self, step: int) -> None:
        if not self._aug_records:
            self._load_augmentation_records(Path(self.aug_output.text()) / "provenance.jsonl")
        if self._aug_records:
            self._show_augmentation_record(self._aug_index + step)

    def _jump_augmentation(self) -> None:
        if self._aug_records:
            self._show_augmentation_record(self.aug_page_jump.value() - 1)

    def _pet_species(self) -> str:
        return str(self.gen_species.currentData())

    def _apply_pet_generation_preset(self) -> None:
        species = self._pet_species()
        self.gen_dataset.setText(
            f"data/processed/oxford_iiit_pet_stylegan/{species}/oxford_{species}_512.zip"
        )
        self.gen_real.setText(f"data/processed/oxford_iiit_pet_stylegan/{species}/val")
        base_checkpoint = f"models/generation/stylegan2_ada/afhq{species}.pkl"
        self.gen_base_checkpoint.setText(base_checkpoint)
        output = f"runs/generation/oxford_pet/{species}"
        snapshots = sorted(
            Path(output).glob("**/network-snapshot-*.pkl"),
            key=lambda path: path.stat().st_mtime,
        )
        active_checkpoint = str(snapshots[-1]) if snapshots else base_checkpoint
        self.gen_checkpoint.setText(active_checkpoint)
        self.gen_output.setText(output)
        self.review_image.setText(f"{output}/generated/generated_00000.png")
        self.gen_resume.setChecked(bool(snapshots))
        self._gen_records = []
        self._gen_index = -1
        self._gen_directory = None
        self._sync_page_jump(self.gen_page_jump, -1, 0)
        self.gen_position.setText("0 / 0")
        self.gen_preview.clear("切换类别后请生成或加载该类别的宠物图像")
        species_name = "猫" if species == "cat" else "狗"
        self.gen_metrics.setHtml(
            f"<h3>{species_name}生成模型</h3>"
            "<p>当前使用 <b>Oxford-IIIT Pet 微调模型</b>。加载结果后将显示质量指标、"
            "推理耗时和 GPU 显存。</p>"
        )
        generated = Path(output) / "generated"
        if generated.is_dir():
            self._load_generated_records(generated)

    def _run_pet_gan_prepare(self) -> None:
        manifest = self._required(self.gen_manifest, "Oxford 数据清单")

        def job() -> Any:
            from .pet_generation import prepare_oxford_pet_stylegan_dataset

            return prepare_oxford_pet_stylegan_dataset(
                manifest,
                Path("data/processed/oxford_iiit_pet_stylegan"),
                resolution=512,
            )

        def done(value: Any) -> None:
            self._apply_pet_generation_preset()
            total = sum(
                sum(item.get("counts", {}).values())
                for item in value.get("species", {}).values()
            )
            self.gen_metrics.setHtml(
                f"<h3>微调数据准备完成</h3><p>已处理 <b>{total}</b> 张宠物图像，"
                "猫/狗训练集和验证集已经分开。</p>"
            )

        self._start("任务 F 准备 Oxford 猫/狗微调数据", job, done)

    def _run_gan_train(self) -> None:
        dataset = self._required(self.gen_dataset, "微调训练集 ZIP")
        output = Path(self.gen_output.text()) / "train"
        species = self._pet_species()
        base_model = (
            self._required(self.gen_checkpoint, "当前续训权重")
            if self.gen_resume.isChecked()
            else self._required(self.gen_base_checkpoint, "网上 AFHQ 基础权重")
        )

        def job() -> Any:
            from .pet_generation import PetStyleGANConfig, train_pet_stylegan

            config = PetStyleGANConfig(
                species=species,
                total_kimg=self.gen_epochs.value(),
                batch_size=1,
            )
            return train_pet_stylegan(dataset, output, base_model, config)

        def done(value: Any) -> None:
            self.gen_checkpoint.setText(str(value["fine_tuned_checkpoint"]))
            self.gen_resume.setChecked(True)
            elapsed_minutes = float(value.get("elapsed_seconds", 0.0)) / 60.0
            checkpoint_name = html.escape(Path(value["fine_tuned_checkpoint"]).name)
            self.gen_metrics.setHtml(
                f"<h3>微调完成</h3><p>检查点：<b>{checkpoint_name}</b> · "
                f"耗时 {elapsed_minutes:.1f} 分钟</p>"
            )

        self._start("任务 F 使用网上 AFHQ 权重微调 Oxford 宠物模型", job, done)

    def _run_gan_generate(self) -> None:
        output = Path(self.gen_output.text()) / "generated"
        checkpoint = Path(self.gen_checkpoint.text())
        count = self.gen_count.value()
        species = self._pet_species()
        seed = self.gen_seed.value()
        truncation = self.gen_truncation.value()

        def job() -> Any:
            from .pet_generation import generate_pet_images

            metadata = generate_pet_images(
                checkpoint,
                output,
                species=species,
                count=count,
                seed=seed,
                truncation_psi=truncation,
            )
            first = next(iter(sorted(output.glob("generated_*.png"))), None)
            return {
                "metadata": str(metadata),
                "first_image": str(first) if first else "",
                "count": count,
                "species": species,
                "checkpoint": str(checkpoint),
            }

        def done(value: Any) -> None:
            self._load_generated_records(Path(value["metadata"]).parent)

        self._start("任务 F 生成猫/狗图像并记录完整溯源", job, done)

    def _run_gan_evaluate(self) -> None:
        real_dir = Path(self.gen_real.text())
        generated_dir = Path(self.gen_output.text()) / "generated"
        output_path = Path(self.gen_output.text()) / "quality_metrics.json"

        def job() -> Any:
            from .generation import evaluate_generation_quality

            return evaluate_generation_quality(real_dir, generated_dir, output_path)

        def done(value: Any) -> None:
            self._load_generated_records(generated_dir, preferred_index=max(self._gen_index, 0))

        self._start("任务 F 批次及逐图质量指标", job, done)

    def _preview_generated_image(self) -> None:
        value = self.review_image.text().strip()
        if not value:
            QMessageBox.warning(self, "任务 F 图像预览", "请先选择已有生成图像或样本网格。")
            return
        if not self._load_generated_records(Path(value)):
            QMessageBox.warning(self, "任务 F 图像预览", f"没有找到可逐张查看的生成图像：\n{value}")

    @staticmethod
    def _generation_key(value: str | Path) -> str:
        return str(Path(value).resolve()).casefold()

    @staticmethod
    def _is_generated_sample(path: Path) -> bool:
        return path.stem.startswith("generated_") and path.stem.removeprefix("generated_").isdigit()

    def _load_generated_records(self, selection: Path, preferred_index: int | None = None) -> bool:
        selected_file = selection if selection.is_file() and self._is_generated_sample(selection) else None
        directory = selection.parent if selection.is_file() else selection
        if (directory / "generated").is_dir():
            directory = directory / "generated"
        images = sorted(
            (path for path in directory.glob("generated_*.*") if self._is_generated_sample(path)),
            key=lambda path: int(path.stem.removeprefix("generated_")),
        ) if directory.is_dir() else []
        if not images:
            self._gen_records = []
            self._gen_index = -1
            self._gen_directory = None
            self._sync_page_jump(self.gen_page_jump, -1, 0)
            self.gen_position.setText("0 / 0")
            self.gen_preview.clear("未找到 generated_00000 等单张生成图像")
            return False

        metadata_by_key: dict[str, dict[str, Any]] = {}
        metadata_by_name: dict[str, dict[str, Any]] = {}
        batch_outputs: dict[str, set[str]] = {}
        metadata_path = directory / "generation_metadata.jsonl"
        if metadata_path.is_file():
            for line in metadata_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("output"):
                    output_key = self._generation_key(record["output"])
                    metadata_by_key[output_key] = record
                    metadata_by_name[Path(record["output"]).name] = record
                    if record.get("batch_id"):
                        batch_outputs.setdefault(str(record["batch_id"]), set()).add(output_key)
        self._gen_batch_counts = {
            batch_id: len(outputs) for batch_id, outputs in batch_outputs.items()
        }

        records = []
        for image in images:
            record = dict(
                metadata_by_key.get(self._generation_key(image), metadata_by_name.get(image.name, {}))
            )
            record["output"] = str(image.resolve())
            records.append(record)

        active_checkpoint = self.gen_checkpoint.text().strip()
        if active_checkpoint:
            active_key = str(Path(active_checkpoint).resolve()).casefold()
            matching_records = [
                record
                for record in records
                if record.get("model", {}).get("checkpoint")
                and str(Path(record["model"]["checkpoint"]).resolve()).casefold() == active_key
            ]
            if matching_records:
                records = matching_records

        self._gen_quality = {}
        quality_candidates = [
            directory / "image_quality_metrics.jsonl",
            directory.parent / "image_quality_metrics.jsonl",
        ]
        for quality_path in quality_candidates:
            if quality_path.is_file():
                for line in quality_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        item = json.loads(line)
                        self._gen_quality[self._generation_key(item["image"])] = item
                break

        self._gen_global_metrics = {}
        for metrics_path in (directory / "quality_metrics.json", directory.parent / "quality_metrics.json"):
            if metrics_path.is_file():
                self._gen_global_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                break

        self._gen_reviews = {}
        review_manifest = directory / "reviewed_by_score" / "review_manifest.jsonl"
        if review_manifest.is_file():
            for line in review_manifest.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self._gen_reviews[self._generation_key(item["source_image"])] = item

        self._gen_records = records
        self._gen_directory = directory
        if selected_file is not None:
            selected_key = self._generation_key(selected_file)
            index = next(
                (i for i, record in enumerate(records) if self._generation_key(record["output"]) == selected_key),
                0,
            )
        elif preferred_index is not None:
            index = max(0, min(preferred_index, len(records) - 1))
        else:
            index = 0
        self._show_generated_record(index)
        self.statusBar().showMessage(f"任务 F 已加载 {len(records)} 张生成图：{directory}")
        return True

    def _show_generated_record(self, index: int) -> None:
        if not self._gen_records:
            return
        self._gen_index = index % len(self._gen_records)
        self._sync_page_jump(self.gen_page_jump, self._gen_index, len(self._gen_records))
        provenance = self._gen_records[self._gen_index]
        image = Path(provenance["output"])
        key = self._generation_key(image)
        quality = self._gen_quality.get(key, {})
        review = self._gen_reviews.get(key, {})
        self.gen_preview.set_path(image)
        self.review_image.setText(str(image))
        self.gen_position.setText(f"{self._gen_index + 1} / {len(self._gen_records)}  {image.name}")
        if review.get("score"):
            self.review_score.setValue(int(review["score"]))
            self.review_note.setText(str(review.get("note", "")))
        else:
            self.review_score.setValue(3)
            self.review_note.clear()
        batch_metrics = self._gen_global_metrics if quality else {}
        payload = {
            "当前图像": str(image),
            "批次指标": batch_metrics,
            "当前图客观指标": quality.get("single_image_metrics", {}),
            "生成溯源": provenance,
            "人工评分": review,
        }
        self._current_gen_payload = payload
        self.gen_metrics.setHtml(
            self._generation_summary_html(image, batch_metrics, quality, provenance, review)
        )

    @staticmethod
    def _display_metric(value: Any, digits: int = 3) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "—"

    def _generation_summary_html(
        self,
        image: Path,
        batch_metrics: dict[str, Any],
        quality: dict[str, Any],
        provenance: dict[str, Any],
        review: dict[str, Any],
    ) -> str:
        single = quality.get("single_image_metrics", {})
        lineage = provenance.get("model", {}).get("training_lineage", {})
        operation = lineage.get("operation")
        model_source = (
            "Oxford-IIIT Pet 微调模型"
            if operation == "transfer_learning"
            else "NVIDIA AFHQ 官方基础模型"
        )
        performance = provenance.get("performance", {})
        batch_count = self._gen_batch_counts.get(str(provenance.get("batch_id", "")), 0)
        elapsed_ms = performance.get("milliseconds_per_image")
        if elapsed_ms is None and provenance.get("batch_elapsed_seconds") and batch_count:
            elapsed_ms = float(provenance["batch_elapsed_seconds"]) * 1000.0 / batch_count
        gpu_memory = performance.get("gpu_peak_memory_mb")
        gpu_text = (
            f"{float(gpu_memory):.1f} MB"
            if isinstance(gpu_memory, (int, float)) and float(gpu_memory) > 0
            else "未记录"
        )
        gpu_scope = self._gpu_scope_text(str(performance.get("gpu_memory_scope", "")))
        if "representative" in str(performance.get("measurement", "")):
            gpu_scope = f"同检查点代表性复测 · {gpu_scope}"
        ssim_image = Path(str(single.get("nearest_real_SSIM_image", ""))).name or "—"
        checkpoint = Path(str(provenance.get("model", {}).get("checkpoint", ""))).name or "—"
        checkpoint_hash = str(provenance.get("model", {}).get("checkpoint_sha256", ""))
        score = review.get("score")
        score_text = f"{score} / 5" if score else "尚未评分"
        species = "猫" if provenance.get("condition", {}).get("species") == "cat" else "狗"
        truncation = provenance.get("generation_parameters", {}).get("truncation_psi")
        seed = html.escape(str(provenance.get("seed", "—")))
        truncation_text = html.escape(str(truncation if truncation is not None else "—"))
        return f"""
        <style>
          td {{ padding: 5px 10px; }}
          .kpi {{ font-size: 18px; font-weight: 650; color: #0f5fa8; }}
          .label {{ color: #667085; font-size: 12px; }}
          .section {{ color: #344054; font-weight: 650; margin-top: 8px; }}
        </style>
        <div><b>{html.escape(image.name)}</b> · {species} · {html.escape(model_source)}</div>
        <table width="100%" cellspacing="4">
          <tr>
            <td><div class="kpi">{self._display_metric(batch_metrics.get('FID'))}</div><div class="label">批次 FID ↓</div></td>
            <td><div class="kpi">{self._display_metric(batch_metrics.get('KID'), 5)}</div><div class="label">批次 KID ↓</div></td>
            <td><div class="kpi">{self._display_metric(single.get('nearest_real_SSIM'))}</div><div class="label">当前图 SSIM ↑</div></td>
            <td><div class="kpi">{self._display_metric(elapsed_ms, 1)} ms</div><div class="label">推理耗时 / 帧</div></td>
            <td><div class="kpi">{gpu_text}</div><div class="label">GPU 峰值显存</div></td>
          </tr>
        </table>
        <div class="section">当前图诊断</div>
        <div>最相似真实图：<b>{html.escape(ssim_image)}</b>　·　Inception 距离：
        <b>{self._display_metric(single.get('inception_nearest_real_L2'))}</b>　·　人工评分：<b>{score_text}</b></div>
        <div class="section">生成信息</div>
        <div>随机种子 <b>{seed}</b>　·　截断强度 ψ <b>{truncation_text}</b>　·　
        检查点 <b>{html.escape(checkpoint)}</b>　·　SHA-256 <b>{html.escape(checkpoint_hash[:12])}…</b></div>
        <div class="label">{gpu_scope}</div>
        """

    def _show_full_generation_provenance(self) -> None:
        if not self._current_gen_payload:
            QMessageBox.information(self, "完整技术溯源", "请先加载一张生成图像。")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("完整技术溯源")
        dialog.resize(980, 720)
        layout = QVBoxLayout(dialog)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        details.setPlainText(
            json.dumps(self._current_gen_payload, ensure_ascii=False, indent=2, default=str)
        )
        close = QPushButton("关闭")
        close.clicked.connect(dialog.accept)
        layout.addWidget(details, 1)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _step_generated_image(self, step: int) -> None:
        if not self._gen_records:
            self._load_generated_records(Path(self.review_image.text()))
        if self._gen_records:
            self._show_generated_record(self._gen_index + step)

    def _jump_generated_image(self) -> None:
        if self._gen_records:
            self._show_generated_record(self.gen_page_jump.value() - 1)

    def _run_review(self, score: int) -> None:
        if not self._gen_records or self._gen_directory is None:
            QMessageBox.warning(self, "任务 F 人工评分", "请先加载生成图像目录。")
            return
        from .generation import record_human_score

        provenance = self._gen_records[self._gen_index]
        image = Path(provenance["output"])
        key = self._generation_key(image)
        result = record_human_score(
            self._gen_directory / "reviewed_by_score",
            image,
            score,
            self.review_note.text(),
            provenance=provenance,
            quality=self._gen_quality.get(key),
        )
        self._gen_reviews[key] = result
        self.review_score.setValue(score)
        self.statusBar().showMessage(
            f"已将 {image.name} 评为 {score} 分并归档到 {result['organized_copy']}"
        )
        if len(self._gen_records) > 1:
            self._show_generated_record(self._gen_index + 1)


def launch_ui() -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    app.exec()
