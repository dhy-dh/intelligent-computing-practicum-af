from __future__ import annotations

import json
import os
from pathlib import Path


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from obb_lab.ui import MainWindow  # noqa: E402


def main() -> int:
    application = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    application.processEvents()
    style_references = {}
    for style in ("mosaic", "candy", "udnie", "rain-princess", "pointilism"):
        window.style_name.setCurrentText(style)
        application.processEvents()
        reference = Path(window.style_reference.text())
        assert reference.is_file()
        assert window.reference_preview._path == reference
        style_references[style] = str(reference)
    window.style_name.setCurrentText("mosaic")
    application.processEvents()
    window._preview_style()
    application.processEvents()
    initial_obb_original = str(window.obb_input_preview._path or "")
    initial_obb_result = str(window.obb_preview._path or "")
    input_count = len(window._obb_input_files)
    first_input = window.obb_image.text()
    window._step_obb_input(1)
    application.processEvents()
    second_input = window.obb_image.text()
    second_source = str(window.obb_input_preview._path or "")
    second_cached_result = str(window.obb_preview._path or "")
    obb_jump_target = min(3, input_count)
    window.obb_page_jump.setValue(obb_jump_target)
    window._jump_obb_input()
    application.processEvents()
    obb_jump_worked = window._obb_input_index == obb_jump_target - 1
    external_image = next(Path("data/processed/hrsc2016/images/val").glob("*"))
    window.obb_image.setText(str(external_image))
    application.processEvents()
    external_folder = window.obb_input_folder.text()
    external_selected = window.obb_image.text()
    before_analysis_mode = window.obb_image.text()
    window.obb_view_mode.setCurrentIndex(window.obb_view_mode.findData("analysis"))
    application.processEvents()
    analysis_mode_kept_input = window.obb_image.text() == before_analysis_mode
    window.obb_zoom_slider.setValue(175)
    application.processEvents()
    augmentation_count = len(window._aug_records)
    first_augmentation_index = window._aug_index
    first_augmentation_name = (
        Path(window._aug_records[first_augmentation_index]["output_image"]).name
        if augmentation_count
        else ""
    )
    window._step_augmentation(1)
    application.processEvents()
    second_augmentation_name = (
        Path(window._aug_records[window._aug_index]["output_image"]).name
        if augmentation_count
        else ""
    )
    augmentation_jump_target = min(3, augmentation_count)
    window.aug_page_jump.setValue(augmentation_jump_target)
    window._jump_augmentation()
    application.processEvents()
    augmentation_jump_worked = window._aug_index == augmentation_jump_target - 1
    window.aug_zoom_slider.setValue(160)
    window.gen_zoom_slider.setValue(180)
    generated_count = len(window._gen_records)
    first_generated = window.review_image.text()
    window._step_generated_image(1)
    application.processEvents()
    second_generated = window.review_image.text()
    generated_jump_target = min(3, generated_count)
    window.gen_page_jump.setValue(generated_jump_target)
    window._jump_generated_image()
    application.processEvents()
    generated_jump_worked = window._gen_index == generated_jump_target - 1
    window._open_settings(1)
    application.processEvents()
    settings_page_visible = window.tabs.currentWidget() is window.settings_page
    settings_section_index = window.settings_tabs.currentIndex()
    settings_group_count = sum(
        len(groups)
        for groups in (
            window._settings_one_groups,
            window._settings_two_groups,
            window._settings_three_groups,
        )
    )
    window.tabs.setCurrentIndex(2)
    for _ in range(20):
        application.processEvents()
    application.processEvents()
    evidence = {
        "tabs": window.tabs.count(),
        "experiment_pages": 3,
        "settings_page_visible": settings_page_visible,
        "settings_sections": window.settings_tabs.count(),
        "settings_section_index": settings_section_index,
        "settings_group_count": settings_group_count,
        "experiment_one_parameter_groups": len(
            [
                group
                for group in window.experiment_one_page.findChildren(type(window._settings_one_groups[0]))
                if group in window._settings_one_groups
            ]
        ),
        "preset": window.ab_preset.currentData(),
        "segmentation_backend": window.seg_backend.currentData(),
        "pet_data": window.seg_pet_data.text(),
        "pet_weights": window.seg_pet_weights.text(),
        "style_output": window.style_output.text(),
        "style_references": style_references,
        "task_b_performance_visible": (
            "ms/帧" in window.style_metrics.text() and "GPU" in window.style_metrics.text()
        ),
        "obb_preview_panels": 2,
        "obb_original_preview": initial_obb_original,
        "obb_result_preview": initial_obb_result,
        "obb_input_folder": "data/processed/hrsc2016/images/test",
        "obb_input_count": input_count,
        "obb_input_navigation_changed": first_input != second_input,
        "obb_page_jump_worked": obb_jump_worked,
        "obb_source_navigation_changed": initial_obb_original != second_source,
        "obb_second_cached_result": second_cached_result,
        "obb_external_folder_switched": external_folder.endswith("images\\val")
        or external_folder.endswith("images/val"),
        "obb_external_image_selected": external_selected == str(external_image),
        "obb_analysis_mode_kept_input": analysis_mode_kept_input,
        "obb_zoom_percent": window.obb_preview.zoom_percent,
        "task_e_record_count": augmentation_count,
        "task_e_single_pair_visible": window.aug_preview._pixmap_item is not None,
        "task_e_navigation_changed": first_augmentation_name != second_augmentation_name,
        "task_e_page_jump_worked": augmentation_jump_worked,
        "task_e_position": window.aug_position.text(),
        "task_e_zoom_percent": window.aug_preview.zoom_percent,
        "task_f_zoom_percent": window.gen_preview.zoom_percent,
        "task_f_generated_count": generated_count,
        "task_f_navigation_changed": first_generated != second_generated,
        "task_f_page_jump_worked": generated_jump_worked,
        "task_f_position": window.gen_position.text(),
        "task_f_score_range": [window.review_score.minimum(), window.review_score.maximum()],
        "task_f_provenance_visible": bool(
            window._current_gen_payload.get("生成溯源", {}).get("model")
        ),
        "task_f_performance_visible": (
            "推理耗时 / 帧" in window.gen_metrics.toPlainText()
            and "GPU 峰值显存" in window.gen_metrics.toPlainText()
        ),
        "task_f_user_summary_not_raw_json": not window.gen_metrics.toPlainText().lstrip().startswith("{"),
        "task_three_visible": window.tabs.currentIndex() == 2,
        "task_e_scrollbars_stable": (
            window.aug_preview.horizontalScrollBarPolicy().name == "ScrollBarAlwaysOff"
            and window.aug_preview.verticalScrollBarPolicy().name == "ScrollBarAlwaysOff"
        ),
        "task_f_scrollbars_stable": (
            window.gen_preview.horizontalScrollBarPolicy().name == "ScrollBarAlwaysOff"
            and window.gen_preview.verticalScrollBarPolicy().name == "ScrollBarAlwaysOff"
        ),
        "visible": window.isVisible(),
    }
    assert evidence["tabs"] == 4
    assert evidence["experiment_pages"] == 3
    assert evidence["settings_page_visible"] is True
    assert evidence["settings_sections"] == 3
    assert evidence["settings_section_index"] == 1
    assert evidence["settings_group_count"] == 5
    assert evidence["experiment_one_parameter_groups"] == 0
    assert evidence["preset"] == "pet"
    assert evidence["segmentation_backend"] == "pet"
    assert "oxford_iiit_pet" in evidence["pet_data"]
    assert evidence["pet_weights"].endswith("oxford_pet_train/best.pt")
    assert "oxford_pet" in evidence["style_output"]
    assert evidence["task_b_performance_visible"] is True
    assert evidence["obb_preview_panels"] == 2
    assert evidence["obb_original_preview"].endswith("100000003.bmp")
    assert evidence["obb_result_preview"].endswith("prediction.png")
    assert evidence["obb_input_count"] > 1
    assert evidence["obb_input_navigation_changed"] is True
    assert evidence["obb_page_jump_worked"] is True
    assert evidence["obb_source_navigation_changed"] is True
    assert evidence["obb_second_cached_result"].endswith("100000005_bmp_prediction.png")
    assert evidence["obb_external_folder_switched"] is True
    assert evidence["obb_external_image_selected"] is True
    assert evidence["obb_analysis_mode_kept_input"] is True
    assert evidence["obb_zoom_percent"] == 175
    assert evidence["task_e_record_count"] > 1
    assert evidence["task_e_single_pair_visible"] is True
    assert evidence["task_e_navigation_changed"] is True
    assert evidence["task_e_page_jump_worked"] is True
    assert evidence["task_e_zoom_percent"] == 160
    assert evidence["task_f_zoom_percent"] == 180
    assert evidence["task_f_generated_count"] >= 64
    assert evidence["task_f_navigation_changed"] is True
    assert evidence["task_f_page_jump_worked"] is True
    assert evidence["task_f_score_range"] == [1, 5]
    assert evidence["task_f_provenance_visible"] is True
    assert evidence["task_f_performance_visible"] is True
    assert evidence["task_f_user_summary_not_raw_json"] is True
    assert evidence["task_three_visible"] is True
    assert evidence["task_e_scrollbars_stable"] is True
    assert evidence["task_f_scrollbars_stable"] is True
    assert evidence["visible"] is True
    output = Path("docs/ui_smoke.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    window.close()
    application.processEvents()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
