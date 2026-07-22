# 前端界面方案调研与落地决策

## 调研结论

| 方案 | 可借鉴内容 | 主要限制 | 本项目决定 |
|---|---|---|---|
| [PyQt-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets) | Fluent 导航、设置卡片、页面堆栈和 Gallery 示例 | Python 版本为 GPLv3/商业双许可，引入后还会增加主题和无边框窗口依赖 | 只借鉴信息架构，不复制代码、不新增依赖 |
| [qt-material](https://github.com/UN-GCPDS/qt-material) | 可快速提供 PySide6 Material 样式表 | 主要解决配色和控件外观，不解决当前“参数表单挤占结果区”的结构问题 | 不引入 |
| [Qt for Python QStackedWidget](https://doc.qt.io/qtforpython-6.8/PySide6/QtWidgets/QStackedWidget.html) | 原生多页面容器，可保持现有 PySide6 技术栈 | 仍需自行设计导航和设置分组 | 采用同类的原生多页面思路，使用现有 QTabWidget/QScrollArea 实现 |
| [Microsoft Windows NavigationView 指南](https://learn.microsoft.com/en-us/windows/apps/develop/ui/controls/navigationview) | 顶部导航适用于不超过五个同级页面，并能给内容保留更多空间 | WinUI 控件不能直接用于 PySide6 | 采用四个顶部入口：三个实验页和最后一个设置页 |
| [Microsoft Windows 设置页指南](https://learn.microsoft.com/en-us/windows/apps/design/app-settings/guidelines-for-app-settings) | 低频参数集中到独立、全窗口、可滚动设置页；常用命令留在工作流页面 | 需要映射为 Qt 控件 | 完整采用这一信息架构 |

## 已落地结构

- 实验一、实验二、实验三主页只保留常用操作、结果图、指标、翻页和缩放。
- 新增独立“参数设置”主页，按任务 A/B、C/D、E/F 分成三个设置分区。
- 模型路径、输入输出目录、阈值、训练轮数、生成数量等低频参数全部迁入设置页。
- 每个实验主页和设置分区都有双向入口，修改控件后立即作用于原有后端对象，不复制状态。
- 保持纯 PySide6，不引入新的 UI 框架，避免许可、打包体积和控件兼容性风险。
