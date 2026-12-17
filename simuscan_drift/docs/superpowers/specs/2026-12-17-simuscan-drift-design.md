# SimuScan-Drift：热漂移增广与 CPU 轻量微调设计说明

- 日期：2026-12-17
- 状态：已确认路线 A，GUI 放第二阶段
- 目标环境：Windows，`afm_drift` conda 环境（Python 3.9，CPU-only PyTorch）
- 参考项目：[SimuScan-AFMtools](https://github.com/Rmillansol/SimuScan-AFMtools)

## 1. 背景与目标

现有 `afm_thermal_digital_twin` 已经具备：

- 温度程序 → 六状态热网络 → 虚拟温度传感器；
- 热-机耦合产生的 XYZ 漂移轨迹；
- 时间分辨光栅扫描和 AFM 高度图。

SimuScan-AFMtools 提供：

- 4 类几何形状（ellipse / hexagon / square / triangle）的合成 AFM 数据集；
- COCO、YOLO、U-Net 标注格式；
- YOLOv8 分割模型与权重 `geometric.pt`、`Bacillus_cocos.pt` 等；
- 训练脚本和自动扫描 GUI。

用户没有 GPU，时间有限，但可以在 `afm_drift` 环境中安装 `ultralytics`。
因此本阶段不重新实现 SimuScan，而是在它的数据集和权重上补上**热漂移微调链路**：

1. 从现有热漂移模型生成漂移轨迹库；
2. 对 SimuScan 的 YOLO 分割数据集做逐行热漂移增广，图像与标注同步变换；
3. 以 `geometric.pt` 等权重热启动，在 CPU 上冻结主干做少量 epoch 微调；
4. 在 clean / 不同漂移强度的测试集上比较微调前后的分割指标；
5. 输出可复现的配置、清单、指标表和示例图。

## 2. 非目标（v1）

- 不重新实现 SimuScan 的形状生成、tip convolution、COCO/YOLO/U-Net 转换；
- 不改写 `afm_thermal_digital_twin` 的物理模型和已有测试；
- 不训练新的类别体系，不重新设计网络结构；
- 不实现实时漂移补偿、配准或测试时校正；
- 不连接 Nanosurf DriveAFM 或任何真实 AFM 硬件；
- GUI 不在 v1，放到第二阶段。

## 3. 运行环境

主环境：

```text
C:\Users\hzfq0862\AppData\Local\anaconda3\envs\afm_drift\python.exe
```

已确认：

- Python 3.9.25
- torch 2.8.0+cu126（无 GPU，使用 CPU）
- torchvision 0.23.0
- numpy 2.0.2、scipy 1.13.1、pillow 11.3.0、PyYAML 6.0.3
- 缺少：`ultralytics`、`opencv`、`pytest`

安装命令：

```powershell
C:\Users\hzfq0862\AppData\Local\anaconda3\envs\afm_drift\python.exe -m pip install ultralytics pytest
```

要求：

- 使用 CPU 训练，所有 `device` 默认 `"cpu"`；
- 设置 `amp=False`、`workers=0`，避免 CPU/Windows 上的半精度与多进程问题；
- 代码保持 Python 3.9 兼容，不依赖 3.10+ 语法；
- 不要求升级或替换已安装的 torch；
- 若在 Python 3.9 上装不到合适的 ultralytics，退回新建 Python 3.11 环境，包组合相同。

## 4. 目录结构

```text
drift_simulation/
  simuscan_drift/
    README.md
    ATTRIBUTION.md
    requirements.txt
    requirements-dl.txt
    pytest.ini
    configs/
      default.yaml
    data/
      drift_bank.npz
    simuscan_drift/
      __init__.py
      __main__.py
      cli.py
      configuration.py
      drift_bank.py
      drift_field.py
      warping.py
      labels.py
      dataset_builder.py
      training.py
      evaluation.py
      reporting.py
      demo.py
    tests/
      test_drift_bank.py
      test_drift_field.py
      test_labels.py
      test_dataset_builder.py
      test_cli.py
    docs/
      superpowers/specs/2026-12-17-simuscan-drift-design.md
```

`data/drift_bank.npz` 由 `make-bank` 生成后随项目保存，运行时不再依赖
`afm_thermal_digital_twin` 的导入路径。重新生成时才需要 `--twin-root`。

## 5. 数据流

```text
afm_thermal_digital_twin 配置 (fast/slow heating + instrument)
        │  simulate_thermal + compute_drift
        ▼
drift_bank.npz（保持阶段内的 dx_nm(t), dy_nm(t)）
        │
SimuScan YOLO-seg 数据集（images/{train,val,test}, labels/{train,val,test}）
        │  build-dataset
        ▼
clean + 逐行热漂移变体（图像 + polygon 标签同步变换）
        │
        ├─ train_dataset/  → YOLO(geometric.pt) 冻结主干 CPU 微调
        │
        └─ test_clean/ + test_drift_{mild,medium,severe}/
                 │
                 ▼
        evaluate：base vs tuned 的 box/mask mAP 对比报告
```

## 6. 漂移轨迹库

`make-bank` 使用现有项目里的默认配置：

- `configs/instrument.yaml`
- `configs/fast_heating.yaml`
- `configs/slow_heating.yaml`

只调用热网络和耦合计算，不运行参考表面或光栅扫描：

```python
thermal = simulate_thermal(program, instrument.thermal, output_times_s=program.time_grid())
drift = compute_drift(thermal, instrument.thermo_mechanical)
```

保存 hold 阶段的轨迹，时间从 hold 起点开始归一化为相对时间：

- `protocol_names`
- `<name>__t_s`
- `<name>__dx_nm`
- `<name>__dy_nm`
- `<name>__hold_start_s`
- `<name>__hold_end_s`

默认 `frame_time_s = 240.0`、`fov_nm = 1000.0`。在现有快速/慢速加热配置下，
240 s 窗口内的相对横向漂移（ptp）约为：

| 协议 | 中位最大相对漂移 (nm) | 在 1000 nm / 512 px 下的像素量 |
|---|---:|---:|
| fast_heating | 25.6 | 13.1 px |
| slow_heating | 19.1 | 9.8 px |

因此严重度倍数 0.5 / 1.0 / 1.5 对应约 5–20 px 的逐行位移，足以覆盖
低/中/高漂移测试集，同时不至于让 50 px 的目标全部移出画面。

采样规则：

1. 每条变体在 fast/slow 中随机选一个协议；
2. 在 hold 阶段随机取长度为 `frame_time_s` 的窗口；
3. 窗口内 `dx(t)`、`dy(t)` 减去第一行值，得到帧内相对漂移；
4. 随机旋转 0/90/180/270 度；
5. 乘以严重度倍数（训练随机，测试固定）；
6. 用 `px_per_nm = width / fov_nm` 转为像素，插值到 `height` 个扫描行。

如果窗口长度大于 hold 时长，直接报错，不做静默截断。

## 7. 逐行漂移场与图像变换

对输出图像的第 `y` 行，扫描时刻近似为：

```text
t(y) = (y / (height - 1)) * frame_time_s
```

该行的位移为 `(dx[y], dy[y])`。图像采用反向采样：

```text
I_out[y, x] = I_clean[y + dy[y], x + dx[y]]
```

- 使用 `scipy.ndimage.map_coordinates`，双线性插值；
- 仅支持 8-bit 灰度或 8-bit RGB（SimuScan 数据为 8-bit PNG）；
- 边界使用最近邻填充，保存为 PNG；
- 若 `y + dy[y]` 非单调，先投影为单调序列，保证标签逆映射有唯一解；
  图像和标签使用同一份修正后的 `dy`。

这是一个“慢轴逐行均匀漂移”近似：每行内部的快轴时间变化被忽略。
它抓住了 AFM 热漂移中主要的逐行错动和剪切，v1 不实现行内连续变形。

## 8. 标签变换

输入为 YOLO 分割标签：

```text
class x1 y1 x2 y2 ...   （归一化到 0–1 的多边形）
```

若标签只有 4 个数（检测框），先转成矩形多边形再进入同一流程。

变换步骤：

1. 归一化坐标转为像素坐标；
2. 在每条多边形边上加密，最大步长 2 px，避免长边在非线性位移下失真；
3. 对每个顶点做逆映射：已知输入点 `(x_in, y_in)`，先解 `y_out + dy[y_out] = y_in`，
   再算 `x_out = x_in - dx[y_out]`；
4. 用 Sutherland–Hodgman 把多边形裁剪到图像矩形内；
5. 去掉面积小于 1 px² 或点数少于 3 的多边形；
6. 归一化后以 6 位小数写回。

`y_out` 的求解通过预先计算的单调映射 `y_in[y_out] = y_out + dy[y_out]`
和 `numpy.interp` 完成，避免每个顶点单独迭代。

每个变体记录被裁剪、被丢弃的标注数量；在 manifest 中汇总，
不静默丢失。

## 9. 数据集生成

输入目录为 SimuScan 的 YOLO 数据集（可来自其 GitHub 仓库）：

```text
<source>/
  images/{train,val,test}/
  labels/{train,val,test}/
  dataset.yaml    # 只读取 names；其中的机器绝对路径会被忽略
```

输出目录：

```text
<out>/
  train_dataset/
    dataset.yaml
    images/train/  labels/train/
    images/val/    labels/val/
  test_clean/
    dataset.yaml
    images/test/   labels/test/
  test_drift_mild/
  test_drift_medium/
  test_drift_severe/
  manifest.json
```

默认参数（`configs/default.yaml`，CLI 可覆盖）：

| 参数 | 默认值 |
|---|---|
| `frame_time_s` | 240.0 |
| `fov_nm` | 1000.0 |
| `variants_train` | 2 |
| `variants_val` | 1 |
| `variants_test` | 1（每个严重度各 1 张） |
| `train_severity` | [0.5, 1.5] 连续均匀 |
| `severity_levels.mild` | 0.5 |
| `severity_levels.medium` | 1.0 |
| `severity_levels.severe` | 1.5 |
| `rotate_multiples_of_90` | true |
| `max_edge_step_px` | 2.0 |
| `min_polygon_area_px2` | 1.0 |
| `seed` | 2025 |

生成规则：

- train：每张源图复制 1 张 clean，再加 `variants_train` 张随机严重度漂移图；
- val：每张源图复制 1 张 clean，再加 `variants_val` 张中等严重度漂移图；
- test_clean：复制 test 原图；
- test_drift_<name>：每张源图各生成一张对应严重度的漂移图；
- 文件名：clean 保留原名，漂移变体加 `__dNNN` 或严重度后缀；
  label 同名同后缀；
- 所有变体随机种子由总种子与 split、序号、stem 确定性派生；
- 只为对应 split 生成变体，绝不跨 split 增广，避免数据泄漏；
- 输出目录必须为空或不存在；否则要求显式 `--overwrite`。

`manifest.json` 至少包含：源/输出路径、总种子、bank 路径与 SHA-256、
每个 split 的原图数/变体数/生成图数、漂移严重度、裁剪与丢弃标注计数、
以及生成时间。

## 10. 训练

命令：

```powershell
python -m simuscan_drift train ^
  --data runs/simuscan/dataset/train_dataset/dataset.yaml ^
  --weights <SimuScan>/AppAutomatitation/models/geometric.pt ^
  --preset quick ^
  --out runs/simuscan/finetune
```

实现要点：

- 使用 `ultralytics.YOLO`；
- 加载权重后检查 `model.names` 与数据集 `names` 是否一致；不一致时报错，
  除非显式 `--allow-class-mismatch`；
- 训练参数显式设置：
  - `device="cpu"`
  - `amp=False`
  - `workers=0`
  - `freeze=10`
  - `mosaic=0.0`（CPU 上减少预处理开销）
  - `mixup=0.0`
- 预设：
  - `quick`：`epochs=3, imgsz=256, batch=8, freeze=10`
  - `standard`：`epochs=5, imgsz=320, batch=8, freeze=10`
- 显式传入的 `--epochs/--imgsz/--batch/--freeze` 覆盖预设；
- 输出目录 `<out>/runs/<run_name>`，训练结束后写
  `train_manifest.json`，记录参数、环境、最佳权重路径；
- 训练过程中不修改原始 SimuScan 仓库和原始数据集。

这些配置面向“无 GPU、快速迭代”；是否足够恢复漂移下的精度，由评估结果决定，
不预先承诺。

## 11. 评估

命令：

```powershell
python -m simuscan_drift evaluate ^
  --data runs/simuscan/dataset ^
  --weights base=<SimuScan>/AppAutomatitation/models/geometric.pt ^
            tuned=runs/simuscan/finetune/runs/quick/weights/best.pt ^
  --imgsz 256 --device cpu ^
  --out runs/simuscan/eval
```

行为：

- 对 `test_clean` 和所有 `test_drift_*` 运行 `model.val(..., split="test")`；
- 收集 box/mask 的 mAP50、mAP50-95、precision、recall；
- 输出 JSON、CSV、Markdown 表，以及每个权重的相对 clean 下降和
  微调权重相对 base 的提升；
- 允许只传入一个权重（例如先测 base）或任意多个权重；
- 不修改原始数据，不把漂移测试集结果当成真实 AFM 实验结论。

## 12. 演示与可验证性

`demo` 子命令用本项目内置的合成小样本验证数据端：

- 生成带 4 类几何形状的 4 张小图及 YOLO 标签；
- 生成 tiny drift bank（不依赖物理项目时的回退）；
- 调用同一套 build-dataset；
- 输出 clean / drift 图像与多边形叠加对比图到 `runs/demo/`。

它不替代真实数据评估，但保证在当前没有 ultralytics 的会话里也能端到端
验证漂移与标签变换。

## 13. 错误处理

- 目录缺失、图像数为 0、缺失 labels 目录、无合法图像：非零退出，信息明确；
- 标签格式错误（类号越界、坐标非数值、多边形不足 3 点）：逐条报告并跳过，
  计数写入 manifest；
- 输出目录已存在且非空：报错，除非 `--overwrite`；
- `frame_time_s` 超过 bank 中 hold 时长：报错；
- 找不到 bank / bank 损坏：报错，提示运行 `make-bank`；
- `ultralytics` 或 torch 不可用：报错并给出环境安装提示；
- 模型类别名与数据集不一致：报错，除非显式忽略；
- 训练中断：输出目录保留中间结果，不谎报成功。

## 14. 测试

用 pytest 运行，核心测试不依赖 torch/ultralytics：

- 漂移轨迹库加载、协议名称、时间轴单调性；
- 240 s 窗口采样和确定性；
- 常位移场下图像平移方向与标签逆映射方向一致；
- 多边形加密、裁剪和丢点逻辑；
- 严重度倍数导致位移按比例变化；
- 用合成小图构建完整 YOLO 数据集，检查文件数、标签格式和可复现性；
- CLI 参数解析与错误子句；
- 导入命令 `python -m simuscan_drift --help`。

torch/ultralytics 相关测试在缺少依赖时显式 skip，不伪装通过。
验收还包含一次人工检查：用真实 `geometric.pt` 和 SimuScan 数据集
在 `afm_drift` 环境中跑通 quick 微调与评估（需要用户先安装依赖并克隆仓库）。

## 15. 分阶段

- **v1（本次）**：漂移库、数据增广、CPU 微调脚本、评估报告、demo、README。
- **v2**：轻量 Tkinter GUI（加载图片/权重、预览漂移、运行推理、对比结果），
  不接真实 AFM 硬件。
- **v3（可选）**：行内连续漂移、测试时漂移校正、COCO/U-Net 导出、
  更多模型/类别。

## 16. 实施补充（2026-12-17）

实际检查 SimuScan-AFMtools 后发现：

- `geometric.pt` 是 **detection** 模型，类别顺序为
  `rectangle / circle / triangle / hexagon`；
- `_YOLO` 标签是 `class + bbox + polygon` 的**混合格式**，不是标准 YOLO-seg；
- 仓库的 `geometric_bacillus_cocos_DNA.pt` 才是分割模型，共 8 类。

最终实际运行采用 `configs/simuscan_geometric.yaml`：
`label_format: detect`、`source_label_format: hybrid`，并按形状含义映射
`ellipse→circle`、`square→rectangle`、`triangle→triangle`、`hexagon→hexagon`。
分割/多边形链路仍保留在代码中，用于以后使用分割模型或转换后的 `_YOLO_SEG` 数据。
结果与复现命令见项目根目录的 `README.md`。

## 17. 归属与许可

SimuScan-AFMtools 的代码和数据按 CC BY 4.0 发布。本项目：

- 不复制或再分发其权重和数据集，只提供指向本地路径的命令；
- 在使用其数据集/权重的文档中注明出处：
  Millan-Solsona et al., *SimuScan: Label-Free Deep Learning for Autonomous AFM*, 2025；
- 本项目的增广与训练适配代码为新增实现。
