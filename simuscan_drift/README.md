# SimuScan-Drift

在 [SimuScan-AFMtools](https://github.com/Rmillansol/SimuScan-AFMtools) 的数据和权重之上，
增加**热漂移增广 + CPU 轻量微调 + 漂移鲁棒性评估**。不重新实现形状生成器、COCO/YOLO/U-Net
转换或 DriveAFM 硬件 GUI。

热漂移轨迹来自 `../afm_thermal_digital_twin` 的温度-漂移模型。增广时把轨迹变成逐扫描行的
像素位移，图像按同一映射重采样，标签用同一逆映射同步变换。底层同时支持检测（bbox）和
分割（polygon）标签。

![demo](docs/images/overlay_comparison.png)

上图是内置几何样本的变换演示：左边 clean，右边 medium 热漂移；彩色线是变换后的标签。

## 当前验证状态

- 测试：**48 个**。主 `.venv`（Python 3.14）48 passed；`afm_drift`（Python 3.9）46 passed
  + 2 skipped（后两条是“缺少 ultralytics 时报错”的测试，在已安装 ultralytics 的环境里按设计跳过）。
- 在 `afm_drift` 中已实际跑通：真实漂移库生成、内置 demo、SimuScan 检测数据集构建、
  基线评估、CPU quick 微调、微调后评估。
- 真实数据流程使用 `geometric.pt`（检测模型），不是分割模型；因此报告只报告 box mAP。
- 当前结果（mAP50-95 box，test 16 张 / 128 个目标，`imgsz=256`，CPU）：

| 测试集 | 原始 `geometric.pt` | 微调后 best.pt | 提升 |
|---|---:|---:|---:|
| test_clean | 0.7508 | 0.8582 | +0.1075 |
| test_drift_mild | 0.7681 | 0.8657 | +0.0975 |
| test_drift_medium | 0.7433 | 0.8194 | +0.0761 |
| test_drift_severe | 0.7468 | 0.8285 | +0.0818 |

严重漂移测试集的 mAP50 也从 0.9632 提升到 0.9901；其他测试集的 mAP50 两份权重都是 1.0000。
完整报告见 [report.md](runs/simuscan_geometric/eval/report.md)（JSON/CSV 同目录）；
归档副本见 [docs/results/simuscan_geometric_eval.md](docs/results/simuscan_geometric_eval.md)。

![SimuScan detection](docs/images/simuscan_detection_comparison.png)

上图是一个严重漂移样本（`000073__severe.png`）：原始模型检测 7 个目标，微调后检测 8 个；
微调后的模型补回了左下角的 rectangle。

微调权重位于
[runs/simuscan_geometric/finetune/quick/weights/best.pt](runs/simuscan_geometric/finetune/quick/weights/best.pt)。

## 运行环境

当前实际使用的解释器：

```text
C:\Users\hzfq0862\AppData\Local\anaconda3\envs\afm_drift\python.exe
```

- Python 3.9.25、torch 2.8.0+cu126（无 GPU，使用 CPU）
- ultralytics 8.4.244、opencv 5.1.0、pytest
- numpy 2.0.2、scipy 1.13.1、pillow 11.3.0、PyYAML 6.0.3

在另一台机器上复现时安装：

```powershell
$PY = "C:\Users\hzfq0862\AppData\Local\anaconda3\envs\afm_drift\python.exe"

# 在 simuscan_drift 目录下执行
& $PY -m pip install -r requirements.txt -r requirements-dl.txt
```

## SimuScan 数据的两个特殊点

### 1. `geometric.pt` 是检测模型

```text
task = detect
names = {0: rectangle, 1: circle, 2: triangle, 3: hexagon}
```

而仓库的 `datasets/20250922_174657_YOLO` 标签类别顺序是：

```text
0 ellipse, 1 hexagon, 2 square, 3 triangle
```

因此必须按形状含义重映射，否则类别会错位：

| 源类别 | 映射到 `geometric.pt` |
|---|---|
| ellipse (0) | circle (1) |
| hexagon (1) | hexagon (3) |
| square (2) | rectangle (0) |
| triangle (3) | triangle (2) |

`configs/simuscan_geometric.yaml` 保存了这份映射和 `label_format: detect`。

### 2. `_YOLO` 标签是 `class + bbox + polygon` 混合格式

SimuScan 的 YOLO 标签行实际形如：

```text
class cx cy w h x1 y1 x2 y2 ...
```

前 4 个数是检测 bbox，后面才是分割 polygon。不是标准 YOLO-seg 的
`class x1 y1 x2 y2 ...`。本项目用 `source_label_format: hybrid` 解析它：
用 polygon 做漂移变换，再转成检测 bbox 写回；不把 bbox 数字误当成多边形顶点。

## 复现本次 SimuScan 结果

以下命令均已在 `afm_drift` 环境中实际执行过。

```powershell
$PY = "C:\Users\hzfq0862\AppData\Local\anaconda3\envs\afm_drift\python.exe"
$SIMUSCAN = "C:\Users\hzfq0862\PycharmProjects\SimuScan-AFMtools"
```

### 1. 构建检测数据集

```powershell
& $PY -m simuscan_drift build-dataset `
  --source "$SIMUSCAN\datasets\20250922_174657_YOLO" `
  --out runs\simuscan_geometric\dataset `
  --config configs\simuscan_geometric.yaml `
  --bank data\drift_bank.npz --overwrite
```

源 split：train 56、val 8、test 16 张。默认生成 168 张训练图、16 张 val 图、
16 张 clean test，以及 mild / medium / severe 各 16 张漂移 test。
标签全部转成检测 bbox 并完成类别重映射；本次没有标注被丢弃。

### 2. 基线评估

```powershell
& $PY -m simuscan_drift evaluate `
  --data runs\simuscan_geometric\dataset `
  --weights "base=$SIMUSCAN\AppAutomatitation\models\geometric.pt" `
  --out runs\simuscan_geometric\eval_base --imgsz 256
```

### 3. CPU quick 微调

```powershell
& $PY -m simuscan_drift train `
  --data runs\simuscan_geometric\dataset\train_dataset\dataset.yaml `
  --weights "$SIMUSCAN\AppAutomatitation\models\geometric.pt" `
  --out runs\simuscan_geometric\finetune --preset quick
```

`quick`：3 个 epoch、`imgsz=256`、`batch=8`、`freeze=10`，CPU、`amp=False`、`workers=0`、
`mosaic=0`。本次 168 train / 16 val，约 **36 秒**（Ryzen 7 250，无 GPU）。
`standard` 为 5 epoch / 320 px，可自行选择。

### 4. 对比原始权重与微调权重

```powershell
& $PY -m simuscan_drift evaluate `
  --data runs\simuscan_geometric\dataset `
  --weights "base=$SIMUSCAN\AppAutomatitation\models\geometric.pt" `
            "tuned=runs\simuscan_geometric\finetune\quick\weights\best.pt" `
  --out runs\simuscan_geometric\eval --imgsz 256
```

`--weights` 支持 `label=path` 和一次给多个值，也可以重复 `--weights`。
输出：

- [runs/simuscan_geometric/eval/report.md](runs/simuscan_geometric/eval/report.md)
- `runs/simuscan_geometric/eval/metrics.json`
- `runs/simuscan_geometric/eval/metrics.csv`

报告包含 mAP50、mAP50-95、precision、recall，以及相对 clean 的变化和
`tuned - base` 对比。box 和 mask 两类指标列都会输出，检测模型没有 mask 时显示 `-`。

## 其他命令

```powershell
# 1. 不依赖模型/GPU 的合成演示
& $PY -m simuscan_drift demo --out runs\demo

# 2. 从热漂移项目重新生成轨迹库（仓库已带 data/drift_bank.npz）
& $PY -m simuscan_drift make-bank `
  --twin-root ..\afm_thermal_digital_twin `
  --out data\drift_bank.npz --force
```

## 设计要点

- 漂移库：hold 阶段完整 `dx_nm(t) / dy_nm(t)`；每张变体随机取窗口、随机旋转
  0/90/180/270°、乘严重度，再按 `像素/纳米 = 图像宽度 / fov_nm` 转像素。
- 逐行漂移：`I_out[y,x] = I_clean[y + dy[y], x + dx[y]]`，双线性重采样。
- 标签逆映射：先解 `y_out + dy[y_out] = y_in`，再算 `x_out = x_in - dx[y_out]`；
  多边形边按 2 px 加密后用 Sutherland–Hodgman 裁剪到图像内，面积过小则丢弃。
- 检测输出：从变换后的 polygon 计算 bbox；也可以保留 polygon 输出分割数据集。
- 变体种子由 `seed + split + stem + index` 经 blake2b 派生，构建结果可复现。
- 只为对应 split 生成变体，不跨 train/val/test 增广。
- 图像支持 8-bit 灰度或 RGB；SimuScan 数据为 8-bit PNG。

## 测试

```powershell
# 主 .venv（Python 3.14）
..\.venv\Scripts\python.exe -m pytest -q

# afm_drift（Python 3.9）
& $PY -m pytest -q
```

核心数据端测试不需要 torch/ultralytics；当前总计 48 个测试。缺少 ultralytics 时的错误路径
也有覆盖；在已安装 ultralytics 的 `afm_drift` 中，这两条会按设计跳过。

## 命令行总览

```text
python -m simuscan_drift make-bank
python -m simuscan_drift build-dataset
python -m simuscan_drift train
python -m simuscan_drift evaluate
python -m simuscan_drift demo
```

## 受限环境说明

本项目的某些自动检查在受限的 Windows 沙箱里运行时，Ultralytics 会尝试创建命名管道来做
线程池/进程池，可能报 `[WinError 5] Access is denied`。可以设置：

```powershell
$env:SIMUSCAN_DRIFT_SERIAL_ULTRALYTICS = "1"
```

让标签/图像缓存扫描改用顺序实现。普通本地终端不需要这个开关。本仓库的验证运行使用了它。

## 限制与后续

- 当前实际验证的是检测模型 `geometric.pt`；分割模型
  `geometric_bacillus_cocos_DNA.pt` 没有在本项目中微调。
- v1 只做“每行均匀漂移”，忽略每行快轴时间内的行内变化；
- 不实现实时漂移补偿/配准/测试时校正；
- 不接真实 AFM，也没有 GUI（GUI 是第二阶段）；
- 不重写 SimuScan 的 COCO/U-Net 转换和自动扫描流程；
- test split 只有 16 张图，指标存在随机性；本次是一个 seed 的单次结果；
- 原始 `geometric.pt` 在该漂移量级下已经较强，微调提升约 0.08–0.11 mAP50-95，
  但不应外推到未测试的漂移强度或真实实验。

## 归属与引用

数据和权重来自 [Rmillansol/SimuScan-AFMtools](https://github.com/Rmillansol/SimuScan-AFMtools)，
其代码与数据按 CC BY 4.0 发布。使用或发布前请阅读 [ATTRIBUTION.md](ATTRIBUTION.md)。
