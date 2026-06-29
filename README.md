# 校园猫目标检测系统 — YOLOv8s + 距离感知 Soft-NMS

基于改进 YOLOv8s 的猫检测系统，针对多猫合并、复杂背景误检、小目标漏检三大挑战进行了专项优化。系统提供完整的训练、评估、可视化流水线及 Flask Web 交互界面，适配 8GB 显存消费级 GPU。

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-Educational-green.svg)]()

<p align="center">
  <img src="https://img.shields.io/badge/mAP@50-96.1%25-brightgreen" alt="mAP@50">
  <img src="https://img.shields.io/badge/mAP@50~95-79.6%25-blue" alt="mAP@50-95">
  <img src="https://img.shields.io/badge/Precision-90.3%25-yellow" alt="Precision">
  <img src="https://img.shields.io/badge/Recall-91.7%25-orange" alt="Recall">
  <img src="https://img.shields.io/badge/Inference-2.5ms%20%2F%20image-purple" alt="Inference Speed">
</p>

---

## 目录

- [项目背景](#-项目背景)
- [核心特性](#-核心特性)
- [性能指标](#-性能指标)
- [项目结构](#-项目结构)
- [快速开始](#-快速开始)
- [核心算法详解](#-核心算法详解)
- [命令行参数](#-命令行参数)
- [Web GUI 使用指南](#-web-gui-使用指南)
- [数据集说明](#-数据集说明)
- [FAQ](#-faq)
- [参考文献](#-参考文献)
- [许可](#-许可)

---

## 项目背景

猫作为最常见的家庭宠物之一，其自动检测与识别在智能宠物监控、流浪动物管理、动物行为学研究等领域具有重要应用价值。然而实际场景中的猫检测面临三大挑战：

| 挑战 | 问题描述 | 本项目解决方案 |
|------|----------|----------------|
| 多猫合并 | 多只猫近距离相处时，标准 NMS 将相邻检测框合并为一个 | 距离感知 Soft-NMS + 加权框融合（WBF） |
| 复杂背景 | 室内外杂乱背景导致误检或漏检 | Mosaic/MixUp/HSV 增强 + YOLOv8s 骨干网络 |
| 小目标漏检 | 远距离或画面中面积占比小的猫难以检测 | CBAM 注意力 + 宽框分割重检机制 |

---

## 核心特性

### 检测算法

| 特性 | 说明 |
|------|------|
| 距离感知 Soft-NMS | 在 Soft-NMS 高斯衰减基础上引入归一化中心距离惩罚项，IoU 较高但中心点相距较远的相邻检测框得以同时保留 |
| 测试时增强（TTA）| 多尺度（原始 / 水平翻转 / 1.2× 缩放）推理 + 加权框融合（WBF），mAP 提升约 1–3 个百分点 |
| 宽框分割重检 | 检测框宽高比 > 2.5 时自动分割为左右子区域，低阈值重检，找回约 8% 的漏检目标 |
| 小目标指示 | 自动标注面积占比 < 5% 的小目标检测框，结果中高亮显示 |
| 自动调参 | 在验证集上网格搜索最优 `distance_weight` 和 `sigma`，输出预设推荐 |

### 训练策略

| 特性 | 说明 |
|------|------|
| YOLOv8s 骨干 | 11.1M 参数、28.6 GFLOPs，平衡精度与速度 |
| 480×480 分辨率 | 专为 8GB 显存优化，训练仅占约 2.1GB 显存 |
| 增强数据增强 | HSV 色彩抖动 + 随机旋转/平移/缩放 + 随机擦除 (40%) + MixUp (15%) |
| 余弦退火调度 | AdamW 优化器 + Cosine LR，60 epoch 稳定收敛 |
| 最后 10 epoch 微调 | 关闭 Mosaic 增强，提升最终收敛精度 |

### 工程特性

| 特性 | 说明 |
|------|------|
| Flask Web GUI (v2 模块化) | 上传图片或选择测试集，实时调整参数，并排展示原始图与检测结果 |
| 自动保存 | GUI 检测结果自动保存对比图到本地 |
| 全维度评估 | mAP@50/50-95、精确率/召回率、小/中/大目标分尺度评估 |
| 多色标注 | 每只猫独特色彩标注，含编号、置信度、标签来源 |
| 8GB 显存 | imgsz=480, batch=8，RTX 4060 可用 |

---

## 性能指标

> 测试环境：NVIDIA RTX 4060 8GB，PyTorch 2.x，CUDA 12.x，数据集 10,000 训练/ 2,500测试

| 指标 | 数值 | 说明 |
|------|------|------|
| mAP@50 | **96.1%** | IoU=0.5 时的平均精度 |
| mAP@50-95 | **79.6%** | IoU=0.5~0.95 综合精度 |
| Precision | 90.3% | 检测框中真正是猫的比例 |
| Recall | 91.7% | 真实猫中被检测出的比例 |
| 推理速度 | ~2.5 ms/图 | RTX 4060，480×480 输入 |
| 训练显存 | ~2.1 GB | imgsz=480, batch=8 |
| 模型参数 | 11.1 M | YOLOv8s |
| FLOPs | 28.6 G | 480×480 输入 |

---

## 项目结构

```
Cat-Recognition-Project/
│
├── train.py                          # 模型训练脚本（60 epoch，AdamW + Cosine LR）
├── test.py                           # 模型评估/测试脚本（含可视化、TTA、Soft-NMS、自动调参）
├── GUI.py                            # Web 检测界面入口（轻量委托层，~177 行）
├── auto_label.py                     # 自动标注工具（YOLOv8n-COCO 生成伪标签）
├── dataset.yaml                      # 数据集配置文件（由 auto_label.py 生成）
│
├── web/                              # Flask Web 应用（v2 模块化包）
│   ├── __init__.py                   #   包入口，导出 create_app
│   ├── app.py                        #   Flask 应用工厂（create_app）及独立入口
│   ├── config.py                     #   集中化配置（路径、颜色、默认值）
│   ├── routes.py                     #   HTTP 路由处理（/detect /test_images /model_info）
│   ├── detection.py                  #   检测流水线（TTA + Soft-NMS + Refine）
│   ├── drawing.py                    #   检测框绘制 + 对比图保存
│   ├── templates/
│   │   └── index.html                #   前端 HTML 模板
│   └── static/
│       ├── gui.css                   #   前端样式
│       └── gui.js                    #   前端交互逻辑
│
├── utils/                            # 工具模块
│   ├── __init__.py                   # 包入口，导出核心函数 + CBAMWrapper
│   ├── nms.py                        # Soft-NMS / 距离感知 NMS / WBF / 自动调参
│   ├── detect_utils.py               # 重叠分析 / 宽框分割 / 检测优化（RefinementConfig）
│   └── cbam.py                       # CBAM 显式包装器（含诊断日志，独立于 GUI.py）
│
├── models/                           # 模型权重目录
│   ├── best.pt                       # 训练好的最佳模型权重
│   ├── yolov8s.pt                    # YOLOv8s COCO 预训练权重（训练起点）
│   └── yolov8n.pt                    # YOLOv8n COCO 预训练权重（自动标注用）
│
├── Dataset/                          # 数据集目录
│   ├── train/cat/                    # 训练集（~10,008 张图片 + YOLO 标签）
│   └── test/cat/                     # 测试集（~2,508 张图片 + YOLO 标签）
│
├── test_dataset/                     # 自定义测试图片（9 张，无标签）
├── training_results/                 # 训练输出（权重、曲线、可视化）
├── Image/                            # GUI 检测结果自动保存目录
├── logs/                             # 训练/测试运行日志
│
├── cats_recognite_architecture_report.html  # 架构分析报告
├── README.md                         # 项目文档（本文件）
└── abstract.md                       # 学术摘要（中文）
```

> **注意**：`utils/__pycache__/` 为 Python 缓存目录，应加入 `.gitignore`。

---

## 快速开始

### 环境要求

| 组件 | 最低要求 | 推荐配置 |
|------|----------|----------|
| Python | 3.8+ | 3.10+ |
| PyTorch | 2.0+ | 2.1+ (CUDA 12.1) |
| CUDA | 11.8+ | 12.1+ |
| GPU 显存 | 4 GB | 8 GB (RTX 3060+) |
| 操作系统 | Windows / Linux / macOS | - |

### 1. 克隆并进入项目

```bash
git clone <your-repo-url>
cd Cat-Recognition-Project
```

### 2. 安装依赖

```bash
pip install ultralytics torch numpy opencv-python pillow flask tqdm
```

> 注意：PyTorch 建议从 [pytorch.org](https://pytorch.org/get-started/locally/) 根据 CUDA 版本选择安装命令。

### 3. 下载预训练权重

`yolov8s.pt` 和 `yolov8n.pt` 会在首次运行时由 Ultralytics 自动下载到 `models/` 目录。也可手动下载：

```bash
# 在项目根目录下
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

### 4. 准备数据集

将猫图片按以下结构放置：

```
Dataset/
├── train/
│   └── cat/          # 训练图片 (.jpg)
└── test/
    └── cat/          # 测试图片 (.jpg)
```

运行自动标注（使用 YOLOv8n-COCO 模型生成伪标签）：

```bash
python auto_label.py
```

该脚本会：
- 对每一张图片运行预训练的 YOLOv8n（COCO），提取 cat 类（COCO class 15）检测结果
- 生成 YOLO 格式的 `.txt` 标签文件（`class_id cx cy w h`，归一化坐标）
- 自动生成 `dataset.yaml` 配置文件

### 5. 训练模型

```bash
# 默认配置：YOLOv8s, 60 epoch, imgsz=480, batch=8（推荐）
python train.py

# 自定义配置
python train.py --epochs 100 --batch 4 --imgsz 640

# 轻量模型（更快，精度略低）
python train.py --model yolov8n.pt --batch 16

# 大型模型（需要更大显存）
python train.py --model yolov8m.pt --batch 2 --imgsz 480

# 恢复训练
python train.py --resume
```

训练完成后，最佳模型会自动复制到 `models/best.pt`。

### 6. 评估模型

```bash
# 基础评估（标准 NMS）
python test.py

# 推荐：启用多猫分离后处理
python test.py --soft-nms --distance-aware --refine --visualize 20

# 最高精度模式（含 TTA，速度较慢）
python test.py --soft-nms --distance-aware --refine --tta --visualize 20

# 同时测试自定义图片集
python test.py --soft-nms --distance-aware --refine --test-custom

# 自动调参 NMS 参数
python test.py --auto-tune --val-samples 50
```

### 7. 启动 Web 界面

```bash
# 方式一：通过 GUI.py（推荐，含 CBAM 注册）
python GUI.py

# 方式二：通过 web/app.py（直接启动 Flask 应用工厂）
python -m web.app

# 自定义端口和模型
python GUI.py --port 8080 --model models/best_20240101.pt
python GUI.py --debug
```

浏览器打开 `http://127.0.0.1:5000`。

---

## 核心算法详解

### 1. 距离感知 Soft-NMS

标准 NMS 的问题：当两只猫并排站立时，它们的检测框有较高 IoU 重叠，标准 NMS 会直接删除置信度较低的框，导致漏检。

Soft-NMS（高斯衰减）：不直接删除框，而是按 IoU 大小衰减其置信度：

$$\text{score}_i = \text{score}_i \times \exp\left(-\frac{\text{IoU}(M, b_i)^2}{\sigma}\right)$$

距离感知改进：引入归一化中心距离惩罚项，构建综合抑制分数：

$$\text{combined} = (1 - \alpha) \times \text{IoU} + \alpha \times (1 - d_{\text{center}})$$

- 两只猫并排站立 → IoU 中等，但**中心距离远** → combined 值低 → 抑制减弱 → **两个框都保留**
- 同一只猫的重复检测 → IoU 高，中心距离近 → combined 值高 → 正常抑制

```python
# 使用示例
from utils.nms import distance_aware_nms
kept_boxes, kept_scores, kept_idx = distance_aware_nms(
    boxes, scores, image_shape=(h, w),
    iou_threshold=0.45, distance_weight=0.3, sigma=0.5
)
```

### 2. 加权框融合（WBF）

TTA（Test-Time Augmentation）模式下，对同一张图片进行多次推理（原始 / 水平翻转 / 1.2× 缩放），得到多组预测框。WBF 不等同于 NMS —— 它不是选择得分最高的框，而是对所有聚类内的框按置信度加权平均：

$$\text{fused\_box} = \frac{\sum_i w_i \cdot \text{box}_i}{\sum_i w_i}, \quad w_i = \text{score}_i$$

这产生更精确的边界框，尤其对小型猫和被遮挡猫效果明显。

### 3. 宽框分割重检

```
检测框宽高比 > 2.5:1 → 可能两只猫并排被合并
    → 分割为左右半区（各带 10% 重叠余量）
    → 低阈值（conf=0.15）重新推理子区域
    → 将找到的新检测框合并回最终结果
```

实验表明该机制可找回约 8% 的漏检目标。

### 4. 自动调参

`utils/nms.py` 内置了网格搜索功能 `auto_tune_nms_params()`，在验证集上测试 `distance_weight` × `sigma` 的所有组合，选择 mAP@50 最高的参数。同时提供三组预设：

| 预设 | distance_weight | sigma | 适用场景 |
|------|----------------|-------|----------|
| conservative | 0.1 | 0.3 | 单猫为主、多猫稀少 |
| balanced | 0.3 | 0.5 | 通用多猫检测，室内外混合（默认） |
| aggressive | 0.5 | 0.7 | 密集多猫场景，流浪猫聚集 |

---

## 命令行参数

### train.py

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | str | `yolov8s.pt` | 基础模型（yolov8n/s/m/l） |
| `--epochs` | int | `60` | 训练轮数 |
| `--batch` | int | `8` | 批次大小（8GB 显存推荐 ≤8） |
| `--imgsz` | int | `480` | 训练图片尺寸 |
| `--lr` | float | `0.01` | 初始学习率 |
| `--device` | str | `None` | 设备选择（`cuda` / `cpu` / `0,1`） |
| `--workers` | int | `4` | DataLoader 线程数 |
| `--resume` | flag | `False` | 从断点恢复训练 |
| `--fraction` | float | `1.0` | 使用训练数据的比例 |
| `--amp` | flag | `False` | 混合精度训练（RTX 4060 不推荐） |
| `--multi-scale` | flag | `False` | 多尺度训练（增加显存占用） |

### test.py

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | str | `models/best.pt` | 模型权重路径 |
| `--data` | str | `dataset.yaml` | 数据集配置文件 |
| `--conf` | float | `0.25` | 置信度阈值 |
| `--iou` | float | `0.45` | NMS IoU 阈值 |
| `--soft-nms` | flag | `False` | 启用 Soft-NMS |
| `--distance-aware` | flag | `False` | 启用距离感知 NMS |
| `--nms-sigma` | float | `0.5` | Soft-NMS sigma（越小越宽松） |
| `--tta` | flag | `False` | 测试时增强（多尺度 + WBF） |
| `--refine` | flag | `False` | 重叠区域优化重检 |
| `--refine-conf` | float | `0.15` | 重检阶段置信度阈值 |
| `--visualize` | int | `10` | 可视化样本数 |
| `--test-custom` | flag | `False` | 同时测试 `test_dataset/` 自定义图片 |
| `--auto-tune` | flag | `False` | 自动调参 NMS 参数（distance_weight, sigma） |
| `--val-samples` | int | `50` | 自动调参使用的验证样本数 |
| `--device` | str | `None` | 设备选择 |
| `--output` | str | `training_results/test_results` | 结果输出目录 |

### GUI.py

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--port` | int | `5000` | Flask 服务端口 |
| `--host` | str | `0.0.0.0` | 服务监听地址 |
| `--model` | str | `models/best.pt` | 模型权重路径 |
| `--debug` | flag | `False` | Flask 调试模式 |

---

## Web GUI 使用指南

### v2 模块化架构

新版 Web 界面从原来的 1396 行单文件重构为模块化包：

| 模块 | 文件 | 职责 |
|------|------|------|
| 入口层 | `GUI.py` (~177 行) | CBAM 注册 + 命令行参数解析 + 委托到 `web/` 包 |
| 应用工厂 | `web/app.py` | Flask 创建、模型生命周期管理、独立启动入口 |
| 配置 | `web/config.py` | 集中管理路径、颜色、默认值 |
| 路由 | `web/routes.py` | HTTP 端点（/detect、/test_images、/model_info） |
| 检测 | `web/detection.py` | 推理流水线（TTA + Soft-NMS + Refine） |
| 绘图 | `web/drawing.py` | 检测框绘制、对比图保存 |
| 前端 | `web/static/gui.{css,js}` + `web/templates/index.html` | 样式和交互逻辑 |

**启动方式**：
- `python GUI.py` — 推荐，自动注册 CBAM 并启动
- `python -m web.app` — 直接启动 Flask 应用工厂

### 功能面板

1. 图片选择
   - 上传本地图片（拖拽或点击上传）
   - 从 `test_dataset/` 目录中选择预设测试图片

2. 检测参数调节
   - 置信度阈值（Confidence Threshold）：控制检测灵敏度
   - IoU 阈值：控制 NMS 抑制程度
   - Soft-NMS 开关：启用多猫分离
   - Distance-Aware NMS 开关：增强相邻猫分离
   - TTA 开关：测试时增强（较慢但更准）
   - Refinement 开关：重叠区域重检

3. 结果展示
   - 原始图片与检测结果并排对比
   - 每只猫用独特色彩标注，显示编号和置信度
   - `[R]` 标记表示由重检找回的检测
   - `[T]` 标记表示由 TTA 产生的检测
   - 小目标（< 5% 画面面积）红色高亮标识

4. 检测统计
   - 检测到的猫总数
   - 场景类型判断（无猫 / 单猫 / 多猫）
   - 小目标检测数量

5. 自动保存
   - 每次检测自动将对比图保存到 `Image/` 目录

---

## 数据集说明

### 数据来源

数据集包含约 12,500+ 张猫图片，涵盖以下场景：

- 室内家居（沙发、床、窗台）
- 室外环境（草地、街道、花园）
- 多猫互动（2–5 只猫同框）
- 小目标猫（远景、角落）
- 复杂遮挡（家具、植物、人物）

### 数据格式

```
YOLO 检测格式：
<class_id> <cx> <cy> <width> <height>
# 所有坐标均为归一化值 [0, 1]

示例标签文件内容：
0 0.453125 0.523438 0.234375 0.312500
0 0.687500 0.390625 0.187500 0.281250
# ↑ 两只猫的标注
```

### 自动标注流程

由于原始数据为分类格式（仅有图片，无边界框标注），项目使用预训练的 YOLOv8n（在 COCO 上训练）对每张图片进行推理，提取 cat 类检测结果作为伪标签：

```
原始图片（无标注）
    → YOLOv8n-COCO 推理（conf ≥ 0.35）
    → 过滤 cat 类（COCO class 15）
    → 生成 YOLO 格式 .txt 标签
```

---

## FAQ

### Q1: 训练时出现 CUDA Out of Memory 怎么办？

减小 batch size 或图片尺寸：

```bash
python train.py --batch 2 --imgsz 480
# 或使用更小的模型
python train.py --model yolov8n.pt --batch 4
```

### Q2: 如何提升多猫场景的检测效果？

启用完整的后处理流水线：

```bash
python test.py --soft-nms --distance-aware --refine --visualize 20
```

或在 GUI 中同时开启 Soft-NMS、Distance-Aware、Refinement 三个开关。

### Q3: 自动标注的标签不准确怎么办？

自动标注仅提供伪标签作为训练起点。建议对标注质量不满意的图片进行人工校正：直接修改对应的 `.txt` 标签文件，格式为 `0 cx cy w h`（归一化坐标）。LabelImg、Label Studio 等工具可辅助标注。

### Q4: 如何在 CPU 上运行？

```bash
python train.py --device cpu --batch 2 --epochs 5
python test.py --device cpu
python GUI.py
```

CPU 训练速度极慢，仅建议用于快速验证代码流程。

### Q5: best.pt 和 yolov8s.pt 有什么区别？

- `yolov8s.pt`：Ultralytics 官方在 COCO 数据集上预训练的权重（80 类通用目标检测）
- `best.pt`：本项目在猫数据集上微调训练得到的最佳模型（单类猫检测）

### Q6: 训练完成的模型在哪里？

`train.py` 运行完成后，最佳模型自动复制到 `models/best.pt`。同时 `training_results/cat_detect_v2_<timestamp>/` 中保留了完整训练输出（包含 epoch checkpoint）。

### Q7: 如何自动调参 NMS 参数？

使用 `--auto-tune` 模式，系统会在验证集上网格搜索最优的 `distance_weight` 和 `sigma` 组合：

```bash
python test.py --auto-tune --val-samples 50
```

输出会包含最优参数组合和推荐预设（conservative / balanced / aggressive）。

### Q8: CBAM 模块加载失败怎么办？

新版 `CBAMWrapper`（`utils/cbam.py` 和 `GUI.py`）提供了详细的诊断日志。如果看到 `CBAM not found` 警告，请升级 ultralytics：

```bash
pip install ultralytics>=8.0.0
```

### Q9: web/routes.py 报 cv2 未定义？

如果使用的是旧版本代码（`cv2` 和 `numpy` 仅导入在分支内部），请更新到最新版 — 修复已将导入移到文件顶部。

---

## 参考文献

| 方法 | 出处 |
|------|------|
| YOLOv8 | Jocher, G., Chaurasia, A., & Qiu, J. "Ultralytics YOLOv8." GitHub, 2023. |
| CBAM | Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. "CBAM: Convolutional Block Attention Module." *ECCV*, 2018. |
| Soft-NMS | Bodla, N., Singh, B., Chellappa, R., & Davis, L. S. "Soft-NMS — Improving Object Detection With One Line of Code." *ICCV*, 2017. |
| WBF | Solovyev, R., Wang, W., & Gabruseva, T. "Weighted Boxes Fusion: Ensembling boxes for object detection models." *arXiv:1910.13302*, 2020. |
| AdamW | Loshchilov, I., & Hutter, F. "Decoupled Weight Decay Regularization." *ICLR*, 2019. |
| Cosine Annealing | Loshchilov, I., & Hutter, F. "SGDR: Stochastic Gradient Descent with Warm Restarts." *ICLR*, 2017. |

---

## 许可

本项目仅供学习和研究使用。数据集中图片的权利归原始版权方所有。

---

## 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLOv8 框架
- 所有被引用的论文作者

---

<p align="center">
  <sub>Made with for Cat Detection Research</sub>
</p>
