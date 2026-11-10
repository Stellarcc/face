# 人脸识别系统 · 桌面端代码

> 项目总览（选型理由、架构、关键技术点、双端协同）见上级目录的 **[README.md](../README.md)**。
> 本文件只讲「这个目录里的东西怎么跑、有哪些实现约定」。

基于 **OpenCV YuNet + SFace** 的人脸检测与识别系统，纯 CPU 运行，无 torch / 无 onnxruntime。

> **当前进度**：M0 环境 ✅ · M1 设备体检 ✅ · M2 人脸检测 ✅ · M3 录入 ✅
> M4 识别打卡 ✅ · M5 阈值标定 ✅ · 双端协同（v3.0）✅
> 回归：`python tools/run_all_tests.py` → 17 个脚本 / 1123 项断言全绿

---

## 快速开始

```bash
# 1. 激活虚拟环境
cd face_qt
.venv\Scripts\activate

# 2. 自检（模型 + 环境 + 数据库）
python tools/verify_env.py

# 3. 设备体检（M1）
python device_check.py

# 4. 主程序（三页签：检测 / 录入 / 识别打卡）
python app.py
```

## 与 Web 管理端协同（v3.0）

本项目是**双端系统**的桌面侧。同一个人、同一份名单，两端各管一半：

| | Web 管理端（FastAPI + Vue） | 桌面识别引擎（本仓库） |
|---|---|---|
| 谁在用 | 辅导员 / 教务，在办公室 | 机房门口，现场打卡 |
| 管什么 | 学生 CRUD、人脸录入、公告 | 离线识别、质量门控、活体、打卡 |
| 人脸引擎 | insightface buffalo_l（512 维，精度优先） | OpenCV YuNet + SFace（128 维，零框架、纯 CPU） |
| 存哪 | `students` / `faces` + Milvus | `person` / `face_feature` / `attendance` |

**两端的脸库不共享，这是有意的**：512 维要 onnxruntime + 200MB 模型，适合放在有网的服务器；
128 维模型共 37MB、零依赖，才能塞进一台没有显卡的机房电脑。两套引擎各自解决自己的场景，
但**「有哪些学生」和「谁打了卡」必须说同一套话**，否则 Web 端刚录的转学生，桌面端还得人工再录一遍。

所以有两条桥：

```bash
# ① 名单：Web → 桌面（只读打开 Web 库，改不动对方数据）
python tools/sync_from_web.py                  # 预览
python tools/sync_from_web.py --yes            # 只加新人
python tools/sync_from_web.py --yes --update   # 已存在的刷新班级/专业/电话

# ② 考勤：桌面 → Web（导出标准 JSON，含相似度与门控诊断）
python tools/export_attendance.py                          # 全部
python tools/export_attendance.py --session 2026-11-10-AM  # 某个时段
python tools/export_attendance.py --format csv --out a.csv
```

**连接键是学号**，其余字段随行附送。三条硬约束（都有测试守着）：

| 不做 | 为什么 |
|---|---|
| 不覆盖 `face_status` | 本地「录没录脸」是当场采出来的事实；Web 端那个 0/1 是它自己的冗余标记，语义不等价 |
| 不同步删除 | Web 端删了学生，本地可能已有他的脸和打卡记录，静默删除等于毁数据 |
| 不覆盖 `dept`（院系） | Web 端没有院系字段，拿专业去覆盖是错的 |

另外，`--update` 采用 **None = 不改** 而非「清空」：Web 端若是老版本的库，
`students` 表可能压根没有 `gender` / `phone` 列，一次同步就会把本地攒了半年的联系方式抹干净。
这个坑有专门的回归用例（`tools/test_bridge.py` 第 5 组）。

## 目录结构

```
face/
├── face_qt/                      # 桌面端
│   ├── app.py                    # 主程序（三页签：检测/录入/识别）
│   ├── device_check.py           # M1 设备体检（独立入口）
│   ├── camera_device.py          # 后端选择 + 分辨率探测 + 坏帧防护
│   ├── face_metrics.py           # 质量指标（清晰度/亮度/对比度/色温）
│   ├── report.py                 # 采样累积 + 分位数 + 准入判据 + 报告
│   ├── capture.py                # 采集线程 + 打开设备线程
│   ├── image_utils.py            # BGR ↔ QImage ↔ QPixmap
│   ├── loading.py                # 加载遮罩
│   ├── core/
│   │   ├── config.py             # ★ 所有阈值集中于此
│   │   ├── detector.py           # YuNet 封装
│   │   ├── recognizer.py         # SFace 特征提取
│   │   ├── matcher.py            # 1:N 匹配（先按人聚合再排序）
│   │   ├── liveness.py           # 配合式活体（转头 / 张嘴 + 反照片加固）
│   │   └── quality_gate.py       # 质量门控 G0~G5
│   ├── repository/               # 只做 SQL
│   │   ├── db.py                 # 连接 + PRAGMA + 事务
│   │   ├── person_repo.py        # person 表
│   │   ├── feature_repo.py       # face_feature 表（128 维向量）
│   │   ├── photo_repo.py         # face_photo 表（相对路径）
│   │   └── attendance_repo.py    # attendance 表
│   ├── service/                  # 业务规则
│   │   ├── enroll_service.py     # 录入（姿态配额 + 门控 + 去重）
│   │   ├── attend_service.py     # 识别打卡（时段去重 + 诊断落库）
│   │   ├── person_admin_service.py  # 名单管理 / Excel 导入
│   │   ├── roster_service.py     # 名单视图
│   │   └── bridge_service.py     # ★ 双端桥：名单同步 + 考勤导出
│   ├── models/                   # YuNet + SFace onnx
│   ├── tools/
│   │   ├── schema.sql            # 建表 SQL
│   │   ├── init_db.py            # 建库
│   │   ├── download_models.py    # 下模型（多源回退）
│   │   ├── verify_env.py         # M0 自检
│   │   ├── migrate_add_pose.py   # v2.4：face_feature 补 pose
│   │   ├── migrate_add_bridge_fields.py  # v3.0：person 补双端字段
│   │   ├── sync_from_web.py      # ★ 名单：Web → 桌面
│   │   ├── export_attendance.py  # ★ 考勤：桌面 → Web
│   │   ├── calibrate_threshold.py  # 阈值标定（leave-one-out 1:N）
│   │   ├── profile_pipeline.py   # 自建 profiler（90ms → 36ms 那次）
│   │   ├── run_all_tests.py      # 全量回归入口
│   │   └── test_*.py             # 17 个自检脚本
│   └── output/                   # 体检报告导出
└── face_data/                    # 共享数据（QT 与 Web 共用）
    ├── attendance.db
    ├── exports/                  # 考勤导出文件
    └── photos/{student_no}/      # 按学号分目录，raw + aligned 成对
```

## 依赖

| 包 | 版本要求 | 说明 |
|---|---|---|
| opencv-python | **4.11.0.86**（勿用 5.x） | 5.0.0 的 ONNX 解析器读不了 2023mar 模型 |
| numpy | ≥ 1.24 | |
| PyQt6 | ≥ 6.5 | |

安装：
```bash
pip install "opencv-python==4.11.0.86" numpy PyQt6 -i https://pypi.org/simple
```

## 已实现的验收项

| 里程碑 | 内容 | 回归 |
|---|---|---|
| M0 | 环境 / 模型 / 建库 | `verify_env.py` |
| M1 | 设备体检（分辨率、坏帧、曝光） | `test_m1.py` 52 项 |
| M2 | 人脸检测（YuNet 封装 + 绘制） | `test_m2.py` 32 项 |
| M3 | 录入（质量门控 + 姿态配额 + 去重） | `test_m3_*.py` 195 项 |
| M4 | 识别打卡（1:N 聚合匹配 + 时段去重 + 诊断落库） | `test_m4_*.py` 156 项 |
| M5 | 阈值标定（leave-one-out，P10 推导） | `calibrate_threshold.py` |
| UI | 三页签交互逻辑 | `test_gui.py` 73 项 · `test_ui_logic.py` 262 项 |
| 活体 | 配合式活体 + 反照片加固 | `test_liveness.py` 90 项 |
| 名单 | Excel/CSV 导入、学生管理 | `test_roster.py` + `test_person_admin.py` 146 项 |
| **双端** | **名单同步 + 考勤导出** | **`test_bridge.py` 44 项** |

合计 **17 个脚本 / 1123 项断言**，`python tools/run_all_tests.py` 一次跑完。

## 关键实现约定

| 约定 | 原因 |
|---|---|
| 摄像头参数**作构造参数**传入 | 打开后再 `set()` 会被 MSMF 静默忽略，且可能锁死驱动 |
| 优先 **CAP_DSHOW** | 默认后端慢 20 倍且吞设置 |
| 高分辨率必须配 **MJPG** | YUYV 未压缩带宽不足会被降级 |
| 分辨率**读回验证** | 驱动可能静默降级 |
| 清晰度**归一化到 112×112** | 拉普拉斯方差随尺寸变化（5.4 倍 → 1.28 倍） |
| 亮度检查**排在清晰度之前** | 低光是清晰度低的上游原因 |
| `setInputSize` 在 `detect()` **内部**调 | 不给外部忘记的机会 |
| 耗时任务放**工作线程** | >200 ms 在 UI 线程会触发「未响应」 |
| 遮罩用 **paintEvent** 自绘 | QWidget 子类的样式表 background 默认不绘制 |
| 阈值全部集中在 **config.py** | 调参只改一个文件 |

## 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| `Can't read ONNX file` | OpenCV 5.x 解析器不兼容 | `pip install "opencv-python==4.11.0.86"` |
| 分辨率只有 640×480 | 默认后端 MSMF 吞了设置 | 代码已用 CAP_DSHOW + 构造参数 |
| 打开摄像头要十几秒 | 后端选择不当 | 已用 `open_best()`，约 0.8 秒 |
| 打开时窗口「未响应」 | 耗时任务在 UI 线程 | 已改用 `OpenDeviceThread` |
| 画面花屏 | numpy 被 GC 后 QImage 变野指针 | 转换时 `.copy()` |
| 摄像头打不开 | 被微信/钉钉占用 | 关掉它们再试 |

## 文档

设计依据在项目上级目录：
- `人脸识别系统_设计方案.md` —— 系统「应该是什么」
- `人脸识别系统_实施方案.md` —— 写哪几块代码、怎么验收
- `人脸识别系统_问题记录.md` —— 每个坑的「现象 → 原思路错在哪 → 为什么改后对」
- `双端协同_v3.0_设计说明.md` —— **为什么两张脸库不合并，只打通名单与考勤**
