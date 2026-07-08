# OrangeTreeSeg

脐橙树冠投影面积检测项目，包含原始算法和 FastAPI 后端服务。

## 分支说明

- `master` — 主分支，包含原始算法 (`domain/`) 和完整后端服务 (`cv-orange/`)
- `cv-orange` — 纯后端分支，仅包含 FastAPI 服务代码

## 目录结构

```
OrangeTreeSeg/
├── cv-orange/                     # FastAPI 后端服务
│   ├── app/                       # 应用代码
│   ├── domain/                    # 核心算法
│   ├── requirements.txt           # Python 依赖
│   └── README.md                  # 服务部署文档
├── domain/                        # 原始算法（与 cv-orange/domain 同步）
│   ├── segment_sam_obb.py         # YOLO OBB + SAM 分割
│   └── verify_segmentation_multi.py
├── models/                        # 模型文件（需自行准备，不上传）
└── README.md
```

## 快速开始

### 主分支（master）

```bash
# 安装依赖
pip install -r cv-orange/requirements.txt

# 配置模型路径
cp cv-orange/.env.example cv-orange/.env
# 编辑 cv-orange/.env 设置模型路径

# 启动服务
cd cv-orange
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### cv-orange 分支

```bash
git checkout cv-orange
pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API 接口

- `GET /api/v1/health` — 健康检查
- `POST /api/v1/detect/tree` — 提交图片链接，同步返回识别结果

详细接口文档见 `cv-orange/README.md`。

## 模型文件

需自行准备，放入 `models/` 目录：
- `models/best.pt` — YOLO OBB 树冠检测模型
- `models/sam_vit_h_4b8939.pth` — SAM 分割模型

## License

Private