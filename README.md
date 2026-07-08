# OrangeTreeSeg

脐橙树冠投影面积检测项目。

## 项目结构

```
OrangeTreeSeg/
├── cv-orange/                     # FastAPI 后端服务（给业务方调用）
│   ├── app/                       # FastAPI 应用代码
│   ├── domain/                    # 核心算法（YOLO OBB + SAM）
│   ├── requirements.txt           # Python 依赖
│   └── README.md                  # 服务部署文档
├── app/                           # 前端可视化页面 + 旧版后端
│   ├── static/index.html          # 可视化预览页面
│   ├── api/                       # 旧版异步接口（已废弃）
│   └── ...
├── domain/                        # 原始算法文件（与 cv-orange/domain 同步）
│   ├── segment_sam_obb.py         # YOLO OBB 检测 + SAM 分割
│   └── verify_segmentation_multi.py
├── models/                        # 模型文件（需自行准备，不上传）
└── README.md
```

## 组件说明

### 1. cv-orange（后端服务）

**用途**：给业务方提供树冠识别 API 接口。

**特点**：
- 纯后端，无前端页面
- 同步返回结果（输入图片链接 → 直接返回结构化数据）
- 接口：`POST /api/v1/detect/tree`
- 详情见 [cv-orange/README.md](cv-orange/README.md)

**启动方式**：
```bash
cd cv-orange
pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. 前端可视化页面

**用途**：本地开发调试用，可视化查看识别结果。

**特点**：
- 位于 `app/static/index.html`
- 可批量上传图片或输入链接
- 显示全景标注图、树冠数据表格
- 支持导出压缩包

**启动方式**：
```bash
pip install -r cv-orange/requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
然后访问 http://localhost:8000 查看可视化页面。

### 3. domain（核心算法）

**用途**：树冠检测和分割的核心逻辑。

**文件说明**：
- `segment_sam_obb.py` — YOLO OBB 检测树冠 + SAM 精细分割
- `verify_segmentation_multi.py` — 多对象分割可视化

**禁止修改**，只允许调用使用。

## API 接口

### 同步接口（推荐，业务方使用）

**POST /api/v1/detect/tree**

请求：
```json
{
  "urls": ["https://example.com/image.jpg"]
}
```

响应：
```json
{
  "results": [{
    "image_id": "xxx.jpg",
    "width": 5472,
    "height": 3648,
    "objects": [{
      "id": 1,
      "class_name": "tree_crown",
      "confidence": 0.93,
      "obb": [[x,y],...],
      "polygon": [[x,y],...],
      "mask_area": 12345
    }]
  }]
}
```

### 健康检查

**GET /api/v1/health**

返回：`{"status": "ok", "version": "0.1.0"}`

## 模型文件

需自行准备，放入 `models/` 目录：
- `models/best.pt` — YOLO OBB 树冠检测模型
- `models/sam_vit_h_4b8939.pth` — SAM 分割模型

## 技术栈

- **后端**：FastAPI + Uvicorn
- **模型**：YOLO OBB（目标检测）+ SAM（图像分割）
- **图像处理**：OpenCV + NumPy
- **数据验证**：Pydantic

## License

Private