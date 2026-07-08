# cv-orange

脐橙树冠投影面积检测 FastAPI 后端服务，基于 YOLO OBB + SAM 分割模型，同步返回识别结果。

## 环境要求

- Python 3.10+
- 模型权重文件（需自行准备）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，确保模型路径正确：

```
YOLO_MODEL_PATH=/path/to/models/best.pt
SAM_CHECKPOINT_PATH=/path/to/models/sam_vit_h_4b8939.pth
```

### 3. 放置模型文件

```bash
mkdir -p models
# 将 best.pt 和 sam_vit_h_4b8939.pth 放入 models/ 目录
```

### 4. 启动服务

```bash
# 开发模式（自动重载）
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 生产模式
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# 后台运行（Linux）
nohup python3.10 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 > nohup.out 2>&1 &
```

启动后访问 http://localhost:8000/docs 查看 Swagger 在线 API 文档。

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/v1/health` | 健康检查 |
| `POST` | `/api/v1/detect/tree` | 提交图片链接，同步返回识别结果 |

### POST /api/v1/detect/tree

**请求体**：

```json
{
  "urls": [
    "https://example.com/image1.jpg",
    "https://example.com/image2.jpg"
  ]
}
```

**响应示例**：

```json
{
  "results": [
    {
      "image_id": "tmp1ey566v6.jpg",
      "width": 5472,
      "height": 3648,
      "objects": [
        {
          "id": 1,
          "class_name": "tree_crown",
          "confidence": 0.93,
          "obb": [[120, 85], [180, 92], [175, 130], [115, 123]],
          "polygon": [[120, 80], [135, 75], [180, 90], [195, 130], [170, 165], [130, 160], [115, 120], [120, 80]],
          "mask_area": 12345
        }
      ],
      "error": null
    }
  ]
}
```

### 响应字段说明

**单图层级（results 内单个元素）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `image_id` | string | 图片临时唯一标识 ID |
| `width` | int | 原图原始像素宽度 |
| `height` | int | 原图原始像素高度 |
| `objects` | array | 检测分割出的树冠目标数组 |
| `error` | string/null | 错误信息，无错误时为 `null` |

**单棵树冠层级（objects 内单个元素）**

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | int | 树冠编号，从 1 开始递增 |
| `class_name` | string | 目标类别名称（固定为 `tree_crown`） |
| `confidence` | float | 置信度（0~1，越接近 1 越准确） |
| `obb` | array | 旋转包围盒，4 个顶点坐标 `[[x,y],...]` |
| `polygon` | array | 树冠分割轮廓多边形，连续像素坐标点数组，首尾闭合 |
| `mask_area` | int | 树冠分割区域像素总面积 |

### 坐标基准说明

polygon 和 obb 坐标基于缩放后的小图（最长边 1024px），前端需根据 `width/height` 按比例还原到原图：

```javascript
const scaleX = displayW / apiW;
const scaleY = displayH / apiH;
point[0] *= scaleX;
point[1] *= scaleY;
```

## 异常处理

| 场景 | 返回 |
|------|------|
| 图片链接无法访问 | `error: "图片下载失败"` |
| 图片内无树冠 | `objects: []`，`error: null` |
| 服务内部错误 | HTTP 500 |

## 架构设计

接口采用**清晰的分层架构**，职责分明，不存在杂糅：

```
请求 → API 层 (endpoints/) → 服务层 (services/) → 算法层 (domain/) → 返回结果
```

### 分层说明

| 层级 | 文件 | 职责 |
|------|------|------|
| **API 层** | `endpoints/detection.py` | 接收请求、参数校验、组装 Pydantic 响应 |
| **服务层** | `services/detection.py` | 下载图片、模型懒加载与缓存、调度检测 |
| **算法层** | `domain/segment_sam_obb.py` | YOLO OBB 检测 + SAM 精细分割，返回结构化数据 |

每层只依赖下一层，不跨层调用，便于维护和测试。

### 设计优点

1. **模型懒加载与缓存** — 首次请求时加载 YOLO + SAM 模型，后续请求复用，避免重复加载耗时

2. **结构化数据返回** — 返回完整的树冠信息：OBB 包围盒（4 顶点）、多边形轮廓（首尾闭合）、像素面积

3. **错误隔离** — 每张图片独立处理，单张失败不影响其他图片，错误信息记录在 `error` 字段

4. **配置灵活** — 使用 `pydantic-settings`，支持 `.env` 文件和环境变量，自动类型转换和校验

5. **批量处理** — 一次请求可提交多张图片链接，服务端依次下载并检测

6. **Pydantic 数据模型** — 自动参数校验、类型转换、Swagger 文档生成

## 配置说明

通过 `.env` 文件配置：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` | 0.0.0.0 | 监听地址 |
| `PORT` | 8000 | 监听端口 |
| `YOLO_MODEL_PATH` | models/best.pt | YOLO 模型路径 |
| `SAM_CHECKPOINT_PATH` | models/sam_vit_h_4b8939.pth | SAM 模型路径 |
| `DEFAULT_CONF` | 0.5 | 默认置信度阈值 |
| `DEFAULT_IOU` | 0.5 | 默认 IOU 阈值 |
| `MAX_IMAGE_SIDE` | 1024 | 图片最大边长 |
| `CORS_ORIGINS` | ["*"] | 跨域白名单 |

## 目录结构

```
cv-orange/
├── app/                          # FastAPI 应用
│   ├── main.py                   # 应用入口
│   ├── api/v1/
│   │   ├── router.py             # 路由汇总
│   │   └── endpoints/
│   │       ├── detection.py      # 核心识别接口
│   │       └── health.py         # 健康检查
│   ├── core/
│   │   └── config.py             # 全局配置
│   ├── schemas/
│   │   └── detection.py          # 请求/响应模型
│   └── services/
│       └── detection.py          # 业务逻辑
├── domain/                       # 核心算法（禁止修改）
│   ├── segment_sam_obb.py        # YOLO OBB + SAM 分割
│   └── verify_segmentation_multi.py
├── models/                       # 模型文件（需自行放置）
│   ├── best.pt
│   └── sam_vit_h_4b8939.pth
├── .env.example                  # 环境变量模板
├── requirements.txt              # Python 依赖
└── README.md
```

## 服务器部署步骤

### CentOS 7

```bash
# 1. 安装依赖
yum install -y gcc openssl-devel bzip2-devel libffi-devel zlib-devel

# 2. 安装 Python 3.10（如果未安装）
# 已有的话跳过

# 3. 创建项目目录
mkdir -p /opt/cv-orange

# 4. 上传代码和模型
# 使用 scp 或 git 将项目文件上传到 /opt/cv-orange/

# 5. 安装 Python 依赖
cd /opt/cv-orange
python3.10 -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 6. 配置 .env
cp .env.example .env
# 编辑 .env 设置模型路径

# 7. 后台启动
nohup python3.10 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 > nohup.out 2>&1 &

# 8. 查看日志
tail -f nohup.out

# 9. 停止服务
ps aux | grep uvicorn
kill -9 <进程ID>
```

## 模型文件说明

- `models/best.pt` — YOLO OBB 树冠检测模型
- `models/sam_vit_h_4b8939.pth` — SAM 分割模型（vit_h 版本）

模型文件需自行准备，放入 `models/` 目录。