# bird-roundness

Backend: FastAPI. Frontend: static HTML/CSS/JS. Detects birds in images (YOLOv8-seg), extracts body core via distance transform, fits an ellipse, and returns a roundness score (short axis / long axis).

**Python**: The code uses type syntax that requires **Python 3.10+** (`X | None`, `list[...]`, `dict[...]`). The versions in `requirements.txt` are minimums and are compatible with 3.10–3.13. On **Python 3.14**, the code runs as-is, but `opencv-python` may not yet provide prebuilt wheels; if `pip install` fails, use Python 3.12 or 3.13, or build OpenCV from source.

---

### 项目简介（中文）

观鸟者常偏爱圆润可爱的小鸟。bird-roundness 用于检测上传照片中鸟类身体的圆度，判断其轮廓是否接近球形；支持通过网页界面操作与批量上传多张图片。

**技术栈**：后端 FastAPI（Python），前端静态 HTML/CSS/JavaScript。核心依赖 **OpenCV**（距离变换、轮廓与椭圆拟合）与 **Ultralytics YOLOv8** 实例分割（yolov8n-seg），用于从图像中分割出鸟类并提取躯干区域。

---

### プロジェクト概要（日本語）

バーダーは丸く愛らしい小鳥を好むことが多い。bird-roundness はアップロードした写真に写った鳥の体の円度を検出し、輪郭が球に近いかを判定する。Web の GUI で操作でき、複数画像の一括アップロードに対応する。

**技術スタック**：バックエンドは FastAPI（Python）、フロントは静的 HTML/CSS/JavaScript。コアライブラリは **OpenCV**（距離変換・輪郭・楕円フィッティング）と **Ultralytics YOLOv8** インスタンスセグメンテーション（yolov8n-seg）。YOLO で鳥領域を分割し、OpenCV で胴体領域を抽出する。

---

### Project overview (English)

Birders often enjoy round, plump-looking birds. bird-roundness detects how round the bird’s body is in uploaded photos—i.e. whether its outline is close to a ball—and supports a web GUI and batch upload of multiple images.

**Tech stack**: Backend FastAPI (Python), frontend static HTML/CSS/JavaScript. Core libraries: **OpenCV** (distance transform, contours, ellipse fitting) and **Ultralytics YOLOv8** instance segmentation (yolov8n-seg) to segment birds and extract the body region.

---

## 中文

### 使用方法

1. 启动后端：在项目根目录执行 `python -m uvicorn main:app --reload`，默认地址为 `http://127.0.0.1:8000`。
2. 打开前端：用浏览器打开项目根目录下的 `index.html`（可直接双击，或通过任意静态文件服务器访问）。
3. 上传：在页面中点击或拖拽选择多张图片，点击「开始检测」。
4. 结果：页面会展示每张图处理后的图像（带拟合椭圆）和蓬松度（圆度指数，保留两位小数百分比）。

接口说明：`POST /api/upload` 接收 `multipart/form-data`，字段名为 `files`，返回 JSON 数组，每项包含 `filename`、`image_base64`、`roundness`。

### 部署

- **依赖**：需 **Python 3.10+**（代码中使用了 `X | None`、`list[...]` 等类型语法）。执行 `pip install -r requirements.txt`。若使用 **Python 3.14**，`opencv-python` 可能尚无预编译 wheel，安装失败时可改用 3.12/3.13 或自行编译 OpenCV。首次运行会自动下载 YOLOv8 分割权重 `yolov8n-seg.pt`。
- **后端**：生产环境可用 `uvicorn main:app --host 0.0.0.0 --port 8000`；若用反向代理（如 Nginx），需配置静态资源或单独托管前端。
- **前端**：将 `index.html`、`styles.css`、`app.js` 放在同一目录，通过 Web 服务器提供；若后端与前端不同域，需保证后端 CORS 允许该域（当前为允许所有来源）。

---

## 日本語

### 使い方

1. バックエンド起動：プロジェクトルートで `python -m uvicorn main:app --reload` を実行。既定では `http://127.0.0.1:8000`。
2. フロントを開く：ルートの `index.html` をブラウザで開く（ダブルクリック、または静的ファイルサーバーで配信）。
3. アップロード：画面でクリックまたはドラッグで画像を複数選択し、「开始检测」をクリック。
4. 結果：各画像の処理結果（楕円付き）と蓬松度（円度、小数点2桁の百分率）が表示される。

API：`POST /api/upload` は `multipart/form-data`、フィールド名 `files`。応答は JSON 配列。各要素は `filename`、`image_base64`、`roundness` を含む。

### デプロイ

- **依存**：**Python 3.10 以上**必須（コードで `X | None` 等の型構文を使用）。`pip install -r requirements.txt`。**Python 3.14** では `opencv-python` の wheel が未対応のことがあり、失敗時は 3.12/3.13 を利用するか OpenCV をソースからビルド。初回実行時に YOLOv8 セグメンテーション重み `yolov8n-seg.pt` を自動取得。
- **バックエンド**：本番は `uvicorn main:app --host 0.0.0.0 --port 8000` 等。リバースプロキシ（Nginx 等）を使う場合は静的配信またはフロントの別ホスト設定が必要。
- **フロント**：`index.html` / `styles.css` / `app.js` を同一ディレクトリに置き Web サーバーで配信。バックエンドと別オリジンの場合は CORS で許可する（現状は全オリジン許可）。

---

## English

### Usage

1. Start the backend: from the project root run `python -m uvicorn main:app --reload`. Default base URL is `http://127.0.0.1:8000`.
2. Open the frontend: open `index.html` in the project root in a browser (e.g. double‑click or serve via any static file server).
3. Upload: select one or more images by click or drag‑and‑drop, then click the “开始检测” button.
4. Results: the page shows the processed image (with fitted ellipse) and the roundness index (percentage to two decimal places) for each file.

API: `POST /api/upload` accepts `multipart/form-data` with field name `files`. Response is a JSON array; each item has `filename`, `image_base64`, and `roundness`.

### Deployment

- **Dependencies**: Python 3.10+ required (code uses `X | None`, `list[...]`, `dict[...]`). Run `pip install -r requirements.txt`. On Python 3.14, `opencv-python` may lack prebuilt wheels; if install fails, use 3.12/3.13 or build OpenCV from source. The first run downloads the YOLOv8 segmentation weights `yolov8n-seg.pt`.
- **Backend**: For production, e.g. `uvicorn main:app --host 0.0.0.0 --port 8000`. If using a reverse proxy (e.g. Nginx), configure static serving or host the frontend separately.
- **Frontend**: Place `index.html`, `styles.css`, and `app.js` in the same directory and serve them with a web server. If the frontend is on a different origin, ensure the backend CORS settings allow it (current config allows all origins).
