# bird-roundness

在照片中分割鸟类并测量身体核心的投影圆度。支持网页批量上传，后端为 FastAPI，前端为静态 HTML、CSS 和 JavaScript。

## 中文

### 使用方法

1. 在项目根目录执行 `python -m pip install -r requirements.txt`。本机评估使用 Python 3.12。
2. 执行 `python -m uvicorn main:app --reload`，默认地址为 `http://127.0.0.1:8000`。
3. 在浏览器打开 `index.html`，点击或拖拽选择图片，再点击「开始检测」。
4. 有效结果显示矩法圆度、AMS 对照轴比、两法差和三次极差。绿色椭圆表示中位读数对应的矩法等效椭圆。多只候选鸟得分接近或任一次原始掩膜紧实度偏低时，页面会显示相应警告。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `BIRD_MODEL` | `yolo26s-seg.pt` | Ultralytics 实例分割权重的名称或本地路径。首次使用默认权重会自动下载。可指定仓库内的 `yolov8n-seg.pt`，仍使用新测量管线。 |
| `BIRD_CORE_FRACTION` | `0.5` | 开运算比例系数 `f`，有效范围 `0 < f ≤ 1`。 |
| `BIRD_CORS_ORIGINS` | `null,http://127.0.0.1:8000,http://localhost:8000` | 允许跨域调用 API 的来源（逗号分隔）。默认覆盖从磁盘打开 `index.html`（来源 `null`）与本机页面；把静态页托管到别处时在此填其来源。 |

例如，使用仓库内的旧模型权重启动服务：

```sh
BIRD_MODEL=yolov8n-seg.pt python -m uvicorn main:app
```

部署时可独立托管 `index.html`、`app.js` 和 `styles.css`，并在 `app.js` 中使用部署后的 API 地址。

### 圆度定义与测量流程

本项目测量**躯干核心的圆度**，即身体核心掩膜的二阶中心矩等效椭圆的短轴除以长轴，定义与 `regionprops` 的短轴长除以长轴长一致。开运算剥离细长的喙、尾羽等部位，因此躯干核心轴比可以与整鸟轴比明显不同。开运算按局部厚度筛选，较宽的头部和翅膀可能部分保留。接近 1 表示照片里的躯干投影接近圆形。姿态和拍摄视角会改变投影轴比，结果只能在姿态和视角相近时比较。

1. 默认用 YOLO26s-seg，以原图 640、原图 960、水平翻转 640 推理三次。`retina_masks=True` 让掩膜直接对应源图尺寸。掩膜尺寸不符时，该图片立即返回错误。
2. 每次只考虑置信度至少 0.5 的 `bird`。候选分数为 `置信度 × sqrt(掩膜面积比例) + 0.10 × 居中度`，居中度由掩膜质心到图像中心的归一化距离得到。记录首名相对次名的得分领先比例，三次取最小可用值，低于 10% 时标注 `ambiguous`。
3. 取掩膜前景距离变换的第 99.5 百分位作为 `Dmax`，以半径约为 `f × Dmax` 的圆盘做形态学开运算。对核心直接计算矩法等效椭圆和 `fitEllipseAMS` 对照轴比。
4. 三次都有效且在还原翻转后仍选中同一鸟区域时，取矩法轴比中位数。AMS 和两法差来自中位读数对应的掩膜。以三次矩法读数的极差表示不确定度。

紧实度（solidity）为前景面积除以凸包面积。开运算后的躯干核心应接近凸形，0.75 的门槛允许自然凹口和分割噪声合计最多占凸包面积的四分之一。长喙和展开的尾羽会拉大整鸟掩膜的凸包，所以任一次原始掩膜紧实度低于 0.60 时，有效结果仅附加警告。

原始掩膜贴边、面积比例超出 0.5%–90%、核心紧实度低于 0.75、核心分裂或保留面积不足原掩膜的 25%、两法轴比差超过 0.05、三次极差超过 0.05，均会显示「无法可靠测量」和原因。鸟类置信度不足、核心无法拟合或多次选中的掩膜与首个有效掩膜的 IoU 小于 0.50，也会拒绝测量。掩膜受遮挡或飞行时翅膀张开时，拒绝较常见。

### API

`POST /api/upload` 接收多个 `multipart/form-data` 文件，字段名为 `files`，返回 JSON 数组。单次最多 20 张、单张不超过 20 MiB、总大小不超过 100 MiB，超限返回 HTTP 413（限额见 `controller/upload_limits.py`）。保留 `filename`、`image_base64`（PNG）和 `roundness`。结果还包含 `ams_roundness`、`method_difference`、`uncertainty`、`instance_score_margin`、`ambiguous`、`rejection_reason` 和 `warnings`。有效结果的 `warnings` 数组可包含 `low_raw_solidity`。拒绝时各测量值为 `null`，`error` 提供可读原因，核心紧实度不足时原因代码为 `low_core_solidity`。只有一只合格候选时，得分领先比例为 `null`。

### 评估

在项目根目录运行 `python eval/run_eval.py`。脚本自动下载并校验评估照片，生成 [新旧管线对比结果](eval/RESULTS.md)。

复现报告中的历史基线时，另外创建一个 Python 3.12 虚拟环境，为其安装 `ultralytics==8.3.161`、`numpy==1.26.4`、`opencv-python==4.11.0.86`、`torch==2.7.1` 和 `torchvision==0.22.1`，然后从新管线的环境执行：

```sh
python eval/run_eval.py --legacy-python /path/to/legacy-venv/bin/python
```

## 日本語

写真から鳥の胴体領域を抽出し、二次中心モーメントによる等価楕円の短軸と長軸の比を求める。細長いくちばしや尾羽を取り除いた胴体を測るため、鳥全体を測った軸比とは異なる場合がある。姿勢や撮影角度が変わると投影の軸比も変わるため、同程度の姿勢と角度で撮影した写真を比較する。

プロジェクトルートで `python -m pip install -r requirements.txt`、`python -m uvicorn main:app --reload` の順に実行する。ブラウザーで `index.html` を開き、画像を選択して「开始检测」をクリックする。既定の重みは `yolo26s-seg.pt`。切れたマスクや推論ごとのばらつきなどで信頼性が不足する場合は、画面に理由が表示され、円度の数値は返らない。

## English

Roundness is the minor-to-major axis ratio of the ellipse that shares the body-core mask’s second central moments. Opening removes thin features such as the bill and tail feathers, so the body-core ratio can differ substantially from a whole-bird ratio. Pose and camera angle change the projected ratio, so compare photos taken in similar poses and from similar viewpoints.

From the project root, run `python -m pip install -r requirements.txt` and `python -m uvicorn main:app --reload`. Open `index.html` in a browser, select images and click “开始检测”. The default weights are `yolo26s-seg.pt`. Results display the moments-based ratio, an AMS fit for comparison, and the range across three predictions. If a quality check fails, the result gives a reason and leaves the measurement fields empty.
