# 前端 v1：循证复核台（Frontend review station）

**状态**：T10 完成，静态前端 v1  
**日期**：2026-12-08  
**范围**：`web/`、本文件。不修改 `src/`，不引入 npm / CDN / 外部字体或图标库。  
**数据**：`outputs/demo/demo_synthetic/case.json`（normal）与 `outputs/demo_abnormal/demo_synthetic/case.json`（abnormal）的完整结构快照。

---

## 1. 启动与文件

```powershell
python web/serve.py              # http://127.0.0.1:8080/
python web/serve.py --port 8081  # 可选端口
```

| 文件 | 作用 |
|---|---|
| `web/index.html` | 页面骨架；内联 SVG 解剖定位板；无外部资源 |
| `web/styles.css` | 设计 token、三栏布局、响应式、`@media print` |
| `web/app.js` | fetch `data/cases.json`、渲染、证据追溯、键盘、导出/打印 |
| `web/data/cases.json` | 两个 CaseResult 的完整快照（`cases[].case` 原样保留） |
| `web/screenshots/` | 解剖定位板的真实光栅化图（rest 基线 / item 追溯态）；整页截图见 4.3 的限制 |
| `web/serve.py` | Python stdlib 静态服务；把 `/outputs/...` 映射到仓库 `outputs/`，校验路径不越界 |

`web/data/cases.json` 由 `scripts/build_web_cases.py` 从两个 `case.json` 合并生成（页面运行不需要它，只有换数据时重跑）：

```powershell
python scripts/build_web_cases.py
# 或指定新病例：
python scripts/build_web_cases.py --case patient01=outputs/patient01/case.json
```

页面运行时不做任何构建。

服务端要点：

- `/`、`/styles.css`、`/app.js`、`/data/*`、`/screenshots/*` 从 `web/` 提供；
- `/outputs/*` 从仓库根提供，因此 `case.json` 里的 `keyframe_path`（`outputs\...`）可直接加载；
- 请求路径 resolve 后必须落在允许根目录内，`/outputs/../pyproject.toml` 返回 404；
- `Cache-Control: no-store`；日志输出对 Windows 非 UTF-8 控制台做了容错。

---

## 2. 设计计划（先 plan）

### 2.1 概念

不是 dashboard，也不是 SaaS 卡片墙。概念是**临床手术图谱（operative atlas plate）+ 仪表读数**：一张骨白纸面上的三栏工作台，左栏是检查顺序表，中栏是一块“标定板”和它的读数，右栏是打印在薄线台账上的量表。用户（复核医生 / 研究者）的主要动作是**从一个分数回溯到画面里的某一秒**，所以证据链而不是总分是页面的重心。

### 2.2 色彩 token

| Token | 值 | 用途 |
|---|---|---|
| scrub | `#0B4F4A` | 顶部 masthead、选中的 segment、主线/轴线 |
| scrub-deep | `#073632` | 总分数字、在浅底上的强调 |
| bone | `#F1F0E8` | 页面纸面 |
| chalk | `#FAF9F2` | 中栏舞台、chip 底色 |
| iodine | `#D08A2E` | **只给证据**：证据时间游标、选中行、选中解剖区、QC warn |
| ink | `#14201F` | 正文 |
| ink-muted | `#5C6B66` | 次级读数 |
| hairline / strong | `#C9D2CB` / `#A9B7AE` | 台账细线、分隔 |

不对“好/坏”使用红绿，避免色盲歧义：状态靠文字（`not captured`、`missing`）与线型/填充编码，琥珀色只表示“正在被追溯的证据”。

### 2.3 字体（全部系统字体，无外部加载）

- display：`Iowan Old Style → Palatino Linotype → Palatino → Georgia`，用于页面标题、量表名、总分数字、模型理由；
- 正文/UI：`Segoe UI Variable Text → Aptos → Segoe UI → system-ui`；
- 数据：`Cascadia Mono → Consolas → SF Mono → ui-monospace`，只用于时间戳、分数、版本号、测量值。

### 2.4 布局

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ Facial nerve function                              [Export JSON][Print]  │  teal band
│ Case [Normal][Abnormal]   QC warn · 4 issues  Model …  Prompt v0.1  Run… │
├────────────────────┬────────────────────────────────────┬───────────────┤
│ Exam run sheet     │ Rest · 00:00.0–08:00.0 · attempt 1  │ Scale scores  │
│ 0.0s ────── 8.0s   │ ┌──────────────────┐  00:04.0      │ GT 未加载提示 │
│ 01 Rest ▓ a1       │ │  解剖定位板 SVG   │  segment/时间  │ HB    I       │
│ 02 Raise eyebrows —│ │  中线/关键点/5区  │  测量/叠加 缺失│ 逐项台账 GT列 │
│ …（13 个状态）     │ └──────────────────┘                │ Sunnybrook 100│
│                    │ [关键帧]  Model rationale / 理由     │ Sydney 15 +0/3│
└────────────────────┴────────────────────────────────────┴───────────────┘
```

- 整体左对齐；数字在台账列内右对齐。
- 三栏以 1px 细线分隔，各自独立滚动；<1180px 改为单列堆叠（左→中→右），<760px 再压缩。
- 序号（01–13）只用在**真实序列**（13 个状态）；时间轴刻度只围绕真实 8 秒时长。

### 2.5 原则

1. **证据先于分数**：中栏是重心，右栏是索引；点分数应改变中栏的画面证据。
2. **结构即信息**：细线、序号、刻度都编码真实结构（状态序列、时间、台账列），不做装饰性 eyebrow。
3. **诚实标记**：`not captured in this run`、`No clinician GT loaded`、`none · T4 skipped`、mock fixture 提示全部显式出现，缺失不补值。
4. **唯一记忆点**：中栏的解剖定位板（中线、关键点、5 个 Sydney 分支区），随 segment / item 变化用琥珀色高亮；其余保持安静。
5. 动效只在用户操作时发生（高亮/游标变化），`prefers-reduced-motion` 下关闭。

### 2.6 对默认风格的自我批评（build 前修订）

| 默认会做的事 | 这里改成 | 为什么 |
|---|---|---|
| KPI 数字卡 / 仪表盘卡片墙 | 细线台账 + 手术图谱式定位板 | 本任务要“回跳证据”，卡片墙会切断证据与分数的关系 |
| 米白 + 陶土色 / 近黑 + 荧光色 | 深 scrub teal + bone 纸面 + 单一 iodine 证据色 | 避免 AI 默认配色；teal 来自手术衣/检查床语汇 |
| 每个 section 加全大写 eyebrow、中间点串 | 仅用真实的结构标签（Item/AI/Conf/GT、Run note）和 13 连号 | 结构必须编码信息 |
| 圆角、阴影、渐变强调 | 0 radius、无阴影、hairline | 像器械与台账，而不是网页模板 |
| 每个字都用 mono | mono 只给数据；标题用衬线；正文用临床 sans | 保留“仪表读数”的局部性，避免整页终端风 |
| 用红色表示异常/缺失 | 缺失用文字与斜体；琥珀只表示被追溯的证据 | 色盲友好，也避免把“缺失”误读成“差” |

---

## 3. 界面与需求的对应

| 需求 | 实现 |
|---|---|
| 顶部：病例切换、模型/prompt 版本、QC 状态、导出/打印 | `.masthead`：Normal/Abnormal 切换；`model_version`、`prompt_version`、`created_at`；QC 可展开 issues + 关键指标；`Export JSON`、`Print report` |
| 左栏 timeline：rest + 12 表情 + attempt；点击过滤/定位 | `#clock-track` 8 s 刻度、segment 块、证据游标；13 行 run sheet（`rest` + 12 个 canonical 表情），有 segment 的行显示时间与 `attempt n`，无 segment 显示 `not captured in this run`；点击任意 segment 选中并更新中栏 |
| 中栏证据舞台：关键帧、时间戳、测量/缺失、模型理由 | 内联 SVG 解剖板（中线/关键点/5 区，随选择高亮，synkinesis 用虚线）；关键帧 `<img>`（失败时内联 SVG fallback）；`00:04.0` 读数 + segment/window/attempt/source/quality；measurements 为空时明确 `none · T4 skipped`；overlay `not produced`；`Model rationale` / `Segment note` |
| 右栏：三量表逐项 + 总分 + confidence + missing；Sydney synkinesis 单独 0–3 | HB（grade I–VI + 3 个支持项）、Sunnybrook（静息/随意运动/synkinesis 分组，逐项 /2、/5、/3）、Sydney（5 分支 /3 + 独立 synkinesis 0–3 条带）；每行有 value、confidence 点、GT 列；`missing` 显示为斜体 |
| GT vs AI 逐项对比；无 GT 不伪造 | 每行 GT 列由 `gt_comparisons` 驱动；当前为空 → 顶部琥珀条 `No clinician GT loaded`，GT 列统一显示 `—`（不是 0），并把 delta/一致/不一致的渲染路径写好，后续有 GT 即生效 |
| 点击 item → 高亮对应 evidence 时间/关键帧；键盘可用 | 选中 item 后：定位板高亮对应解剖区、时钟游标移到证据时间、关键帧换成该 segment 的 evidence、理由区换成该 item 的 rationale；item 有 `evidence_ids` 时优先用；若该 item 对应的表情 segment 未被截到，明确显示 “showing nearest available segment evidence, not item-specific evidence”。所有交互均为原生 `button`，可见 focus ring |
| PDF 用 `window.print()` + print CSS | `Print report` 调 `window.print()`；`@media print` 重新排版为报告：案例/版本/QC、三量表逐项 + 内联 rationale + GT 列、证据舞台（含关键帧）、run sheet、免责声明；隐藏交互控件 |
| FR-18 三栏、英语 UI、大屏/笔记本自适应 | 英语文案；三栏 → 单列；色盲友好；无鼠标也可完成“切换病例 → 选 segment → 选 item → 打印” |
| FR-19 PDF 含三量表总分+细分+理由+版本 | 打印版含总分、逐项、模型理由、GT、confidence、缺失、model/prompt/QC/run 时间与免责声明 |
| 4.3 13 类状态顺序 | `STATE_LABELS` 与 `src/fp/core/labels.py` 一致（rest + 12 表情，gentle/big smile 分开） |

其他实现细节：

- **深链**：`#normal`、`#abnormal/seg:seg-000-rest`、`#abnormal/sb.vol_smile`。item 深链可直接把某个证据分享给别人（FR-08 证据链接）。
- **item → segment 映射**：沿用 `src/fp/vlm/client.py` 的 `_ITEM_LABELS`（例如 `sb.vol_smile → big_smile`），保证 UI 与 VLM 的“哪段支撑哪项”一致。
- **单位与范围**：逐项 `/2`、`/5`、`/3`、HB grade→Roman 来自 `src/fp/scales/items.py` 的 `ITEM_RANGES`；不自行发明量表最大值。
- **键盘**：`1`/`2` 切病例、`←`/`→` 在已截 segment 间移动、`Esc` 清除 item 追溯、`P` 打印；legend 放在页脚。
- **导出**：`Export JSON` 下载当前 case（含完整 CaseResult + 导出时间/场景/来源），不包含视频。

---

## 4. 验证

### 4.1 HTTP（本机实测）

```text
GET /                              -> 200  13315 bytes text/html; charset=utf-8
GET /data/cases.json               -> 200  24955 bytes（cases: normal, abnormal）
GET /outputs/demo/demo_synthetic/evidence/seg-000-rest/seg-000-rest__peak.jpg
                                   -> 200  3084 bytes image/jpeg
GET /styles.css                    -> 200
GET /app.js                        -> 200
GET /outputs/../pyproject.toml     -> 404（路径越界被拒）
```

### 4.2 浏览器行为（jsdom 功能性验证）

本沙箱无法启动 Chromium（见 4.3），因此用 jsdom 加载真实页面 + 真实 HTTP 服务做功能回归（测试脚本 `.tmp/domtest/run.js`，jsdom 仅测试依赖，不进交付物）：

```text
51/51 checks passed
```

覆盖：ready 状态、13 行状态表、12 个 `not captured`、1/13 计数、两病例切换、
HB/Sunnybrook/Sydney 总分（normal `I/100/15`、abnormal `III/64/11`）、Sydney
synkinesis 单独 0/3 与 1/3、GT 空态与 `—` 列、先 /2/5/3 逐项、
`00:04.0` 读数与 `/outputs/...` 关键帧 URL、rest 的 5 区基线高亮、
点击 item 后的理由/fallback 文案/解剖区高亮/游标/深链、`Esc` 清除、
数字键切病例、打印按钮调用 `window.print()`、导出不抛错、
无 console/jsdom 错误、`#abnormal/sb.vol_smile` 深链、无效 hash 回退。

### 4.3 截图：整页未能生成，解剖板已做真实渲染

按要求尝试 Edge / Chrome headless，均被当前 DSH 文件沙箱的命名管道限制拦截，Chromium 无法创建 Mojo 通道：

```text
FATAL:mojo\public\cpp\platform\platform_channel.cc:187] Check failed: . : Access is denied. (0x5)
chrome.exe : ... crash server failed to launch, self-terminating
```

因此本文件**没有整页截图**；`web/screenshots/` 里只有从 `index.html` 同一段内联 SVG 用 resvg 真实光栅化出的定位板两张（不是模拟图，也不是整页）：

- `web/screenshots/plate-rest-baseline.png` — rest 基线：中线、关键点、5 个解剖区均为浅层基线
- `web/screenshots/plate-item-trace.png` — 选中 item 的追溯态：zygomatic 用虚线（synkinesis 窗口），buccal / marginal mandibular 实线高亮

![rest baseline plate](../web/screenshots/plate-rest-baseline.png)
![item trace plate](../web/screenshots/plate-item-trace.png)

整页视觉请在带有桌面会话、且未被沙箱限制的环境里补图：

```powershell
python web/serve.py
New-Item -ItemType Directory -Force web/screenshots | Out-Null

# normal（默认）
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --disable-gpu `
  --hide-scrollbars --window-size=1680,1050 --virtual-time-budget=5000 `
  --screenshot="web\screenshots\normal.png" "http://127.0.0.1:8080/"

# abnormal
& "...msedge.exe" --headless=new --disable-gpu --hide-scrollbars --window-size=1680,1050 `
  --virtual-time-budget=5000 --screenshot="web\screenshots\abnormal.png" `
  "http://127.0.0.1:8080/#abnormal"

# 选中某个 item（证据高亮状态）
& "...msedge.exe" --headless=new --disable-gpu --hide-scrollbars --window-size=1680,1050 `
  --virtual-time-budget=5000 --screenshot="web\screenshots\item-trace.png" `
  "http://127.0.0.1:8080/#abnormal/sb.vol_smile"
```

预期文件（尚未生成）：`web/screenshots/normal.png`、`web/screenshots/abnormal.png`、`web/screenshots/item-trace.png`、`web/screenshots/mobile.png`（`--window-size=720,1200` 走单列布局）。

---

## 5. 已知限制

1. **fixture 只有 1 个 rest segment（8 秒），12 个表情都没有截到**。左栏按设计显示 12 行 `not captured in this run`；这是数据真实状态，不是渲染 bug。等 T3 在真实视频上截出 13 类后再看完整时间轴。
2. **没有视频播放器**：`case.json` 只有本地 `data/demo_synthetic.avi` 路径，浏览器不能直接播放该容器；当前“播放”等价于 segment + 证据帧。等 pipeline 提供 web 可播视频或片段 URL 后，可在中栏接入 `<video>`，时间轴已有 segment 坐标可直接驱动。
3. **GT 为空**：`gt_comparisons` 是空数组，页面只显示空态；逐项 GT 对比逻辑已按 `GTComparison`（`gt_value/ai_value/delta/agree`）实现，有 GT 时自动出现数值、Δ 与不一致行左侧标记。
4. **VLM 是 mock、T4 跳过**：证据帧是合成的占位帧（灰底方块），不是人脸；`measurements` 为空、`overlay_path` 为 null，页面明确写 `none · T4 skipped` 和 `not produced`。定位板是示意图，不是患者影像，页内也标注了这一点。
5. **系统字体依赖**：无外部字体；Windows 缺少 Palatino Linotype / Cascadia Mono 时回退 Georgia / Consolas，视觉略有差异。
6. **截图受限**：见 4.3，需在沙箱外补图。
7. 页脚与打印页明确写 “Research prototype / mock output / not a diagnosis”，不宣称临床结论。

## 6. 后续可接的扩展点（不改结构）

- 真实 pipeline 输出更多 segment/evidence 后，直接重跑 `web/data/cases.json` 生成脚本，时间轴/证据/逐项 item 自动按数据渲染。
- GT 录入后 `gt_comparisons` 填充，GT 列与 Δ 自动生效；如需“AI vs 医生 vs 仲裁”多列，可在同一列模型上扩展 `gt_comparisons` 分组。
- 视频接入后：中栏 `<video>` + 用 segment `start_sec/end_sec` 和 evidence `time_sec` 驱动 seek，现有游标逻辑可直接复用。
- 证据 `overlay_path` 有值时：在中栏关键帧上叠加（当前已预留 overlay 读数行，为空时显示 `not produced`）。
- 中文 UI：文案集中在 HTML 与 `app.js` 的标签常量中，可加 locale 字典，不影响结构与数据。
