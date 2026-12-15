---
name: g04-text-fix-bilingual-typeset
description: 按输入给定的准确文本修正科研图中的标签（错字、单位、科学符号），或按已确认的中英词表把标签转成中文、英文或中英双语，并完成长标签的换行与字号排版。文字全部由程序渲染，非目标区域像素级保持不变。适用于「原图 + 准确替换文本或词表 + 字体要求」这类改图任务；不用于自行翻译术语、重绘图形结构或生成新图。
---

# 文字修正与中英双语排版（G04）

把「原图 + 准确的替换文本（或已确认词表）+ 字体要求」变成「改好文字的图 + 标签核对结果 + result.json」。
文字一律用程序渲染，不让生图模型写字；非目标区域逐像素不动；所有判断以输入文件为依据，不猜。

## 1. 什么时候用

- 触发条件：任务给了原图，并给了**准确的**替换文字或已确认的中英词表、目标语言版本、字体要求，
  要求修正标签文字/符号/单位，或把标签换成更长/更短/另一种语言的版本。
- 典型输入：`/input/original.png`、`/input/task.md`、`/input/font_rules.json`、
  `/input/capability_scope.json`，有时还有 `/input/terms.json`；`/input/case.json` 给出 `case_id`、
  输入文件 sha256 和 `output_contract`。
- 典型产出：`/app/output/figure.png`、`/app/output/labels_check.json`、`/app/output/result.json`。

## 2. 不处理什么（越界即扣分）

- **不自行决定术语翻译**：替换文本只能来自 `task.md` 或 `terms.json`。找不到对应写法就标记未解决，
  保留原文字，绝不自己译。
- **不为缩短文字删掉科学限定语**：放不下就降字号、换行、扩框，仍放不下就标记未解决。
- **不因为提示词是中文就把要求保持英文的图稿改成中文**：语言版本只服从 `task.md` 的明确要求。
- 不重绘图形、不改颜色、不移动箭头、不裁剪或缩放原图；不生成任务没要求的新标签。

## 3. 运行环境与依赖

- 只依赖 Python 标准库 + numpy + Pillow（matplotlib 用于公式与字体枚举，可缺失）。
- OpenCV / scipy / pytesseract / fontTools 都是可选增强：**运行时探测，缺失自动降级**
  （`inspect_inputs.py` 把结果写进 `work/env.json`，不要假设它们存在）。
- 没有 OCR、找不到中文字体、模板匹配失败都是正常情况，按第 7 节降级，并如实写进结果。
- 脚本位置：`SKILL_DIR/scripts/`（平台挂载为 `/skills/weekly-skill/scripts/`）。
  先确认解释器：`python -V || python3 -V`，下文用 `PY` 表示可用的那个。

## 4. 调用步骤

把下面 5 步按顺序跑完。每一步的命令、产物、判断规则都写明了；不要跳步，也不要一次跑多个脚本。

### 步骤 1 —— 检查输入、探测环境

```bash
PY $SKILL_DIR/scripts/inspect_inputs.py --input /input --work /app/work --output /app/output
```

读：`/app/work/inspect_report.json`（输入哈希是否全部校验通过 `inputs_verified`）、
`/app/work/env.json`（`modules`、`ocr`、`fonts.cjk_capable_total`）、
`/app/work/font_rules.normalized.json`、`/app/work/capability_scope.normalized.json`、
`/app/work/terms.normalized.json`（仅当存在 terms.json）。

判断：
- `inputs_verified=false` → 某个输入文件缺失或哈希不符，**不要继续改图**，直接在 result.json 里说明。
- `font_rules.normalized.json` 的 `recognized` 为空（`empty=true`）→ 脚本没认出字体要求，
  由你读原始 `/input/font_rules.json` 后手工补 `families` / `cjk_families` / `latin_families`（只补键，不改原文）。
- `capability_scope.normalized.json` 的 `image_model.state`：`allowed` / `forbidden` / `unknown`。
  **本 Skill 的默认路线不需要生图模型**；只有第 7 节说的「复杂纹理背景」才考虑它，
  且必须先确认 `state=allowed` 且环境里确实有可用工具，否则一律走本地程序化路线。

### 步骤 2 —— 生成标签计划，并由你复核（关键步骤）

```bash
PY $SKILL_DIR/scripts/plan_labels.py --input /input --work /app/work --output /app/output
```

读：`/app/work/labels.json` 与 `/app/work/plan_report.md`。

脚本已经做了：保守抽取「旧文本 → 新文本」候选、按优先级定位旧标签、校验替换文本来源。
**你必须逐条核对**，因为脚本只做保守抽取，可能漏抽、抽错、或定位不到：

1. 打开 `/input/task.md`（必要时 `/input/terms.json`），逐条对照 `labels.json`：
   - 漏掉的条目 → 追加一条（字段见 `references/labels_schema.md`）；
   - 抽错的 `old_text` / `new_text` → 改成 task.md 里的原文；
   - `new_text` 的每一行都必须能在 task.md 或 terms.json 里找到，**不许自己翻译**。
2. `status=needs_manual` 的条目：
   - `locate.reason` 是「未定位」→ 先看 `locate.candidates`；如果最高分候选的位置明显对
     （与 task.md 的位置描述一致），把它的 `bbox` 填进 `locate.bbox`、`method` 改成
     `agent_confirmed`、`status` 改成 `planned`；
   - 仍不确定且你能看图 → 运行
     `PY $SKILL_DIR/scripts/grid_preview.py --image /input/original.png --work /app/work --grid 200`，
     读 `work/preview_grid.png`（必要时加 `--crop x0,y0,x1,y1`）读出坐标后填 `locate.bbox`；
   - 仍不确定 → **保持 `needs_manual`**（该标签不会被修改，会在结果里如实标为未解决）。
3. 同一文本在图里出现多次：看 `locate.candidates` 里是否有多个高分且位置不同的候选，
   按 task.md 的要求决定改一处还是每一处都改（每一处都要单独建一条 label）。
4. 需要双语时，`new_text` 用 `\n` 显式分行（英文在上、中文在下），并把 `language` 设为 `zh-en`。
5. 排版参数（`render.*`）一般留空由脚本按规则决定；只有 task.md 明确要求时才填。

改完后确认 `labels.json` 仍是合法 JSON（脚本会重新读取）。

### 步骤 3 —— 擦除旧文字、渲染新文字、合成

```bash
PY $SKILL_DIR/scripts/apply_labels.py --input /input --work /app/work --output /app/output \
    --labels /app/work/labels.json
```

读：`/app/work/apply_report.json`。重点看：
- `self_check.non_target_unchanged` 必须为 `true`（否则不会把图复制到 output）；
- 每个标签的 `strategy`（走了排版阶梯的哪一档）、`font_size_px`、`lines`、`font_used`；
- `attempts` 里被拒绝的原因（`would_overlap_graphics` / `missing_glyphs` / `out_of_image`）；
- `unresolved=true` 的条目 → 保持原文字未改，**不要**为了通过而删词或强行缩小字号。

### 步骤 4 —— 回读核对

```bash
PY $SKILL_DIR/scripts/verify_labels.py --input /input --work /app/work --output /app/output \
    --labels /app/work/labels.json
```

读：`/app/output/labels_check.json` 的 `summary`、`unresolved`、`non_target_region`。
`verify_method` 会写明每个标签实际用了哪种核对方式（模板回读 / 墨迹擦除比例 / 残留墨迹 / OCR）；
没做的核对不会记成通过。

### 步骤 5 —— 写 result.json

```bash
PY $SKILL_DIR/scripts/write_result.py --input /input --work /app/work --output /app/output
```

`result.json` 含 `case_id`、`output_contract` 的全部字段（值与 case.json 声明一致）、
`status`、`sources`、`uncertainty`、`change_records`、`generation`。
只有真的调用了生图模型时，才加 `--image-model-used "实际调用方式"`。

### 收尾自检（必做）

- `ls -l /app/output` 里有 `figure.png`、`labels_check.json`、`result.json`；
- `result.json` 的 `status` 与实际一致：全部标签渲染且核对通过 = `completed`，
  有未解决项 = `partial`，没有图 = `failed`；
- `labels_check.json` 里 `verified=false` 的条目，在 `result.json.uncertainty` 里都有对应说明；
- `non_target_region.pass=true`，且 `changed_outside_targets=0`。

## 5. 排版规则（apply_labels.py 已实现，判断时照此核对）

长标签放不下时，按顺序尝试，**绝不删词、绝不截断**：

1. 字号降一级：1.00 → 0.92 → 0.85（单行），且不低于 font_rules 的最小字号；
2. 允许换行：2 行 → 3 行（中文按字断、英文按空格断，标点避头尾，行宽尽量均衡）；
3. 扩大文本框：在不遮挡图形的前提下，宽度最多放大到 1.8 倍；
4. 仍放不下 → 标记 `unresolved`，**保留原文字不擦除**，写进 `labels_check.json` 与 `result.json`。

其他规则：
- 新文字颜色默认取旧文字的实测颜色；字体按 `font_rules` 选，中英混排选 CJK 字体，
  实际字体名写进 `labels_check.json` 的 `font` 字段，替代字体如实标记 `substituted=true`；
- 符号用 Unicode（µ、°、×、Δ、上下标）；字体缺上下标字形时用「缩小并上下偏移的基础字符」代替；
  **任何字符都渲染不出来（缺字形）时拒绝渲染**，避免出现豆腐块；
- 渲染前检查新文字包围盒与「非背景内容」的重叠，超过容差就换下一档方案；
- 公式类（`$...$` 或 LaTeX 命令）用 matplotlib mathtext 渲染，失败则回退为普通文本并记录。

## 6. 定位旧标签的策略与降级顺序

`plan_labels.py` 按下面的顺序定位，失败就降级，绝不猜位置：

1. **task.md 给了包围盒/区域** → 在该区域内验证并细化（`task_bbox+template`）；
2. **task.md 给了点坐标** → 全图匹配后取离该点最近的候选（`task_point+template`）；
3. **有 OCR** → 用 OCR 词框定位（`ocr_exact` / `ocr_joined`）；
4. **多尺度模板匹配** → 先用「截断探针」粗定位（长文本对字号敏感，截断后容差大），
   再用完整文字逐像素字号细化；命中即停；
5. **都失败** → `needs_manual`，由你按第 4 节步骤 2 处理，或如实标为未解决。

接受条件：细化后得分 ≥ 0.75 直接接受；0.55 ≤ 得分 < 0.75 时要求与次优候选差距 ≥ 0.05，
否则判为疑似误匹配（列在 `candidates` 里交给你判断）。缺字形的字体不参与匹配。

## 7. 异常处理

| 情况 | 做法 |
|---|---|
| 输入缺失 / 哈希不符 | 停止改图，在 result.json 说明，不要凭空生成 |
| 没有 OCR | 正常，走模板匹配；`verification.ocr_available=false` 会写进结果 |
| 没有中文字体 | 需要中文的标签渲染不出来 → 保持 `unresolved`，如实记录，**不要**用拉丁字体硬画 |
| 模板匹配不到旧文本 | `needs_manual`；能看图就用 `grid_preview.py` 读坐标，否则标未解决 |
| 擦除失败（`no_ink_found`） | 该标签不改动，记入 `notes` |
| 排版全部被拒 | `unresolved`，并还原该标签的擦除区域 |
| 非目标区域出现变化 | `apply_labels.py` 自检失败，不会复制到 output；检查后重跑 |
| 需要把文字融进复杂纹理背景 | 仅当 `capability_scope` 允许、且本地填充效果不可接受时，才考虑用生图模型做**局部背景重建**；文字仍由程序渲染，且必须在 result.json 里如实写明实际调用 |

## 8. 预算节奏（64 次请求 / 900 秒）

1. 先跑步骤 1，立刻得到一份 `status=partial` 的最小 `result.json`（防止中途失败时没有任何产物）；
2. 步骤 2 之后先落盘再优化：定位不到的条目先如实标未解决，把能改的改完；
3. 步骤 3–5 只在必要时重跑（最多 2 轮），每轮都要重新核对 `labels_check.json`；
4. 单个标签的定位有独立时间预算，超时自动标 `needs_manual`，不会拖垮整体。

## 9. 包内文件

- `scripts/inspect_inputs.py`、`plan_labels.py`、`apply_labels.py`、`verify_labels.py`、`write_result.py`
  —— 五个步骤的主脚本；
- `scripts/g04lib.py`、`scripts/g04img.py` —— 共享库（字体、排版、模板匹配、擦除）；
- `scripts/grid_preview.py` —— 带坐标网格的预览图，供人工读坐标；
- `references/` —— 字段说明、排版规则表、定位策略、示例（示例文件均已标明是示例）。
