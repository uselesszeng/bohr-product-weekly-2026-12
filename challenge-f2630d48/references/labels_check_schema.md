# labels_check.json 与 result.json 字段说明

## labels_check.json（标签核对结果）

| 字段 | 说明 |
|---|---|
| `schema` | 固定 `g04-labels-check/1` |
| `case_id` | 案例 id |
| `figure` / `figure_exists` | 输出图文件名与是否存在 |
| `language_version` | `required`（要求）、`delivered`（实际交付的语言集合）、`matches`、`basis` |
| `summary` | `total` / `rendered` / `verified` / `unresolved` / `all_pass` |
| `labels[]` | 逐条核对结果，见下 |
| `unresolved[]` | 未解决项（id + reason + checks） |
| `non_target_region` | `checked` / `compared_pixels` / `changed_pixels` / `changed_outside_targets` / `pass` / `diff_mask` |
| `verification` | `ocr_available` / `ocr_engine` / `methods_used` / `note` |

### labels[] 条目

| 字段 | 说明 |
|---|---|
| `id` / `action` | 与 labels.json 一致 |
| `original_text` / `target_text` | 原文字与目标文字 |
| `language` | 该标签的语言版本 |
| `location` | `bbox`（像素）、`unit`、`source`（定位方法）、`confidence` |
| `render_box` | 新文字实际渲染框 |
| `font` | `family` / `path` / `substituted` / `all_fonts`（实际用到的全部字体） |
| `font_size_px` / `lines` / `strategy` | 实际字号、行内容、命中的排版阶段 |
| `rendered` | 是否真的渲染了 |
| `verified` | 是否核对通过（**没核对上的绝不写 true**） |
| `verify_method` | 实际使用的核对方法，逗号连接 |
| `verify_independent` | 是否包含 OCR 这类独立回读 |
| `checks` | 各项核对明细，见下 |
| `notes` | 需要人看的原因说明 |

### checks 里可能出现的内容

| 键 | 含义 | 判定 |
|---|---|---|
| `text_complete` | 渲染文本与计划文本完全一致（未删词、未截断） | 必须为 true |
| `new_text_present` / `new_text_score` | 新文字在渲染框处的模板回读 | 得分 ≥ 0.60 |
| `old_text_residual_score` | 旧文字模板在原位置的残留得分 | 越低越好 |
| `new_text_score_at_old_box` | 新文字模板在旧位置的得分 | 用于新旧高度相似时判别 |
| `old_ink_erased_ratio` | 原图旧文字墨迹像素中已被改写的比例 | 辅助判据 |
| `leftover_ink_ratio` / `no_leftover_ink` | 新文字字形之外残留的墨迹占比 | ≤ 0.25 |
| `old_text_absent` | 综合判断旧文字是否已消失 | 上述判据的合并结果 |
| `ocr_text` / `ocr_match` | OCR 回读文本与是否一致 | 有 OCR 时才有 |

`verified` 的判定：`delete` 动作为 `old_text_absent`；其余为
`new_text_present` 且 `text_complete` 且 `old_text_absent` 且 `no_leftover_ink` 且（若有 OCR）`ocr_match`。

## result.json

| 字段 | 说明 |
|---|---|
| `schema` | 固定 `g04-result/1` |
| `case_id` | 案例 id |
| `status` | `completed` / `partial` / `failed` |
| `output_contract` | case.json 的 output_contract 原文 |
| `figure` / `labels_check` | **output_contract 规定的路径字段，值与 case.json 声明完全一致** |
| `outputs` | 每个输出文件的 `contract_value` / `path` / `exists` / `bytes` / `sha256` |
| `summary` / `non_target_region` / `language_version` | 与 labels_check.json 一致 |
| `sources` | 用到的输入文件及用途 |
| `uncertainty` | 未解决项、缺 OCR、字体替代、缺字形、缺输出文件等，如实列出 |
| `change_records` | 每条 `{element, location, before, after, action, basis, applied, strategy, font, font_size_px}` |
| `generation` | `method`、`text_rendered_by`、`erase_method`、`image_model_used`、`image_model_detail`、`capability_scope_image_model`、`external_network` |
| `environment` | Python / numpy / Pillow / matplotlib 版本、OCR、字体数量 |

`status` 判定：全部标签渲染且核对通过、非目标区域未变、输出文件齐全 → `completed`；
有未解决项但图已生成 → `partial`；没有 figure.png → `failed`。
