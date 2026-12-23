# IS-RNA-Scout 课程项目工作区规范（AGENTS.md）

本工作区对应上海科技大学 BME1322 人工智能课程期末项目 **IS-RNA-Scout**（`Release v7.4.1`，`seed = 42`）。所有面向演示文稿（`.pptx`）的维护、审校与质检任务，必须遵循本规范。

## 1. 当前核心交付与资产保护红线
- **终版答辩演示文稿**：`IS_RNA_Scout_Presentation_v8_Biotech_Academic.pptx`（19 页 16:9 宽屏：P01–P13 主讲对齐 3 分钟演讲稿，P14–P19 完整证据附录；P07 原生嵌入 `35.03 s` 1080p 实机录像与 3D 工作台封面帧，含 19 页演讲者备注）。
- **PDF 备份**：`IS_RNA_Scout_Presentation_v8_Biotech_Academic.pdf`。
- **权威文字与数据基准**：`IS_RNA_Scout_3min_Speech_Script_v8.md`、`report.md`、`results/` 下的原始 JSON/CSV。
- **插图与公式资产**：原始科研图库 `figures/`、`v8` 专属重绘插图与 600 DPI 透明公式 `figures/ppt_v8/`。
- **独立报告备份**：`gemini_audit_packs/IS_RNA_Scout_Pack2_ReportPDF_and_Figures.zip`（含唯一一份 `IS_RNA_Scout_Report.pdf` 及 `fig6/fig8/fig10` 原图，严禁删除）。
- **严禁原地覆盖**：后续如有新修改，必须输出新版本文件（如 `v9`），并完整保留 P07 嵌入视频与全部演讲者备注。

## 2. 学术视觉规范（Navy White and Pale Blue Modern Biotech）
- **版式语言**：锐利直角（0 px 圆角）、无投影、1 px 细网格线（`#CBD6E4`）、十字定位标（`+`）、极简顶栏（`+ IS-RNA-SCOUT · BME1322 FINAL DEFENSE` / `XX / 19`）。
- **配色体系**：
  - 浅底 / 卡片：`#F4F7FA`、`#FFFFFF`、`#EBF3FA`
  - 深海蓝（主卡片 / 深色专题页）：`#0D213F`、`#15325B`
  - 强调蓝：`#2F6FDE`、`#3A7BD5`、`#6CA4DA`
  - 语义数据色：确证/胜出深青 `#0D727B`；预警/红队/失败珊瑚红 `#C94A4A`；条件门控琥珀 `#B45309`
- **字体与字号**：中文统一 `Microsoft YaHei`，英数统一 `Arial`；全片最小字号 `≥ 10 pt`，正文推荐 `10.2–13.5 pt`。
- **科研严谨性纪律**：
  - 严格区分“校准集”与“严格样本外 OOS”（`val_60` 对 `NoLLM` 为校准集，对 7B 与云端为 OOS 盲测）；
  - 区分“三维计算同源验证”与体外湿实验验证，不夸大表述；
  - 注明 `L2_00991` 双拷贝口径（P07 `orf_idx=0` vs P10 图 6b `orf_idx=1`）与 TnpB 拦截计数（`L3+L3b = 9/9`）。

## 3. 质量校验命令
```powershell
# 1. 结构、字号、字体家族、色板与内嵌视频审计
powershell -ExecutionPolicy Bypass -File scripts/audit_pptx_style.ps1 -PptxPath "IS_RNA_Scout_Presentation_v8_Biotech_Academic.pptx"

# 2. 本机 PowerPoint COM 逐页导出 1080p PNG（输出至临时预览目录，检查完毕可清理）
powershell -ExecutionPolicy Bypass -File scripts/export_ppt_preview.ps1 -PptxPath "IS_RNA_Scout_Presentation_v8_Biotech_Academic.pptx" -OutDir "ppt_preview_v8"
```
