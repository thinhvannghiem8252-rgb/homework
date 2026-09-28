# Assignment 0 · 用 AI 学 AI（Learn AI with AI）

本仓库是 Assignment 0 的提交内容：建立「与 AI 协作」的个人工作流，并提交一份 1–2 页的 Markdown 报告。

- **姓名**：杨炳欣
- **学号**：2023521006
- **GitHub**：[@thinhvannghiem8252-rgb](https://github.com/thinhvannghiem8252-rgb)
- **主用工具**：DeepSeek Harness（DSH，`dsh` CLI + Web GUI），辅助使用 DeepSeek 网页/App 与 ChatGPT

## 提交内容

| 文件 | 说明 |
| --- | --- |
| [report.md](report.md) | 主报告（1–2 页），Covers：工具选择 / 配置与访问 / 实测任务 / 有效与意外 / 未来计划 |
| [workflow.md](workflow.md) | 个人工作流说明：可复制的 AI 协作流程与提示词模板 |
| [PUSH.md](PUSH.md) | 推送到 GitHub 与添加 collaborator 的操作指引 |
| [tests/01-env-probe.ps1](tests/01-env-probe.ps1) | 实测任务 1 的可复现脚本：用 DSH 做本机环境探测 |
| [tests/02-git-setup.ps1](tests/02-git-setup.ps1) | 实测任务 2 的可复现脚本：git 初始化、提交、打 tag |
| [tests/03-concept-qa.md](tests/03-concept-qa.md) | 实测任务 3：DSH 概念答疑问答记录（profile / bundle / patch） |
| [tests/04-reflection.md](tests/04-reflection.md) | DSH 对报告初稿的反驳式审阅记录（写作打磨） |

## 目录结构

```text
assignment-zero/
├─ README.md              # 本文件：提交说明
├─ report.md              # 主报告（1–2 页）★ 作业要求的报告
├─ workflow.md            # 个人工作流：可复用的 4 步流程与提示词模板
├─ PUSH.md                # 推送与添加 collaborator 的指引
├─ .gitignore             # 排除 .env / 密钥，避免凭据进仓库
└─ tests/                 # 实测证据（编码 / 调试 / 问答 / 写作）
   ├─ 01-env-probe.ps1    # 任务①：环境与工具链探测
   ├─ 02-git-setup.ps1    # 任务②：提交用的 git 初始化 → commit → tag
   ├─ 03-concept-qa.md    # 任务③：概念答疑记录（profile / bundle / patch）
   └─ 04-reflection.md    # 任务④：让 AI 当审稿人的打磨记录
```

## 如何提交（对照作业要求）

1. 本仓库包含全部提交内容。
2. 添加 collaborator：`heiyue49` / `qianwangsh`（仓库 Settings → Collaborators 中添加，**需在浏览器里操作**）。
3. 最终提交打 tag：**`assignment-zero`**。
4. 报告使用 Markdown（`.md`）书写。

### 在你自己终端里执行（本机没有 gh CLI）

本地仓库**已经初始化并完成首次提交、已打 tag**（commit `29dddfc`，tag `assignment-zero`）。剩下只需关联远程并推送：

```powershell
cd <本目录>

# 先在 GitHub 网页上创建一个同名空仓库（不要勾选 README / .gitignore），然后：
git remote add origin https://github.com/thinhvannghiem8252-rgb/assignment-zero.git
git push -u origin main
git push origin assignment-zero
```

> 如果从头重做，可运行仓库里准备好的脚本：`.\tests\02-git-setup.ps1`（完成 init → commit → tag 并打印后续 push 步骤；若被执行策略拦截，先运行 `Set-ExecutionPolicy -Scope Process Bypass`）。

### 环境限制说明（本次真实遇到，已写入报告第 4 节）

- 本机**未安装 `gh`（GitHub CLI）**，因此创建仓库必须手动在网页完成。
- DSH 的文件沙箱策略为 `workspace-write`：AI 只能改工作区内的文件，**默认无法执行 `git` 子进程**（报错原文 `Program 'git.exe' failed to run: Access is denied` / `[sandbox: file access denied under workspace-write mode]`）。本次是在我明确授权升级权限后，才由 DSH 完成 `git init / add / commit / tag` 的。这本身就是一次「保持批判、看清楚再同意」的实践。

```bash
git clone https://github.com/thinhvannghiem8252-rgb/assignment-zero.git
cd assignment-zero
git tag -l          # 应看到 assignment-zero
```

> 说明：报告正文为中文。如课程要求英文，`report.md` 的结构可直接对应翻译，无需改动结论。
