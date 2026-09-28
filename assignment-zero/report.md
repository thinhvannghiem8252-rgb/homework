# Assignment 0 报告：用 AI 学 AI

**杨炳欣 / 2023521006 / [@thinhvannghiem8252-rgb](https://github.com/thinhvannghiem8252-rgb)**
主用工具：**DeepSeek Harness（DSH）**

## 1. 选了哪些工具、为什么

| 工具 | 角色 | 理由 |
| --- | --- | --- |
| **DeepSeek Harness（`dsh` CLI + Web GUI）** | 主力 | 它不只是聊天窗口，而是能**直接读写我电脑上的文件、跑命令、操作 git 仓库**的智能体。作业要求建立「个人工作流」，关键就是让 AI 落到真实文件与真实命令上。本报告、仓库结构、commit 与 tag 都在同一会话内由它完成。 |
| **DeepSeek 网页 / App** | 轻量问答 | 手机上速查概念、看长文摘要，中文强、免费。 |
| **ChatGPT** | 第二意见 | 同一问题换模型再问，用来暴露单模型盲区（见第 4 节「意外」）。 |

我的准则：**让能动手的当主力，让只能说话的当参谋。**

## 2. 如何配置与访问

环境为 Windows + PowerShell + Node.js + git，全局安装 `@deepseek-ai/dsh`（`0.1.7-rc.2`），把作业目录当作工作区根目录后启动：

```powershell
cd C:\Users\yang\Documents\deepseek-harness\default-workspace
dsh web      # 启动 Web profile，浏览器打开 http://127.0.0.1:3080
dsh --profile headless "给 assignment-zero 打 tag"   # 一次性任务，输出答案后退出
```

三个配置关键点：① **凭据**存在 `$DSH_HOME`（`C:\Users\yang\.dsh`）的 `.credentials.yaml`，不进仓库；② **profile 与插件**在 `$DSH_HOME/profiles/web/`，用 `cordis.patch.yml` 做个人覆盖层，用 `dsh plugin --profile web <pnpm 参数>` 增删插件；③ **权限必须显式设置**——文件策略 `workspace-write`（AI 只能改工作区内的文件），审批策略 `ask`（越界操作必须问我）。第三点最容易被忽略，也最重要。

## 3. 测试了哪些任务

**① 编码：环境与仓库操作。** 让它探测本机工具链并生成可复现脚本（[tests/01-env-probe.ps1](tests/01-env-probe.ps1)、[tests/02-git-setup.ps1](tests/02-git-setup.ps1)）。结果发现本机**没装 `gh`**，于是把方案从「自动建仓库」改成「本地建库 + 我手动 push」——如果不先探测，这一步会白做。

**② 调试真实失败。** 沙箱下调用 npm 的 `dsh.cmd` 被拒绝：`Program 'dsh.cmd' failed to run: Access is denied`，并附 `[sandbox: file access denied under workspace-write mode]`。它没有反复乱试，而是把现象判为**沙箱边界**，改走只读路径（读安装目录的 README 与 `package.json`）确认了真实命令与版本号。

**③ 概念答疑。** 问「profile / bundle / patch 的叠加顺序」，得到：bundle patch → profile 的 `cordis.patch.yml` → home 级 `$DSH_HOME/cordis.patch.yml` → `--patch` 覆盖层；并区分 `--dump-config`（看生效配置）与 `--dump-config-schema`（看能填什么）。记录见 [tests/03-concept-qa.md](tests/03-concept-qa.md)。

**④ 写作：起草 → 打磨 → 让它反驳我。** 报告先由我给要点、它出初稿，再进入**审稿模式**（找无证据的说法、指出论证跳跃、删空洞赞美）。它逼我把「效率提升 10 倍」这种无法验证的话改成具体事实。记录见 [tests/04-reflection.md](tests/04-reflection.md)。

## 4. 什么有效、什么无效、什么让我意外

**有效**：① **给约束比给指令有效**——「只改第 2 节、中文、不要编造数据」远胜「帮我改好一点」；② **先跑再写**——所有结论都建立在真实命令输出上（版本号、目录结构、报错原文），报告因此没有编造内容；③ **长任务放同一会话**，它记得上下文，我不必重复背景。

**无效**：模糊提问（「帮我把作业做了」只会换来模板文字）；一次下达多个目标（写报告 + 建仓库 + 打标签，它容易只顾一头，拆成三步后顺畅）；默认它懂我的环境（不说清是 Windows PowerShell，它会给我 bash 语法）。

**意外的三点**：① 它把「做不到」当**配置问题**处理，而不是硬凑答案，还把这次拒绝变成了报告里的边界案例；② 它**敢反驳我**，指出我的数字无来源；③ 最有价值的产出不是代码而是**流程本身**——「先探测环境 → 拆任务 → 执行 → 让它审稿」这个顺序，我会继续复用。

## 5. 未来如何把 AI 融入我的学习

每个新作业都从同一套流程开始（模板见 [workflow.md](workflow.md)）；结论性问题用两个模型交叉验证，答案冲突处就是真正该回去看教材的地方；脚本、问答、报错原文一律留痕到 `tests/`，方便期末回看自己想法的变化。底线是：**AI 负责速度，我负责判断**——凡是我不愿在答辩时为之辩护的句子，就不写进报告。

> 从第一天起，学会驾驭 AI——并保持批判。
