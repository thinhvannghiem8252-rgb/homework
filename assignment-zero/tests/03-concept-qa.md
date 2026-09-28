# 实测任务 ③：用 DSH 澄清概念（问答记录）

> 提问方式：**先要一句话结论，再要机制，最后要一个我容易混淆的近邻概念。**

## Q1. DSH 里的 profile、bundle、patch 是什么关系？

**结论**：profile 是「一个可启动的 AI 应用配置」，bundle 是预打包好的插件组合，patch 是你自己的覆盖层。

**机制**（配置树从空白根开始，按顺序叠加，后面的覆盖前面的）：

1. `dsh.profile.bundles` 中每个 bundle 自带的 patch
2. profile 自己的 `cordis.patch.yml`
3. home 级 `$DSH_HOME/cordis.patch.yml`
4. `--patch` 指定的覆盖层

**近邻概念**：`dsh <name>` 与 `dsh --profile <name>` 是同一件事（启动 `$DSH_HOME/profiles/<name>`），而 `--from-default-profile <template>` 是**创建一个新 profile** 再启动它——一个是「打开」，另一个是「新建」，两者不要混。

## Q2. 想看合并后的真实配置，该用哪个命令？

| 命令 | 看到什么 |
| --- | --- |
| `--dump-default-config` | 默认模板的配置树 |
| `--dump-config` | 所有层叠加**合并后**的实际配置树 |
| `--dump-config-schema` | 插件的 JSON Schema（描述 entry 与 patch 的形状，不是值） |

**结论**：想知道「现在到底生效了什么」用 `--dump-config`；想知道「能填什么」用 `--dump-config-schema`。

## Q3. 除了 Web GUI，还有哪些入口？

| 命令 | 用途 |
| --- | --- |
| `dsh web` | 启动 Web profile（本次作业用的就是这个，浏览器打开本地地址） |
| `dsh --profile headless "job"` | 跑一个全新会话，打印最终答案后退出——适合一次性任务 |
| `dsh --profile sdk` / `sdk-minimal` | 给 SDK 客户端提供 JSON-RPC 服务 |
| `dsh --profile acp` | 通过 ACP 协议服务自动化客户端 |
| `dsh plugin --profile <name> <pnpm args>` | 管理该 profile 的插件 |

**我的用法**：交互式开发用 `dsh web`；「跑一次就完事」的批处理用 `headless`。

## Q4. 为什么我的一条命令被系统拒绝了？

**现象原文**：

```text
Program 'dsh.cmd' failed to run: Access is denied
[sandbox: file access denied under workspace-write mode]
```

**结论**：这不是命令写错了，而是**沙箱边界**——当前文件策略为 `workspace-write`，只允许改工作区内的文件。把「被拒绝」误读成「命令有 bug」会浪费很多时间；正确做法是把它当成一条配置事实记录下来，换一条合规路径。

**我学到的**：报错信息本身就是线索。把权限策略当成工作流的一个显式参数（`workspace-write` + 审批 `ask`），比事后补救可靠得多。
