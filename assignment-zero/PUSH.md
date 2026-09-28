# 提交指引（PUSH.md）

本地仓库已完成：`main` 分支首次提交 + 已打 tag `assignment-zero`。

```text
commit 550b778  Assignment 0: build a personal AI collaboration workflow with DeepSeek Harness
tag    assignment-zero  Assignment 0 final submission
```

**有两条提交路线，选一条即可：**

| 路线 | 远程仓库 | 适合 |
| --- | --- | --- |
| **A（推荐）** | 已有的 `homework` 仓库，作业放子目录 `assignment-zero/` | 一次建库、多份作业归档，本课程后续 Assignment 都往这里放 |
| B | 新建一个 `assignment-zero` 仓库 | 每次作业一个独立仓库 |

路线 A 的操作见下一节；路线 B 见「路线 B」。

## 路线 A：提交到你已有的 homework 仓库

你已经有 <https://github.com/thinhvannghiem8252-rgb/homework>，直接把作业作为子目录放进去：

```powershell
cd $env:TEMP
# 脚本在 DSH 工作区里，先复制出来再用（也可直接给完整路径）
Set-ExecutionPolicy -Scope Process Bypass      # 若被执行策略拦截
& "C:\Users\yang\Documents\deepseek-harness\default-workspace\scripts\upload-to-homework.ps1" -Push
```

脚本会依次做四件事（纯 `git` + `robocopy`，不依赖 `gh`）：

1. 检查 `assignment-zero/` 下 9 个文件是否齐全，并打印各自的内容哈希；
2. 克隆/更新 `homework` 到临时目录 `%TEMP%\homework-upload`；
3. 用 `robocopy /XD .git` 把作业复制进 `assignment-zero/` 子目录（**必须排除 `.git`**，否则 git 只会记录一个子模块占位，作业文件不会真正上传）；
4. 提交、打 tag `assignment-zero`，然后 `git push origin main` + `git push origin assignment-zero`。

不想一步到位就先不加 `-Push`，脚本只准备本地并打印待执行的推送命令。

> 本脚本已用一个本地 bare 仓库端到端实测通过：远程 `main` 收到 9 个文件、`assignment-zero` 标签指向同一提交；核对过内容哈希与原始提交一致。

**手工等价命令**（如果你更想自己敲）：

```powershell
cd $env:TEMP
git clone https://github.com/thinhvannghiem8252-rgb/homework.git homework-upload
cd homework-upload

# 把作业复制进子目录（robocopy 排除 .git，避免变成子模块占位）
New-Item -ItemType Directory -Force -Path assignment-zero | Out-Null
robocopy "C:\Users\yang\Documents\deepseek-harness\default-workspace\assignment-zero" assignment-zero /E /XD .git

git add -A
git status --short          # 应看到 assignment-zero/ 下的 9 个文件，而不是一行 "assignment-zero"
git commit -m "Assignment 0: build a personal AI collaboration workflow with DeepSeek Harness"
git tag -a assignment-zero -m "Assignment 0 final submission"

git push origin main                # 若远程默认分支是 master，改成 master
git push origin assignment-zero     # tag 必须单独推，否则远程看不到
```

推送后建议在 `homework` 根目录放一个总目录 README（列出各次作业与链接），方便助教批改。

## 路线 B：新建独立的 assignment-zero 仓库

打开 <https://github.com/new>：

- Repository name：`assignment-zero`
- 可见性：Public 或 Private 都可以，但**必须能让 collaborator 访问**
- **不要**勾选 "Add a README file"、".gitignore"、"license"（否则首次 push 会冲突）

## 路线 B 步骤 2：推送

```powershell
cd C:\Users\yang\Documents\deepseek-harness\default-workspace\assignment-zero

git remote add origin https://github.com/thinhvannghiem8252-rgb/assignment-zero.git
git push -u origin main
git push origin assignment-zero
```

推送后到仓库的 **Tags** 页面确认能看到 `assignment-zero`。

> 首次 push 会要求认证。密码方式已停用，请用下列任一方式：
> - **Personal Access Token**：GitHub → Settings → Developer settings → Personal access tokens → 勾选 `repo`，把 token 当作密码粘贴。
> - **Git Credential Manager**：直接在弹窗里登录浏览器授权（本机 git 2.55 自带，通常会自动弹出）。
> - **SSH**：先配置 SSH key，再把 remote 换成 `git@github.com:thinhvannghiem8252-rgb/assignment-zero.git`。

## 路线 B 步骤 3：添加 collaborator（作业硬性要求）

仓库 → **Settings** → **Collaborators** → *Add people*，依次添加：

- `heiyue49`
- `qianwangsh`

添加后对方会收到邀请邮件，需要对方接受（这部分只能等对方操作，你无法代劳）。

## 通用：自检清单

无论走哪条路线，都可以用下面的命令确认（路径换成你实际操作的仓库）：

```powershell
git remote -v                 # 应指向 homework 或 assignment-zero
git log --oneline --decorate  # 应看到 tag: assignment-zero
git tag -n                    # assignment-zero  Assignment 0 final submission
git ls-files                  # 9 个文件全部在版本控制内
```

- [ ] 远程仓库可见，且已 push `main`（或 `master`）
- [ ] `assignment-zero` tag 已 push 到远程（`git push origin assignment-zero`）
- [ ] `heiyue49`、`qianwangsh` 已加入 collaborators（**两个仓库都要加**：若走路线 A，只需在 `homework` 上加）
- [ ] 仓库里没有 `.env` / 密钥 / 个人隐私（`.gitignore` 已生效，`.credentials.yaml` 不在仓库中）
