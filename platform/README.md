# SceneSeek 标注工作台

朋友通过邀请链接提交原片、中文查询和正确的起止位置。管理员可以查看、改标、审核和导出。工作台使用 Node.js 内置 SQLite，原片保存在私有目录，提交者凭邀请访问自己的上传状态。

## 本机启动

使用 Node.js 24、FFmpeg 和 `zip`。本工作区优先复用 `.runtime/quality-review/ffmpeg/ffmpeg`，也可以把系统 FFmpeg 的路径放在 `SCENESEEK_FFMPEG` 中。

从 SceneSeek 根目录启动。

```bash
node platform/server.mjs
```

接收后台位于 [本机工作台](http://127.0.0.1:8765/admin)。首次启动会把随机管理员口令写入终端提示的本地文件。默认文件位于 `.runtime/annotation-platform/admin-code.txt`。口令文件与邀请链接分别保管。

1. 管理员登录，打开「邀请管理」，填写邀请名称并选择中文或 English，然后复制生成的链接。
2. 提交者打开链接，选取本地视频并按页面语言输入查询。视频下方的两个滑块或时间输入框用于设置起止位置，调整后点「添加时间段」。一条查询可以添加多个区间，也可以明确勾选无匹配。
3. 提交者确认素材可以用于训练，再点击提交。网络中断时，在相同浏览器选择同一原片和相同标注可继续上传。
4. 管理员刷新列表，按区间预览并检查标注。保存修改、审核通过后，点击「导出已通过样本」。

英文邀请的查询在服务端用量化 OPUS-MT 翻译成简体中文。审核页保留英文原文，管理员可以修订译文。待补充中文的英文查询须填写译文才能审核通过。线上容器在构建时固定模型版本和文件校验值，推理时直接读取镜像中的权重。自行运行服务时可配 `SCENESEEK_TRANSLATION_MODEL` 和 `SCENESEEK_TRANSLATION_PYTHON`，分别指向模型目录及装有 CTranslate2 和 SentencePiece 的 Python。 [原始模型](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh) · [量化权重](https://huggingface.co/Zoowr/opus-mt-en-zh-ct2-int8/tree/ab1bacf09e2b2666025328d0dbf109503df2cf95)

## 数据导出

ZIP 中的 `videos/` 保存原片，同一份原片的字节哈希相同，导出包只收录一次。每条查询在 `manifest.jsonl` 和 `cases.json` 中有一行或一条记录，包含原片相对路径、查询、毫秒区间、训练授权时间和按原片内容生成的 `group_id`。英文提交的 `query` 使用审核后的中文，`query_original` 保留英文。`manifest.json` 记录批次 ID、生成时间和数量。提交无匹配时 `expected_ms` 为空数组。

解压后，已有的电脑离线检索评测可以读取批次中的 `cases.json`。运行前按项目根目录 README 启动本机推理模型。

```bash
.venv/bin/python -m benchmark.run --cases "/路径/批次/cases.json" --output ".runtime/annotation-platform/bench-output.json"
```

## 供异地朋友使用

需要在管理电脑关机时仍能收件，可使用[持续在线部署配置](deploy/README.md)。

也可将此目录作为 Railway 服务根目录部署。先给服务生成 HTTPS 域名，配置容器目标端口 `8080`，挂载持久卷（如 `/data`），再部署当前目录里的 `Dockerfile`。应用直接使用 Railway 提供的域名和卷路径。公网入口仅供提交。管理员通过 Railway SSH 转发容器的 `127.0.0.1:8765` 到本机空闲端口后访问后台，首次登录口令保存在持久卷中的 `admin-code.txt`。

当前实例默认绑定到 `127.0.0.1`。供异地使用需要一台可通过 HTTPS 访问的主机和持久化存储，反向代理把 HTTPS 请求转发到工作台。将 `SCENESEEK_PUBLIC_URL` 设置为实际 HTTPS 入口，平台会用该地址生成邀请链接。若反向代理同时提供 HTTPS 管理后台，管理员会话会使用 Secure 属性。工作台可由你选定的服务托管，视频与标注存放在同一台服务的私有持久卷。

在同一个可互通的 Wi‑Fi 上，用 `SCENESEEK_PLATFORM_LAN_IP` 指定电脑的内网 IPv4 地址并重启服务。电脑继续通过本机地址管理，手机使用后台新生成的内网邀请链接提交。原来带 `127.0.0.1` 的链接可以替换主机地址并保留完整的邀请码。

使用 HTTPS 隧道临时进行跨网试验时，可以把隧道接到本机的单独提交端口，例如 `8766`。同时设置 `SCENESEEK_PUBLIC_SUBMIT_PORT=8766` 和隧道分配的 `SCENESEEK_PUBLIC_URL`，主服务仍由电脑通过 `127.0.0.1:8765/admin` 管理。转发请求的 Host 应保留邀请链接中的公网主机名。试验结束后关闭隧道。

| 配置 | 含义 |
| --- | --- |
| `SCENESEEK_PLATFORM_DATA` | SQLite、视频和管理员口令的持久化目录 |
| `SCENESEEK_PLATFORM_BIND` | 服务监听地址，默认 `127.0.0.1` |
| `SCENESEEK_PLATFORM_PORT` | 服务端口，默认 `8765` |
| `SCENESEEK_PLATFORM_LAN_IP` | 本机试用时可指定内网 IPv4，手机通过该地址提交 |
| `SCENESEEK_PUBLIC_URL` | 正式 HTTPS 入口，仅填写协议与域名 |
| `SCENESEEK_PUBLIC_SUBMIT_PORT` | 供 HTTPS 隧道或反向代理访问的本机提交端口 |
| `SCENESEEK_ADMIN_CODE` | 可选的管理员口令，至少 12 字符 |
| `SCENESEEK_MAX_VIDEO_BYTES` | 单条视频大小上限，默认 256 MiB |
| `SCENESEEK_FFMPEG` | 系统 FFmpeg 可执行文件路径 |

导出后由管理员决定用哪一批数据训练。测试入口使用隔离的临时目录和自动生成的合成视频。

```bash
node --test platform/test.mjs
SCENESEEK_TEST_PUBLIC=1 node --test platform/test.mjs
```
