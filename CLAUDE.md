# llamaRuns 开发归档

llama.cpp（llama-server / llama-cli）的 Web 管理面板。Go 单文件程序，前端内嵌，无 cgo，支持 Windows / Linux / macOS / Android(Termux)。本文档记录架构、约定与需求演进，修改功能前先读这里；用户使用说明见 README.md，原始需求见 des.txt。

## 构建与测试

```bash
go vet ./... && go test ./...          # 单元测试在 main_test.go
node --check web/app.js                # 前端语法检查（无构建步骤）
go build -o llamaRuns .                # 本机构建
./build.sh                             # 交叉编译全部平台到 dist/llamaRuns-<os>-<arch>[.exe]
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o dist/llamaRuns-windows-amd64.exe .
```

- 必须保持 `CGO_ENABLED=0` 可编译（7 个目标：windows/amd64、windows/arm64、linux/amd64、linux/arm64、darwin/amd64、darwin/arm64、android/arm64）。改动平台相关代码后用 `GOOS=windows go vet ./...`、`GOOS=darwin go vet ./...` 检查。
- 界面验证：用假的 llama-server 脚本（响应 `--version`、`--list-devices`，并在 `--port` 上提供 `/health`）配合 agent-browser 截图。

### 测试安全约定（重要）

- 用户在 Windows 上直接运行 `dist/` 下的 exe，监听默认 `127.0.0.1:8686`，配置为 `dist/config.json`。WSL 与 Windows 共享 localhost 端口。
- 测试一律用独立端口（如 8699 / 18686）和临时目录的 `-config`，先确认 8686 是否被占用；**绝不能向用户实例发 PUT 请求**（曾经覆盖过用户配置）。
- 用户正在运行的 exe 会被锁定，不能覆盖；新版输出为另一个文件名并告知用户替换。
- 结束测试进程只按 PID 或用 `timeout`；不要用 `taskkill /IM`（会误杀用户进程），也不要用 `pkill -f <含命令文本的模式>`（会匹配执行它的 shell 自身）。

## 文件职责

| 文件 | 职责 |
|---|---|
| `main.go` | 入口：`-addr`（默认 127.0.0.1:8686）、`-config`（默认 exe 同目录 config.json）；先监听再打印启动信息；收到信号时停止所有实例 |
| `config.go` | `Params`（全部启动参数，指针=未设置）、`Config`、`LastRun`、`FlexStr`；`merge` 用 JSON 往返实现覆盖；`defaultParams()` 内置默认；`ConfigStore` 原子写文件 |
| `models.go` | 扫描模型目录（两级）、分片合并、mmproj 识别；`BaseName`/`Quant` 量化后缀识别；`GroupModels` 分组 |
| `process.go` | 日志环形缓冲 + 订阅；`argSpecs` 表驱动生成命令行；`BuildArgs`/`RunOpt`；`ServerBinary`/`CLIBinary`；实例管理（启动、就绪探测 `/health`、停止、端口分配）；`ProbeServer`（`--version`、`--list-devices`）；跨平台引号 `quoteCmd` |
| `netpath.go` / `netpath_windows.go` / `netpath_other.go` | 共享目录：`parseNetLoc` 识别 `\\主机\共享`、`//`、`smb://`、`nfs://`、`主机:/路径`；`ResolveDir` 在 Windows 转 UNC，其它系统按挂载表（/proc/mounts、gvfs、macOS `mount`，缓存 5 秒）最长前缀匹配本地挂载点；`netRoots` 选择器网络位置；`withTimeout` 限时；Windows 用 `GetDriveTypeW` 识别网络驱动器、`NetShareEnum` 列共享 |
| `proc_windows.go` / `proc_other.go` | `prepareCmd`：Windows 隐藏子进程控制台窗口 |
| `terminal_windows.go` / `terminal_other.go` | `OpenTerminal`：Windows 优先 `wt.exe new-tab`，否则 `CREATE_NEW_CONSOLE` 的 PowerShell；macOS osascript 调用 Terminal；Linux 依次尝试常见终端；WSL 借助 wt.exe；Android 不支持 |
| `sysinfo.go` | `SysMonitor` 后台约每 2 秒采样：CPU/内存/交换/温度、GPU（nvidia-smi → rocm-smi → amdgpu sysfs）、实例进程 RSS/CPU；保留 90 个历史点；`hostInfo` 静态主机信息；`nvidiaCUDA` 解析驱动支持的 CUDA 版本 |
| `modelinfo.go` | 模型介绍：按关键字在 HF / ModelScope 搜索（优先 GGUF 过滤），评分选仓库，拉 README；推荐参数提取（README 正则 → base_model README → generation_config.json）；HTTP 客户端按站点选代理（`proxyFor`：GitHub 用 `githubProxy`→`proxy`，HF 用 `proxy`，其它仅 `proxyAll` 时用）；结果缓存在 `cache/info/<组ID>_<源>.json` |
| `update.go` | llama.cpp 更新：`parseBuild` 解析构建号（新版 `--version` 为 `1.0.0-dev (build N, …)`，旧版 `N (commit)`）；`detectBackend` 按目录文件识别包类型，`pickUpdateAsset` 选更新包（安装记录 `Config.Installed` 优先，CUDA 保持主版本），`cudaDeps` 缺运行库时附带 cudart；`Updater` 后台任务：下载（GitHub 代理；配置 `githubMirror` 且有 sha256 时先走镜像，失败/校验不过改直连，无 sha256 不用镜像；sha256 校验、60 秒无数据中断；断点续传：未完成部分存为 `.part` + `.part.meta`（名称|大小|digest），中断后同次更新自动重试 3 次并以 Range 续传，取消/重启后再次更新也接着下载，服务器不支持 Range 时从头下载，校验失败丢弃；每次更新开始时清理缓存目录中不属于本次的旧文件）→ 解压到 `<程序目录>/.llamaRuns-new` → `StopByDir` 停止实例 → 重命名替换（原文件移到 `.llamaRuns-old`）→ `ProbeServer` 验证，失败 `rollback` → `Relaunch` 原端口重启 |
| `guide.go` | 引导：`detectGPUs` 识别显卡厂商；拉取 GitHub 最新含二进制包的 release（缓存 30 分钟，走 GitHub 代理设置）；`recommendAssets` 按系统/架构/厂商/CUDA 版本推荐下载包 |
| `gguf.go` | 纯 Go 读取 GGUF 文件头（元数据 + 张量信息，跳过词表等数组），张量大小按相邻偏移之差计算（无需量化类型表）；`LoadModelArch` 合并分片，得出层数、训练上下文、每 token KV 字节（分 K/V，支持逐层 head_count_kv、MLA）、每层/专家/词嵌入/输出层字节；`CachedModelArch` 按路径+大小+修改时间缓存 |
| `recommend.go` | 推荐配置：`RecommendHW` 按预算（显存扣 max(768MiB,6%)，内存扣 max(2GiB,15%)）依次尝试 全部 GPU → MoE `-ncmoe N`/`-cmoe` → 部分层 `-ngl N` → 纯 CPU，上下文在 32K 起的阶梯中取最大可放下（f16 与 q8_0 取更长者），输出参数、占用明细、原因与风险提示；按内存带宽估算生成速度（每 token 读取 CPU 上的权重，MoE 专家按激活比例，CPU 有效带宽 65%、统一内存 GPU 75%；独立显卡部分不估算，CPU+GPU 混合时结果为上限），低于 3 token/s 时提示；`handleRecommend` 复用 `plan` 选程序并生成命令 |
| `memspec.go` | 本机内存规格检测（`sync.OnceValue` 缓存）：Windows `Win32_PhysicalMemory`（SMBIOS 类型码 24/26/34…、配置频率取最低）、Linux `dmidecode -t 17`（需 root，取不到留空）、macOS 按芯片型号查 `appleBW` 带宽表；通道数按内存条数推测；`fixMTs` 纠正部分机器（常见 DDR5）把时钟频率 MHz 当作 MT/s 报告的问题（低于该类型最低速率或标称≥2×配置时乘 2） |
| `sysproxy.go` / `sysproxy_windows.go` / `sysproxy_other.go` | 系统代理：所有 HTTP 客户端未配置代理时用 `autoProxy`（环境变量优先，其次 Windows 注册表 Internet Settings `ProxyEnable/ProxyServer` 或 macOS `scutil --proxy`，缓存 30 秒）；`EffectiveProxy` 说明实际代理来源 |
| `nettest.go` | `POST /api/update/test`：用界面上未保存的代理/镜像测试 GitHub API（含剩余请求次数）、发布包下载与镜像下载速度；`netErrText` 把常见网络错误转成中文说明 |
| `speed.go` | 实例实时 token 速度：`speedMeter.feed` 解析日志（launch_slot_ 开始、prompt processing 进度行、prompt eval / eval 最终统计、slot release 结束）；生成期间 `pollSlots` 每秒查询 `/slots` 的 `n_decoded`（兼容 next_token 对象/数组、旧版 state），按增量指数平滑算生成速度，接口 404/501 时停止轮询，设置 `noLiveSpeed` 时不查询（即时生效）；`Manager.List` 填充 `Instance.Speed` |
| `server.go` | 路由与处理；`plan` 汇总一次启动所需的一切（版本、运行方式、视觉、程序路径、参数、上次选择）；目录浏览 `listDir`；日志 SSE |
| `web/index.html` `web/app.js` `web/style.css` | 原生 JS 单页，`//go:embed web` 内嵌；Markdown 渲染按需从 jsdelivr 加载 marked + DOMPurify（加载失败退回纯文本） |
| `update_test.go` | 断点续传（续传、元数据不符、不支持 Range、中途断开重试、校验失败丢弃；需排在 sysproxy_test 之后）、构建号解析、更新包选择与 cudart 依赖、解压路径、解压/替换/回滚、代理选择 |
| `recommend_test.go` | 合成 GGUF（含分片、逐层 KV）解析；各硬件场景的推荐方案 |
| `speed_test.go` | 速度日志解析、/slots 解析 |
| `main_test.go` | 量化识别、分组、推荐参数提取、参数切分、参数优先级、命令生成、下载包推荐、CUDA 版本选择 |

## 核心概念

### 模型组
- 扫描规则：`目录/*.gguf` 与 `目录/子目录/*.gguf`；文件名含 `mmproj` 的是视觉投影文件，不作为模型，挂到同目录模型上；`-00001-of-0000N.gguf` 分片合并为一项（大小累加）。
- 目录先经 `ResolveDir` 解析（网络路径 → UNC / 挂载点）；各目录并行扫描，单目录限时 10 秒（`scanTimeout`），同目录并发请求共享一次扫描，超时后不重复发起；每次扫描的 `DirStatus`（实际路径、是否网络、模型数、错误）存于 `App.dirSt`。
- 分组：子目录下的所有模型为一组（组名=子目录名）；根目录下按 `BaseName`（去量化/分片后缀）同名归组。单个模型的组显示完整文件名。
- `Group.Key`：子目录绝对路径，或 `root|basename小写`；`Group.ID = sha1(Key)[:12]`。**参数、上次启动记录、实例 ID、介绍缓存都以组为单位**。

### 参数
- 优先级：模型组参数 `Config.Models[groupKey]` → 全局参数 `Config.Global` → `defaultParams()`（mode=gpu、ngl=auto、ctx=4096、host=127.0.0.1、port=0 自动、fa=auto、jinja=true）。
- **新增一个参数的步骤**：① `config.go` 的 `Params` 加字段（指针 + json 名）；② `process.go` 的 `argSpecs` 加映射（`argVal`/`argTrue`/`argFalse`，`gpu:true` 表示 CPU 方式跳过，`server:true` 表示 llama-cli 跳过，`vision:true` 表示未启用视觉（无 `--mmproj`）时跳过）；③ `web/app.js` 的 `FIELDS` 加表单项（放到对应 `sec` 分区；`label` 只写中文名，命令行写在 `flag`/`flagOff`，单位写 `unit`，`hint` 写“是什么、有什么影响”，`tip` 写“怎么填”（反引号内显示为代码），常用参数加 `common: true`，需要快速选择时加 `presets: [[值, 显示文字], …]`，点击填入、再点清空）；④ 如需在 `main_test.go` 的 `TestBuildArgs` 中覆盖；⑤ 与其它参数冲突（设置后另一项不生效或启动失败）时，在 `web/app.js` 的 `CONFLICTS` 中加规则（只在前端处理）。
- `BuildArgs` 通过 JSON（`UseNumber`，避免大整数变科学计数法）遍历 `argSpecs`；CPU 方式且用的是 GPU 版程序时追加 `-ngl 0 --device none`（仅当程序支持 `--device`）；视觉时追加 `--mmproj`；服务端追加 `-a/--host/--port`；最后追加参数中的附加参数与本次附加参数（`SplitArgs` 支持引号）。
- `-ngl` 为 `FlexStr`（兼容旧配置中的数字）；`-fa` 选 `none` 表示不传递（兼容旧版 llama.cpp）。
- 参数冲突：前端 `CONFLICTS`（`applyConflicts`）按顺序计算，冲突时把目标参数整项或部分选项锁定、显示原因，原值暂存于 `data-stash`，冲突解除后恢复；已锁定的参数在后续规则中视为未设置，避免互相锁死。冲突只在前端处理，后端按配置原样生成命令。现有规则：`-ngl` 指定数值 → `-fit on`/`-fitt`/`-fitc` 无效；`-fit off` → `-fitt`/`-fitc` 无效；`-c` > 0 → `-fitc` 无效；`-ncmoe` 与 `-cmoe` 二选一；`-sm none` → `-ts` 无效；量化 `-ctv` ↔ `-fa off`；`-rea off` → `--reasoning-budget`；`--no-jinja` → `--chat-template-kwargs`。

### 程序选择（CPU/GPU 版）
- `serverPathGpu`（留空则用 PATH 中的 llama-server）与 `serverPathCpu`，可填文件或目录（`ResolveServerPath` 会在目录中找 llama-server[.exe]）。旧字段 `llamaServerPath` 读取时迁移到 GPU 路径。
- 实际运行方式 = 本次选择 / 上次选择 / 参数 mode；GPU 版程序 `--list-devices` 无设备时强制 CPU（`gpuOk=false`）。
- CPU 方式优先用 CPU 版；未配置 CPU 版时用 GPU 版并禁用 GPU。llama-cli 取与所用 llama-server 同目录的文件。

### 启动流程
`POST /api/groups/{id}/start` → `plan()` → `Manager.Start()`：非多开先停其它实例 → 分配端口（`basePort` 起找空闲）→ 启动进程，stdout/stderr 按 `\r`/`\n` 切行写入环形缓冲 → 每秒探测 `/health`，200 即 running → 保存 `LastRun`（版本、运行方式、视觉、mmproj、附加参数）。停止：Windows 直接 Kill，其它系统先 SIGINT，8 秒后 Kill。

### 日志
服务端每实例只保留 `maxLogLines` 行；SSE 先发历史，再每 200ms 批量推送；前端 DOM 同样只保留 N 行。

### 模型介绍与推荐参数
- 关键字：组内第一个版本的 `BaseName` → 子目录名（去 -GGUF）→ 去掉最后一段。先带 GGUF 过滤搜索（HF `filter=gguf`，ModelScope `Criterion libraries contains gguf`），全部无结果再放宽。
- 评分：名称等于关键字(+GGUF) 100、包含 50、组织名是关键字前缀 20、含 gguf 10、下载量对数。
- 推荐参数键与 `Params` 的 JSON 名一致（temp/topP/topK/minP/presencePenalty/repeatPenalty/ctxSize），前端“应用”即合并进组参数。

### 引导推荐
- 厂商检测：nvidia-smi；Windows 用 `Win32_VideoController`；Linux/Android 用 `/sys/class/drm/card*/device/vendor`（0x10de/0x1002/0x8086）与 `/sys/class/kgsl`（Adreno）；Apple Silicon 视为 Metal。
- CUDA：选不超过驱动支持版本的最高包；都超过时选同主版本最低的并提示兼容性；Windows/Linux CUDA 包同时推荐同版本 `cudart-*`。
- 资产名形如 `llama-b<N>-bin-win-cuda-12.4-x64.zip`、`llama-b<N>-bin-ubuntu-x64.tar.gz`、`cudart-llama-bin-win-cuda-12.4-x64.zip`；上游改名时需同步 `recommendAssets` 的正则与 `TestRecommendAssets`。

## HTTP 接口

| 方法 路径 | 说明 |
|---|---|
| `GET/PUT /api/config` | 读取（含 defaults、os）/ 保存设置（保留 models、lastRun） |
| `GET /api/server?refresh=1` | GPU/CPU 版程序探测结果与 `gpuOk` |
| `GET /api/fs?path=&files=1` | 目录浏览（dirs、files、roots：本地盘符 / `/` / 用户目录，net：网络位置，volume：卷名；Windows 下 `\\主机` 列出共享） |
| `GET /api/dirs?cached=1` | 模型目录状态（cached=1 取最近一次扫描结果，否则重新扫描） |
| `GET /api/groups` | 模型组列表（含 hasParams、lastVariant） |
| `GET/PUT /api/groups/{id}/params` | 组参数（GET 同时返回继承值 inherit） |
| `GET /api/groups/{id}/run` | 启动框默认值（上次版本、运行方式、视觉、附加参数、gpuOk） |
| `POST /api/groups/{id}/command` | 生成 llama-server 与 llama-cli 命令（body：variant/mode/vision/mmproj/extra） |
| `POST /api/groups/{id}/start` | 启动 |
| `POST /api/groups/{id}/terminal` | 在新终端运行 llama-cli |
| `GET /api/memspec` | 本机内存规格（type、speed MT/s、modules、channels、Apple 芯片 chip/bw） |
| `GET /api/groups/{id}/arch?variant=` | 模型结构（`ModelArch`，含 kPerToken/vPerToken）与模型信息，供前端实时估算 KV 缓存 |
| `POST /api/groups/{id}/recommend` | 推荐配置（body：variant、ramGB、vramGB、unified、ctx、users、vision、memBW GB/s、memName）→ result（plan/summary/params/reasons/warnings/mem）、arch、command |
| `GET /api/groups/{id}/info?source=hf\|ms&repo=&refresh=1` | 模型介绍与推荐参数 |
| `GET /api/instances`、`POST /api/instances/{id}/stop`、`DELETE /api/instances/{id}` | 实例列表 / 停止 / 移除 |
| `GET /api/instances/{id}/logs` | 日志 SSE |
| `GET /api/stats`、`GET /api/stats/history`、`GET /api/host` | 实时状态 / 采样历史 / 主机信息 |
| `GET /api/guide?refresh=1` | 引导信息（系统、显卡、CUDA、release、推荐包、配置状态） |
| `GET /api/update?refresh=1` | 更新检测：最新 release、每个程序（gpu/cpu）的当前构建号、是否可更新及原因、推荐包、可选包、当前任务 |
| `POST /api/update` | 开始更新（body：`targets:["gpu","cpu"]`，`assets:{gpu:"包名"}` 可指定包） |
| `POST /api/update/test` | 测试 GitHub 连接（body：proxy、mirror，未保存的值）→ 实际代理及来源、API / 下载 / 镜像结果 |
| `GET /api/update/status`、`POST /api/update/cancel` | 更新任务进度（下载字节、步骤、日志）/ 取消 |

## 前端结构（web/app.js）

按注释分节：工具函数与 `api()` → `FIELDS` 参数定义（`sec` 分区 + 字段 `hint` 说明）与 `renderFields/collectFields` → KV 缓存估算（`CT_BYTES` 每值字节、`loadArch` 缓存、`kvCalc`/`kvHTML`、`setupKV` 挂到表单“上下文长度”后的 `.kv-est`，表单输入时经 `container._kv` 重算；全局设置可选模型 `kvGlobalSel`）→ 通用对话框 `openDialog` → 目录/文件选择器 `pickPath`（面包屑、位置/最近使用、筛选、双击确定）→ 标签页 → 系统状态（曲线数据来自服务端历史，按实际时间铺满）→ 模型组列表（`<details>` 折叠，展开状态存于 `state.openGroups`）→ 启动/命令对话框 `runDialog` → 参数对话框 → 推荐配置（`recGroups`/`recFillHw`/`recRun`/`renderRec`，内存规格 `MEM_SPECS`（具体规格如 DDR4-3200，不单独填频率；检测到列表外速率时 `selectMemSpec` 追加“本机检测”项）/`APPLE_CHIPS` 与 `recMemCalc` 带宽 = MT/s × 8 × 通道，模型列表“推荐配置”按钮经 `openRec` 跳转）→ 模型介绍 → 运行实例与日志 SSE（`speedHTML` 显示实时速度：处理提示进度与速度 / 生成速度 / 空闲时上次统计，`pollSpeed` 有实例运行时每秒只刷新速度行；运行中的实例卡片 `accessHTML` 显示接入信息：接口地址 `/v1`、模型名（参数中的 `-a` 别名）、API Key，均可复制）→ 日志诊断（`LOG_RULES` 识别上下文不足 / 显存不足 / 显卡计算出错崩溃（CUDA error、failed to launch、Vulkan DeviceLost）/ -fit 无效 / 参数不支持 / 超训练长度 / 图片 token 建议，`buildHint` 结合 `loadArch` KV 估算与 `memRoom` 显存内存余量给出建议值，`applyHintPatch` 合并写入模型参数并重启（补丁值为 undefined 表示清除，该参数来自全局时一并从全局移除）；只在前端处理当前查看的实例）→ 设置 → llama.cpp 更新（`checkUpdate`/`startUpdate`/`pollUpdate`，顶部 `#updBar` 提示与进度）→ 引导 `loadGuide` → 初始化（末尾 `autoCheckUpdate`）（未找到程序或无模型目录时自动打开引导页）。

轮询：状态 2 秒、实例 3 秒、有实例运行时速度 1 秒；本地存储仅用于记住标签页、介绍来源、最近目录。

## 配置文件（config.json）

`serverPathGpu`、`serverPathCpu`、`modelDirs[]`、`allowMulti`、`noLiveSpeed`（不查询 /slots，生成中不显示实时速度）、`maxLogLines`（默认 1000）、`basePort`（默认 8080）、`hfEndpoint`、`proxy`（http/https/socks5）、`proxyAll`（false=仅 HF/GitHub 走代理）、`githubProxy`（GitHub 专用代理，空则用 `proxy`，再空则跟随系统代理）、`githubMirror`（GitHub 下载镜像，前缀或含 `{url}` 的模板）、`autoUpdate`（检测到新版本自动更新）、`installed`（程序目录 → 更新安装的包名去构建号，`UpdateSettings` 时保留）、`global`（Params）、`models`（组 Key → Params）、`lastRun`（组 Key → LastRun）。

## 约定

- 界面文字、注释、错误信息使用中文；代码风格与现有文件一致，注释密度适中。
- 不引入前端构建工具与框架；不引入 cgo 依赖。
- 面板可启动任意进程，默认只监听 127.0.0.1；渲染外部 README 必须经过 DOMPurify。
- 引导/介绍依赖外网（GitHub、HF、ModelScope），失败时要给出可操作的提示（配置代理 / 手动链接）。

## 需求归档（按轮次）

1. **初版**：Web 面板启动 llama-server（路径可配，默认 PATH）；常用参数表单 + 启动时附加参数；多模型目录自动扫描；从 ModelScope/HF 获取模型介绍；输出同步显示且限制行数；默认单开、可多开；参数优先级 模型→全局；CPU/GPU 运行，无 GPU 时屏蔽；显示 CPU/GPU/内存占用与温度；多平台。
2. **路径与分组**：目录选择方式配置路径；区分 CPU/GPU 版 llama-server 路径；生成 llama-cli 完整命令；从模型页面提取推荐参数；显示 nvidia-smi / AMD 显卡信息；视觉模型（mmproj）启动时可选；同一模型多版本可选且默认上次；HF 代理；子目录多规格模型折叠展示。
3. **引导与体验**：模型介绍只找 GGUF 版本；有 GPU 时启动可选运行方式；llama-cli 可直接在终端运行（Windows 优先 Windows Terminal）；美化文件选择器；显卡信息只提取主要部分，与顶部状态合并为独立的系统状态页；新增引导页按系统/显卡推荐下载 llama.cpp release；`-ngl` 参考配置（显存充裕 999，紧张用 auto + `-fit on` + `--fit-target`）；参照 server README 完善参数。
4. **细节修正**：系统状态曲线显示异常（改为服务端历史 + 网格 + 按实际时间铺满）；为每个参数补充作用说明。
5. **归档与改名**：项目更名为 llamaRuns，新增本归档文档。
6. **共享目录**：模型目录支持 SMB / NFS 等共享路径（Windows UNC 与网络驱动器；Linux/macOS 匹配已挂载位置）；扫描限时并在设置页 / 模型页提示不可用目录；选择器显示网络位置、可浏览服务器共享。
7. **自动更新**：打开页面检测一次 / 手动检测 llama.cpp 新版本，一键或自动下载替换程序并重启运行中的实例；GitHub 访问可单独配置代理。
8. **参数说明与推荐配置**：参数说明改为“作用 / 怎么填”两段并标出命令行参数、单位与常用标记，支持搜索与只看常用，已修改项高亮；全局设置新增推荐配置：填内存、显存、选模型，读取 GGUF 结构估算占用，生成最适合硬件的 llama-server 命令及原因说明，可写入模型参数。内存选择具体规格（如 DDR4-2400、DDR5-5600、LPDDR5X-8533、Apple 芯片）与通道，换算带宽用于估算生成速度与给出提升建议。
9. **内存频率与更新代理**：修正 Windows 把 DDR5 时钟频率当传输率报告导致带宽减半；内存规格改为直接选具体规格（不再单独填频率，带宽由规格与通道得出）；GitHub 代理移到“llama.cpp 更新”中，新增下载镜像（仅用于带 sha256 的包，失败直连）与“测试连接”；代理留空时跟随系统代理（Clash / v2rayN 系统代理模式）；引导页在设置镜像时提供镜像下载链接。
10. **视觉参数与 KV 估算**：新增“图片最多/最少 token”（`--image-max-tokens`/`--image-min-tokens`，仅启用视觉时传递），解决大图 token 超出上下文；全局参数与模型参数的“上下文长度”下方按当前配置实时估算 KV 缓存占用（K/V 大小、位置、各精度对比、并发与图片容量提示）；上下文长度（输入）与最大回复长度 `-n`（输出）提供 4K~256K 快速选择；冲突参数自动锁定为不可设置并说明原因（解除后恢复）。
11. **日志诊断**：运行实例日志上方自动识别常见错误/警告（请求超出上下文、显存不足、-fit 未生效、参数不被支持、超过训练长度、Qwen-VL 图片 token 建议），按模型结构与当前显存/内存余量算出建议参数（如上下文取整到常用值并留 20% 给回复、放不下时改 q8_0 或 KV 放内存），一键写入模型参数并重启。
12. **显卡崩溃诊断**：处理请求时 CUDA error / failed to launch on the GPU 导致崩溃（0xc0000409），诊断给出原因（视觉编码大图、显存余量、驱动/TDR）与一键修复（图片最多 1024 并取消最少限制、视觉编码改用 CPU、-ub 256）；新增参数「视觉编码放显存」（关闭时 `--no-mmproj-offload`，仅 GPU 方式且启用视觉时传递）。
13. **接入信息**：运行实例卡片显示 AI 工具接入所需的接口地址、模型名（`-a` 别名）、API Key（掩码显示），一键复制。
14. **实时 token 速度**：运行实例卡片显示处理提示（预填充）的进度与速度、生成中的实时速度（查询 `/slots`），空闲时显示上次请求的生成/提示速度与 token 数，每秒刷新；设置中可关闭“生成中显示实时速度”（不再查询 /slots）。
15. **更新断点续传**：llama.cpp 更新下载中断（网络断开、取消、面板重启）后不再从头下载，保留已下载部分并用 HTTP Range 续传，同次更新内自动重试。

## 已知限制

- 温度：Windows 通常需管理员权限；macOS 纯 Go 构建取不到 CPU 温度与 GPU 占用；Windows 的“交换”显示的是提交内存。
- AMD 显卡监控仅 Linux（rocm-smi / sysfs）；Windows AMD 无监控数据。
- 在终端运行 llama-cli 只在面板所在机器上生效；Android 不支持。
- Linux/macOS 不会自动挂载共享（需要凭据与 root 权限），只匹配已挂载的；主机名与挂载时写法（IP / 域名）不同则匹配不到，需直接填挂载点。
- 更新只替换/新增文件，不删除旧包独有的文件（如从 CUDA 版换成 CPU 版后 `ggml-cuda` 仍在目录中）；切换包类型建议用新目录。更新依赖 `api.github.com`（未认证每小时 60 次，检测结果缓存 30 分钟）。
- 推荐配置是估算：速度只按内存/统一内存带宽估算，不知道独立显卡的显存带宽；Linux 普通用户读不到内存规格（dmidecode 需 root），需手动选择；滑动窗口（SWA）、循环/混合注意力层按全量 KV 计（偏保守）；计算缓冲按 `-ub 512` + Flash Attention 估算；多卡按显存总和计算，未生成 `-ts`。
- KV 估算按全部 KV 层满上下文计算：滑动窗口层、`-np` 下的 `--kv-unified`、上下文按 256 对齐等未细分；不含计算缓冲与视觉投影模型。
- Windows 生成的命令为 PowerShell 格式（`& "路径" ...`），cmd 中需去掉开头的 `& `。
