'use strict';

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtBytes = b => {
  if (!b) return '0';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return b.toFixed(i >= 3 ? 1 : 0) + u[i];
};
const baseName = p => String(p || '').split(/[\\/]/).pop();
const lsGet = k => { try { return localStorage.getItem(k); } catch (e) { return null; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { } };

async function api(path, opt = {}) {
  const init = { method: opt.method || 'GET', headers: {} };
  if (opt.body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(opt.body);
  }
  const r = await fetch(path, init);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function toast(msg, err) {
  const t = $('#toast');
  t.textContent = msg;
  t.className = 'toast show' + (err ? ' err' : '');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.className = 'toast', err ? 5000 : 2500);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    // 非安全上下文（局域网 http）下 clipboard API 不可用
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed'; ta.style.opacity = '0';
    ($('#dlg').open ? $('#dlg') : document.body).appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  }
  toast('已复制到剪贴板');
}

const state = { config: null, defaults: {}, server: {}, groups: [], instances: [], selected: null, es: null, openGroups: new Set() };
const ALIVE = ['loading', 'running', 'stopping'];

// ---------- 参数字段定义 ----------
// 每个参数：label 中文名、flag 命令行参数、unit 单位、common 常用；
// hint 用一两句话说明“它是什么、有什么影响”，tip 说明“怎么填”（`反引号` 内的内容显示为代码）。
const CACHE_TYPES = ['f16', 'bf16', 'q8_0', 'q5_1', 'q5_0', 'q4_1', 'q4_0', 'iq4_nl', 'f32'];
const ONOFF = [['on', 'on（开启）'], ['off', 'off（关闭）']];
const FIELDS = [
  { sec: 'GPU 与显存', icon: '🎮', note: '仅 GPU 运行方式生效。启动报 out of memory（显存不足）时，优先调整这一组' },
  { k: 'mode', label: '运行方式', type: 'select', opts: [['gpu', 'GPU（显卡加速）'], ['cpu', 'CPU（仅处理器）']], gpu: true, common: true,
    hint: 'GPU 用显卡计算，速度快；CPU 只用处理器和内存，不占显存，但慢很多。',
    tip: '有独立显卡选 GPU。未检测到可用 GPU 时自动用 CPU；启动时也可临时切换。' },
  { k: 'nGpuLayers', label: 'GPU 层数', flag: '-ngl', type: 'text', common: true,
    hint: '模型由几十层组成，这里决定放多少层进显存。放进去的越多越快，放不下的层由 CPU 计算。',
    tip: '显存充裕（如 24GB 跑 8B）填 `999` 全部放入，最快且结果稳定；显存紧张填 `auto`，配合 -fit 自动计算；也可填具体层数。不确定时用上方「推荐配置」计算。' },
  { k: 'fit', label: '自动适配显存', flag: '-fit', type: 'select', opts: ONOFF,
    hint: '启动时按显卡剩余显存，自动调整你没有手动设置的参数（如 GPU 层数、上下文长度），避免显存溢出。',
    tip: '新版默认开启，一般不用改。GPU 层数填了具体数值时 -fit 不生效（只能选 off），要自动适配请把 GPU 层数设为 `auto`。' },
  { k: 'fitTarget', label: '每卡预留显存', flag: '-fitt', unit: 'MiB', type: 'text',
    hint: '-fit 计算时给每块显卡留出的空闲显存，留给桌面、浏览器等其它程序。',
    tip: '默认 `1024`。同时还要玩游戏、跑其它模型时调大；多卡可分别设置，如 `1024,2048`。' },
  { k: 'fitCtx', label: '最小上下文', flag: '-fitc', type: 'int',
    hint: '-fit 为了省显存而缩小上下文时，不会低于这个值；仍然放不下就改为减少 GPU 层数。只在上下文长度为 0（模型最大）时有效。',
    tip: '想“显存能放多少上下文就用多少，但至少 N”时：上下文长度设 `0`，这里填 N（如 `32768`）。上下文长度填了具体数值时此项不生效。' },
  { k: 'device', label: '计算设备', flag: '--device', type: 'text',
    hint: '指定用哪些显卡/设备计算。',
    tip: '留空自动使用全部可用设备。设备名见设置页“检测”结果，如 `CUDA0`、`Vulkan0`，多个用逗号分隔。' },
  { k: 'splitMode', label: '多卡切分方式', flag: '-sm', type: 'select', opts: [['layer', 'layer（按层分，默认）'], ['row', 'row（按行分）'], ['tensor', 'tensor'], ['none', 'none（只用主卡）']],
    hint: '有多块显卡时，模型如何分到各卡上。',
    tip: '单卡无需设置。多卡一般保持 layer（兼容性最好）；row 在卡间带宽高（如 NVLink）时可能更快；none 只用主卡。' },
  { k: 'tensorSplit', label: '多卡分配比例', flag: '-ts', type: 'text',
    hint: '多卡时每张卡承担模型的比例。',
    tip: '按各卡显存大小填写，如 24GB + 8GB 填 `3,1`（第一张放 3/4）。' },
  { k: 'mainGpu', label: '主 GPU 序号', flag: '-mg', type: 'int',
    hint: '切分方式为 none 时使用的显卡；row 模式下存放中间结果与 KV 缓存的显卡。',
    tip: '从 0 开始，默认 `0`。' },
  { k: 'cpuMoe', label: 'MoE 专家全部放 CPU', flag: '-cmoe', type: 'bool',
    hint: '只对 MoE（混合专家）模型有效，如 Qwen3-30B-A3B、gpt-oss。把占体积大头的专家权重放到内存由 CPU 算，其余部分仍在 GPU。',
    tip: '显存小、内存大时跑大 MoE 模型的利器。显存还有富余时改用下面的 -ncmoe 更快。' },
  { k: 'nCpuMoe', label: '前 N 层专家放 CPU', flag: '-ncmoe', type: 'int',
    hint: '只把前 N 层的专家权重放到 CPU，其余专家留在 GPU，比 -cmoe 更精细、更快。',
    tip: '从小往大逐步增加 N，直到显存刚好放得下；「推荐配置」可以直接算出这个值。' },
  { k: 'kvOffload', label: 'KV 缓存放显存', type: 'bool', flagOff: '-nkvo',
    hint: 'KV 缓存是模型对上下文的“记忆”，上下文越长越大。默认放在显存里。',
    tip: '一般保持开启。显存实在不够时关闭（改放内存）能省不少显存，但生成速度会明显下降。' },

  { sec: '上下文与性能', icon: '⚡', note: '决定能处理多长的对话，以及内存/显存占用和处理速度' },
  { k: 'ctxSize', label: '上下文长度', flag: '-c', unit: 'token', type: 'int', common: true,
    presets: [[4096, '4K'], [8192, '8K'], [16384, '16K'], [32768, '32K'], [65536, '64K'], [131072, '128K'], [262144, '256K'], [0, '模型最大']],
    hint: '模型一次能“记住”的内容上限：提示词 + 历史对话 + 回复都算在内。越大越占内存/显存。',
    tip: '日常对话 `8192`~`16384`，长文档/代码 `32768`。填 `0` 表示用模型最大值（可能 128K 以上，容易爆显存）。1 个汉字约 1~2 个 token。' },
  { k: 'threads', label: 'CPU 线程数', flag: '-t', type: 'int',
    hint: '生成回复时使用的 CPU 线程数。',
    tip: '留空自动（通常等于物理核心数，即最佳值）。超过物理核心数反而可能变慢。' },
  { k: 'threadsBatch', label: '提示处理线程数', flag: '-tb', type: 'int',
    hint: '处理输入提示词（预填充）时的线程数。',
    tip: '默认与 -t 相同；可设为逻辑核心数，加快长提示词的处理。' },
  { k: 'parallel', label: '并发槽数', flag: '-np', type: 'int',
    hint: '服务端能同时处理的请求数，多个请求分摊总上下文。',
    tip: '默认自动。例如 `-c 32768 -np 4` 时每个请求约 8K。多人或多个客户端同时使用时调大。' },
  { k: 'batchSize', label: '逻辑批大小', flag: '-b', type: 'int',
    hint: '一次最多提交处理的提示词 token 数。',
    tip: '默认 `2048`，一般不用改。调大可加快超长提示词处理，但更占显存。' },
  { k: 'ubatchSize', label: '物理批大小', flag: '-ub', type: 'int',
    hint: '每次真正送入计算的 token 数，不能大于 -b。',
    tip: '默认 `512`。显存不足时减到 `256`；显存充裕时调到 `1024`~`2048` 可加快提示处理。' },
  { k: 'flashAttn', label: 'Flash Attention', flag: '-fa', type: 'select', opts: [['auto', 'auto（自动，推荐）'], ['on', 'on（开启）'], ['off', 'off（关闭）'], ['none', '不传递（旧版）']], common: true,
    hint: '更高效的注意力计算方式：省显存、长上下文更快，也是量化 V 缓存的前提。',
    tip: '保持 auto 即可。旧版 llama.cpp 不认识 on/off/auto 而报错时选“不传递”。' },
  { k: 'cacheTypeK', label: 'K 缓存精度', flag: '-ctk', type: 'select', opts: CACHE_TYPES.map(v => [v, v]),
    hint: 'KV 缓存中 K 部分的数据类型，精度越低越省显存。',
    tip: '默认 f16。`q8_0` 省约一半且几乎无损，长上下文推荐；`q4_0` 更省但回答质量会下降。' },
  { k: 'cacheTypeV', label: 'V 缓存精度', flag: '-ctv', type: 'select', opts: CACHE_TYPES.map(v => [v, v]),
    hint: 'KV 缓存中 V 部分的数据类型；量化需要开启 Flash Attention。',
    tip: '通常与 K 缓存设成一样，如都设为 `q8_0`。' },
  { k: 'cacheRam', label: '提示缓存上限', flag: '-cram', unit: 'MiB', type: 'int',
    hint: '在内存里缓存处理过的提示词，多轮对话或重复前缀时可跳过重复计算，响应更快。',
    tip: '默认 `8192`；`-1` 不限制，`0` 关闭。内存紧张时调小。' },
  { k: 'mlock', label: '锁定内存', flag: '--mlock', type: 'bool',
    hint: '把模型锁在物理内存中，防止被系统换到硬盘导致忽快忽慢。',
    tip: '内存足够大时可开启；Linux 下可能需要额外权限。' },
  { k: 'noMmap', label: '禁用内存映射', flag: '--no-mmap', type: 'bool',
    hint: '默认模型按需从文件映射进内存，加载快。开启后改为一次性完整读入：加载更慢、占用更多。',
    tip: '一般保持关闭；模型在网络盘上、运行中出现卡顿时可尝试开启。' },
  { k: 'contextShift', label: '上下文平移', flag: '--context-shift', type: 'bool',
    hint: '上下文写满时，自动丢弃最早的一部分内容继续生成，而不是报错停止。',
    tip: '长时间连续对话可开启；代价是模型会“忘记”对话开头的内容。' },

  { sec: '采样', icon: '🎲', note: '控制回复的随机性与风格。建议优先使用“模型介绍”中提取的官方推荐值' },
  { k: 'temp', label: '温度', flag: '--temp', type: 'float', common: true,
    hint: '越高回复越随机、越有创意；越低越稳定、越确定。',
    tip: '代码/数学 `0.2`~`0.6`，聊天/写作 `0.7`~`1.0`。默认 0.8。' },
  { k: 'topK', label: 'Top-K', flag: '--top-k', type: 'int',
    hint: '每一步只从概率最高的 K 个候选词里挑，越小越保守。',
    tip: '默认 `40`，`0` 表示不限制。常用 20~40。' },
  { k: 'topP', label: 'Top-P', flag: '--top-p', type: 'float',
    hint: '只在累计概率达到 P 的候选词里挑（核采样），越小越保守。',
    tip: '默认 `0.95`，`1.0` 表示关闭。' },
  { k: 'minP', label: 'Min-P', flag: '--min-p', type: 'float',
    hint: '丢弃概率低于“最高概率 × P”的候选词，比 Top-P 更能适应不同情形。',
    tip: '默认 `0.05`，`0` 表示关闭。' },
  { k: 'repeatPenalty', label: '重复惩罚', flag: '--repeat-penalty', type: 'float',
    hint: '降低最近出现过的词再次出现的概率，大于 1 才生效。',
    tip: '默认 `1.0`（关闭）。出现复读时设为 `1.05`~`1.15`；过大会让表达变得别扭。' },
  { k: 'presencePenalty', label: '存在惩罚', flag: '--presence-penalty', type: 'float',
    hint: '对出现过的词统一施加惩罚，鼓励谈论新内容。',
    tip: '默认 `0`（关闭）。思考类模型陷入循环时可设 `0.5`~`1.5`（Qwen3 官方推荐范围）。' },
  { k: 'seed', label: '随机种子', flag: '-s', type: 'int',
    hint: '固定种子后，相同输入和参数会得到相同输出。',
    tip: '对比调参效果时固定一个数字；`-1` 表示每次随机（默认）。' },
  { k: 'nPredict', label: '最大回复长度', flag: '-n', unit: 'token', type: 'int', common: true,
    presets: [[4096, '4K'], [8192, '8K'], [16384, '16K'], [32768, '32K'], [65536, '64K'], [-1, '不限']],
    hint: '单次回复最多生成的 token 数。',
    tip: '`-1` 不限制（直到模型自行结束或上下文用满）。客户端请求中的 max_tokens 会覆盖此值。输入 + 回复不能超过上下文长度，思考类模型的思考内容也算在回复里，建议 `8192` 以上。' },

  { sec: '模板与推理', icon: '🧠', note: '聊天格式、工具调用和思考模式' },
  { k: 'jinja', label: 'Jinja 聊天模板', flag: '--jinja', flagOff: '--no-jinja', type: 'bool',
    hint: '使用模型文件内置的聊天模板。工具调用（function calling）和思考模式都依赖它。',
    tip: '一般保持开启（新版默认开启）。' },
  { k: 'reasoning', label: '思考模式', flag: '-rea', type: 'select', opts: [['auto', 'auto（按模板识别）'], ['on', 'on（强制开启）'], ['off', 'off（关闭思考）']],
    hint: '针对会“先思考再回答”的模型（如 Qwen3、DeepSeek-R1）。',
    tip: '保持 auto。想要回复更快时选 off，但复杂问题效果可能变差。' },
  { k: 'reasoningBudget', label: '思考预算', flag: '--reasoning-budget', unit: 'token', type: 'int',
    hint: '思考阶段最多使用的 token 数，达到后强制结束思考并给出答案。',
    tip: '`-1` 不限制；`0` 跳过思考直接回答。' },
  { k: 'chatTemplateKwargs', label: '模板参数', flag: '--chat-template-kwargs', type: 'text',
    hint: '传给聊天模板的额外参数（JSON 格式）。',
    tip: '例如 `{"enable_thinking":false}` 可关闭 Qwen3 的思考。' },

  { sec: '视觉（多模态）', icon: '🖼️', note: '仅在启用视觉功能（--mmproj）启动时传递，不开视觉时自动忽略' },
  { k: 'imageMaxTokens', label: '图片最多 token', flag: '--image-max-tokens', unit: 'token', type: 'int',
    hint: '每张图片编码后最多占用的 token 数，大图会按比例缩小到这个范围内。图片 token 计入上下文：动态分辨率模型（如 Qwen2.5-VL、Qwen3-VL）一张大图可能上万，超出上下文会报 exceeds the available context size。',
    tip: '上下文不大时填 `1024`~`2048`；要看清大图细节、小字时调高并同步加大上下文长度。需要较新的 llama.cpp，旧版不认识会启动失败。' },
  { k: 'imageMinTokens', label: '图片最少 token', flag: '--image-min-tokens', unit: 'token', type: 'int',
    hint: '每张图片编码后至少占用的 token 数，小图会被放大到这个范围。越多细节越好，但越占上下文和计算时间。',
    tip: '一般留空用模型默认；需要精确定位（grounding）、识别小图时调高，如 `1024`。不能大于“图片最多 token”。显存小（4GB 左右）时不建议设置，小图被放大后视觉编码更占显存。' },
  { k: 'mmprojOffload', label: '视觉编码放显存', type: 'bool', flagOff: '--no-mmproj-offload',
    hint: '视觉投影模型（mmproj）默认放到显卡上计算，处理图片快。关闭后改由 CPU 编码图片，不占显存，但每张图要多等几秒到几十秒。',
    tip: '一般保持开启。显存小、处理图片时崩溃（CUDA error、failed to launch）或显存不足时关闭。仅 GPU 运行方式有效。' },

  { sec: '服务', icon: '🌐', note: '仅 llama-server 生效，llama-cli 会忽略' },
  { k: 'host', label: '监听地址', flag: '--host', type: 'text',
    hint: '决定谁能访问这个服务。',
    tip: '`127.0.0.1` 仅本机；`0.0.0.0` 允许局域网其它设备访问（务必同时设置 API Key）。' },
  { k: 'port', label: '端口', flag: '--port', type: 'int',
    hint: '服务监听的端口号。',
    tip: '`0` 表示自动：从设置中的“自动分配端口起始值”找空闲端口。同时运行多个模型时保持自动。' },
  { k: 'apiKey', label: 'API Key', flag: '--api-key', type: 'text',
    hint: '设置后，客户端必须在请求头携带 Authorization: Bearer <密钥> 才能调用。',
    tip: '服务对局域网或外网开放时务必设置。' },
  { k: 'alias', label: '模型别名', flag: '-a', type: 'text', modelOnly: true,
    hint: '接口 /v1/models 返回的模型名称，客户端按这个名字调用。',
    tip: '留空使用文件名。' },
  { k: 'webui', label: '内置网页聊天', flagOff: '--no-webui', type: 'bool',
    hint: 'llama-server 自带的网页聊天界面，浏览器打开 http://地址:端口 即可使用。',
    tip: '只作 API 服务时可关闭。' },
  { k: 'metrics', label: '监控指标', flag: '--metrics', type: 'bool',
    hint: '开启 /metrics 接口，输出 Prometheus 格式的吞吐、排队等指标。',
    tip: '接入监控系统时开启，平时不需要。' },

  { sec: '其它', icon: '🧩' },
  { k: 'extraArgs', label: '附加参数', type: 'textarea', wide: true,
    hint: '上面没有列出的参数写在这里，会原样追加到命令末尾。',
    tip: '例如 `--rope-scaling yarn`、`--swa-full`、`--lora 路径`。完整列表可运行 `llama-server --help` 查看。' },
];
const FIELD_LABEL = Object.fromEntries(FIELDS.filter(f => f.k).map(f => [f.k, f.label + (f.flag ? ' ' + f.flag : '')]));
// tipHTML 转义文本，并把 `反引号` 包裹的内容显示为代码。
const tipHTML = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>');

function showVal(f, v) {
  if (v === undefined || v === null) return '';
  if (f.type === 'bool') return v ? '开启' : '关闭';
  return String(v);
}

// renderFields 生成参数表单（含搜索与“只看常用”筛选）。inherit 为回退值（用于占位提示），isModel 表示模型参数模式。
function renderFields(container, values, inherit, isModel) {
  const gpuOK = state.server.gpuOk !== false;
  container.innerHTML = `<div class="pf-tools wide"><input type="search" class="pf-q" placeholder="搜索参数：中文名、命令行参数或说明，如 显存、-c、思考">
    <label class="inline"><input type="checkbox" class="pf-common"> 只看常用</label>
    <span class="muted small">已修改的参数会以蓝色标记</span></div>`;
  for (const f of FIELDS) {
    if (f.sec) {
      const h = document.createElement('div');
      h.className = 'fsec';
      h.innerHTML = `<span class="fsec-ic">${f.icon || ''}</span>${esc(f.sec)}` + (f.note ? `<small>${esc(f.note)}</small>` : '');
      container.appendChild(h);
      continue;
    }
    if (f.modelOnly && !isModel) continue;
    const v = values[f.k];
    const inh = showVal(f, inherit[f.k]);
    const emptyLabel = isModel ? `继承（${inh || '未设置'}）` : (inh ? `默认（${inh}）` : '未设置');
    const lab = document.createElement('label');
    lab.className = 'pf' + (f.wide ? ' wide' : '') + (v !== undefined && v !== null && v !== '' ? ' set' : '');
    lab.dataset.k = f.k;
    lab.dataset.search = [f.label, f.flag, f.flagOff, f.hint, f.tip].join(' ').toLowerCase();
    if (f.common) lab.dataset.common = '1';
    let input;
    if (f.type === 'select' || f.type === 'bool') {
      const opts = f.type === 'bool' ? [['true', '开启'], ['false', '关闭']] : f.opts;
      input = `<select name="${f.k}"><option value="">${esc(emptyLabel)}</option>` +
        opts.map(([ov, ol]) => {
          const dis = f.gpu && ov === 'gpu' && !gpuOK ? ' disabled' : '';
          return `<option value="${esc(ov)}"${String(v) === ov ? ' selected' : ''}${dis}>${esc(ol)}${dis ? '（无可用 GPU）' : ''}</option>`;
        }).join('') + '</select>';
    } else if (f.type === 'textarea') {
      input = `<textarea name="${f.k}" rows="2" placeholder="${esc(isModel && inh ? '继承：' + inh : '')}">${esc(v ?? '')}</textarea>`;
    } else {
      const t = f.type === 'text' ? 'text' : 'number';
      const step = f.type === 'float' ? ' step="any"' : '';
      input = `<input name="${f.k}" type="${t}"${step} value="${esc(v ?? '')}" placeholder="${esc(inh ? (isModel ? '继承：' : '默认：') + inh : '')}">`;
    }
    const flags = [f.flag, f.flagOff && f.flagOff + (f.flag ? '' : '（关闭时）')].filter(Boolean)
      .map(x => `<code class="pf-flag">${esc(x)}</code>`).join('');
    lab.innerHTML = `<div class="pf-head"><span class="pf-name">${esc(f.label)}</span>${flags}` +
      `${f.unit ? `<span class="pf-unit">${esc(f.unit)}</span>` : ''}${f.common ? '<span class="pf-badge">常用</span>' : ''}</div>${input}` +
      (f.presets ? `<div class="pf-presets">${f.presets.map(([pv, pl]) =>
        `<button type="button" data-preset="${esc(pv)}" class="${String(v ?? '') === String(pv) ? 'active' : ''}" title="${esc(f.flag + ' ' + pv)}">${esc(pl)}</button>`).join('')}</div>` : '') +
      (f.hint ? `<div class="pf-desc">${tipHTML(f.hint)}</div>` : '') +
      (f.tip ? `<div class="pf-tip"><b>怎么填</b>${tipHTML(f.tip)}</div>` : '') +
      '<div class="pf-lock" hidden></div>';
    container.appendChild(lab);
    if (f.k === 'ctxSize') {
      const kv = document.createElement('div');
      kv.className = 'kv-est wide';
      kv.dataset.search = 'kv 缓存 占用 估算 显存 内存 上下文 -c -ctk -ctv';
      kv.hidden = true;
      container.appendChild(kv);
    }
  }
  const q = $('.pf-q', container), common = $('.pf-common', container);
  const apply = () => {
    const kw = q.value.trim().toLowerCase();
    let sec = null, shown = 0;
    const flush = () => { if (sec) sec.hidden = !shown; };
    for (const el of container.children) {
      if (el.classList.contains('fsec')) { flush(); sec = el; shown = 0; continue; }
      if (el.classList.contains('kv-est')) { el.hidden = !el.dataset.ready || (!!kw && !el.dataset.search.includes(kw)); if (!el.hidden) shown++; continue; }
      if (!el.classList.contains('pf')) continue;
      el.hidden = (common.checked && !el.dataset.common) || (kw && !el.dataset.search.includes(kw));
      if (!el.hidden) shown++;
    }
    flush();
  };
  q.oninput = apply;
  common.onchange = apply;
  // 快速选择：点击填入（再次点击已选中的项则清空为继承/默认），并同步高亮
  const syncPresets = lab => lab?.querySelectorAll('[data-preset]').forEach(b =>
    b.classList.toggle('active', b.dataset.preset === $(`[name="${lab.dataset.k}"]`, lab).value.trim()));
  container.onclick = e => {
    const b = e.target.closest('[data-preset]');
    if (!b) return;
    const lab = b.closest('.pf'), input = $(`[name="${lab.dataset.k}"]`, lab);
    input.value = b.classList.contains('active') ? '' : b.dataset.preset;
    input.dispatchEvent(new Event('input', { bubbles: true }));
  };
  // 修改后即时标记，方便看出哪些参数不是默认值
  container.oninput = container.onchange = e => {
    const lab = e.target.closest?.('.pf');
    if (lab && e.target.name) { lab.classList.toggle('set', e.target.value.trim() !== ''); syncPresets(lab); }
    if (e.target.name) { applyConflicts(container, inherit); container._kv?.(); }
  };
  applyConflicts(container, inherit);
}

// ---------- 参数冲突 ----------
// 某些参数设置后，另一些参数（或选项）不会生效甚至导致启动失败，此时把后者锁定为不可设置并说明原因；
// 锁定时原值暂存，冲突解除后自动恢复。规则按顺序计算，已被锁定的参数视为未设置（避免互相锁死）。
const notAuto = v => v !== '' && v !== 'auto';
const QUANT_V = CACHE_TYPES.filter(t => !['f16', 'bf16', 'f32'].includes(t));
const nglSet = v => notAuto(v('nGpuLayers')) && `GPU 层数已指定为 ${v('nGpuLayers')}，-fit 不会再自动调整`;
const CONFLICTS = [
  { k: 'fit', opts: ['on'], when: [v => nglSet(v) && nglSet(v) + '（启动会提示 failed to fit params）。只能选 off 或留空；要自动适配请把 GPU 层数改为 auto'] },
  { k: 'fitTarget', when: [nglSet, v => v('fit') === 'off' && '自动适配显存已关闭'] },
  { k: 'fitCtx', when: [nglSet, v => v('fit') === 'off' && '自动适配显存已关闭',
    v => parseInt(v('ctxSize'), 10) > 0 && `上下文长度已指定为 ${v('ctxSize')}，-fit 不会缩小上下文。要让 -fit 自动选择上下文，把上下文长度设为 0（模型最大）`] },
  { k: 'cpuMoe', when: [v => parseInt(v('nCpuMoe'), 10) > 0 && '已设置「前 N 层专家放 CPU」-ncmoe，两者二选一'] },
  { k: 'nCpuMoe', when: [v => v('cpuMoe') === 'true' && '已开启「MoE 专家全部放 CPU」-cmoe，两者二选一'] },
  { k: 'tensorSplit', when: [v => v('splitMode') === 'none' && '多卡切分方式为 none（只用主卡），分配比例不生效'] },
  { k: 'flashAttn', opts: ['off'], when: [v => QUANT_V.includes(v('cacheTypeV')) && `V 缓存精度为 ${v('cacheTypeV')}，量化 V 缓存需要 Flash Attention，不能选 off`] },
  { k: 'cacheTypeV', opts: QUANT_V, when: [v => v('flashAttn') === 'off' && 'Flash Attention 已关闭，V 缓存只能用 f16 / bf16 / f32'] },
  { k: 'reasoningBudget', when: [v => v('reasoning') === 'off' && '思考模式已关闭，思考预算不生效'] },
  { k: 'chatTemplateKwargs', when: [v => v('jinja') === 'false' && 'Jinja 聊天模板已关闭，模板参数不生效'] },
];

function applyConflicts(container, inherit) {
  const locked = new Set();
  const input = k => container.querySelector(`[name="${k}"]`);
  const v = k => {
    if (locked.has(k)) return '';
    const el = input(k), x = el ? el.value.trim() : '';
    return x !== '' ? x : String(inherit[k] ?? '');
  };
  for (const r of CONFLICTS) {
    const el = input(r.k);
    if (!el) continue;
    const lab = el.closest('.pf'), lock = $('.pf-lock', lab);
    let why = '';
    for (const w of r.when) { why = w(v) || ''; if (why) break; }
    const optSet = r.opts ? new Set(r.opts) : null;
    // 锁定整项或部分选项
    if (optSet) {
      for (const o of el.options) {
        if (!optSet.has(o.value)) continue;
        if (why) { if (!o.disabled) { o.disabled = true; o.dataset.lock = '1'; } }
        else if (o.dataset.lock) { o.disabled = false; delete o.dataset.lock; }
      }
    } else {
      el.disabled = !!why;
      lab.querySelectorAll('[data-preset]').forEach(b => b.disabled = !!why);
    }
    const hit = why && (!optSet || optSet.has(el.value));
    if (hit && el.value !== '') { el.dataset.stash = el.value; el.value = ''; }
    else if (!why && el.dataset.stash !== undefined) {
      if (el.value === '') el.value = el.dataset.stash;
      delete el.dataset.stash;
    }
    if (why && !optSet) locked.add(r.k);
    lab.classList.toggle('locked', !!why && !optSet);
    lab.classList.toggle('set', el.value.trim() !== '');
    lock.hidden = !why;
    if (why) lock.innerHTML = `🔒 ${esc(why)}` + (el.dataset.stash !== undefined ? `<span class="muted">（原值 ${esc(el.dataset.stash)} 已暂存，冲突解除后恢复）</span>` : '');
  }
  container.querySelectorAll('.pf').forEach(lab => {
    const el = $(`[name="${lab.dataset.k}"]`, lab);
    if (el) lab.querySelectorAll('[data-preset]').forEach(b => b.classList.toggle('active', b.dataset.preset === el.value.trim()));
  });
}

function collectFields(container) {
  const out = {};
  for (const f of FIELDS.filter(f => f.k)) {
    const el = container.querySelector(`[name="${f.k}"]`);
    if (!el) continue;
    const raw = el.value.trim();
    if (raw === '') continue;
    if (f.type === 'int') out[f.k] = parseInt(raw, 10);
    else if (f.type === 'float') out[f.k] = parseFloat(raw);
    else if (f.type === 'bool') out[f.k] = raw === 'true';
    else out[f.k] = f.type === 'textarea' ? el.value : raw;
    if (typeof out[f.k] === 'number' && isNaN(out[f.k])) throw new Error(`「${f.label}」不是有效数字`);
  }
  if (out.imageMinTokens > 0 && out.imageMaxTokens > 0 && out.imageMinTokens > out.imageMaxTokens)
    throw new Error('「图片最少 token」不能大于「图片最多 token」');
  if (out.ubatchSize > 0 && out.batchSize > 0 && out.ubatchSize > out.batchSize)
    throw new Error('「物理批大小 -ub」不能大于「逻辑批大小 -b」');
  return out;
}

// ---------- KV 缓存估算 ----------
// 读取模型 GGUF 结构（服务端缓存），按表单中实际生效的上下文、K/V 精度、运行方式实时估算 KV 缓存占用。
// 每个值的字节数：量化类型每 32 个值一块，如 q8_0 每块 34 字节、q4_0 每块 18 字节。
const CT_BYTES = { f32: 4, f16: 2, bf16: 2, q8_0: 34 / 32, q5_1: 24 / 32, q5_0: 22 / 32, q4_1: 20 / 32, q4_0: 18 / 32, iq4_nl: 18 / 32 };
const archCache = new Map();
function loadArch(gid, variant) {
  const key = gid + '|' + variant;
  if (!archCache.has(key)) {
    const p = api(`/api/groups/${gid}/arch?variant=${encodeURIComponent(variant)}`);
    p.catch(() => archCache.delete(key));
    archCache.set(key, p);
  }
  return archCache.get(key);
}

// kvCalc 计算 KV 缓存占用。val(k) 返回参数的生效值（表单填写优先，否则为继承/默认值）。
function kvCalc(a, val) {
  const r = { notes: [], warns: [] };
  let ctx = parseInt(val('ctxSize'), 10);
  if (!(ctx > 0)) {
    ctx = a.ctxTrain || 4096;
    r.notes.push(`上下文为 0，按模型训练长度 ${ctx} 计算`);
  } else if (a.ctxTrain && ctx > a.ctxTrain) {
    r.warns.push(`超过模型训练长度 ${a.ctxTrain}，超出部分回答质量可能明显下降`);
  }
  r.ctx = ctx;
  const ct = t => (CT_BYTES[t] ? t : 'f16');
  r.ctk = ct(val('cacheTypeK')); r.ctv = ct(val('cacheTypeV'));
  const kTok = a.kPerToken ?? a.kvPerToken / 2, vTok = a.vPerToken ?? a.kvPerToken / 2;
  const size = (tk, tv, c = ctx) => kTok * c * CT_BYTES[tk] / 2 + vTok * c * CT_BYTES[tv] / 2;
  r.k = kTok * ctx * CT_BYTES[r.ctk] / 2;
  r.v = vTok * ctx * CT_BYTES[r.ctv] / 2;
  r.total = r.k + r.v;
  r.per1k = size(r.ctk, r.ctv, 1024);
  r.cmp = ['f16', 'q8_0', 'q4_0'].map(t => [t, size(t, t)]);
  // 存放位置：CPU 方式或关闭 KV 放显存时在内存；指定 GPU 层数时按层比例分到显存
  const cpu = state.server.gpuOk === false || val('mode') === 'cpu';
  const ngl = val('nGpuLayers').toLowerCase();
  const n = parseInt(ngl, 10);
  if (cpu) r.where = '内存（CPU 方式）';
  else if (val('kvOffload') === 'false') r.where = '内存（已关闭“KV 缓存放显存”，-nkvo）';
  else if (ngl !== '' && !isNaN(n) && n < (a.layers || 0)) {
    const g = r.total * Math.max(n, 0) / a.layers;
    r.where = `显存约 ${fmtBytes(g)} + 内存约 ${fmtBytes(r.total - g)}（-ngl ${n}，按 ${n}/${a.layers} 层分配）`;
  } else if (ngl === '' || ngl === 'auto') r.where = '显存（-ngl auto 时放不下的层连同其 KV 留在内存）';
  else r.where = '显存';
  if (r.ctv !== 'f16' && r.ctv !== 'bf16' && r.ctv !== 'f32' && val('flashAttn') === 'off')
    r.warns.push('V 缓存量化需要开启 Flash Attention，当前 -fa off 会启动失败');
  const np = parseInt(val('parallel'), 10);
  if (np > 1) r.notes.push(`并发槽数 ${np}：总占用不变，每个请求最多约 ${Math.floor(ctx / np)} token`);
  const img = parseInt(val('imageMaxTokens'), 10);
  if (img > 0) r.notes.push(`每张图片最多 ${img} token，上下文约可容纳 ${Math.floor(ctx / img)} 张图`);
  if (a.mla) r.notes.push('MLA 结构，KV 缓存已压缩');
  if (a.swa) r.notes.push(`含滑动窗口注意力层（窗口 ${a.swa}），实际占用会低于估算`);
  if (a.kvLayers && a.kvLayers < a.layers) r.notes.push(`${a.layers} 层中仅 ${a.kvLayers} 层需要 KV 缓存（其余为线性/循环注意力）`);
  return r;
}

function kvHTML(a, model, val, extra) {
  const r = kvCalc(a, val);
  const types = r.ctk === r.ctv ? r.ctk : `K ${r.ctk} / V ${r.ctv}`;
  const sum = model.size + r.total;
  return `<div class="kv-main"><span class="kv-total">${fmtBytes(r.total)}</span>
      <span>上下文 <b>${r.ctx}</b> token · ${esc(types)} · 每 1K token 约 ${fmtBytes(r.per1k)}</span></div>
    <div class="kv-row">K ${fmtBytes(r.k)}${a.vPerToken ? ` + V ${fmtBytes(r.v)}` : ''} · 位置：${esc(r.where)}</div>
    <div class="kv-row">模型文件 ${fmtBytes(model.size)} + KV 缓存 ≈ <b>${fmtBytes(sum)}</b>（另需计算缓冲约数百 MB${extra || ''}）</div>
    <div class="kv-row">同上下文对比：${r.cmp.map(([t, b]) => `<code>${t}</code> ${fmtBytes(b)}`).join(' · ')}</div>
    ${r.warns.map(w => `<div class="kv-row hot">⚠ ${esc(w)}</div>`).join('')}
    ${r.notes.length ? `<div class="kv-row muted">${r.notes.map(esc).join('；')}</div>` : ''}`;
}

// setupKV 在参数表单的“上下文长度”下方显示 KV 缓存估算。g 为模型组（模型参数）；为空时可从全部模型中选择（全局参数）。
let kvGlobalSel = '';
function setupKV(container, inherit, g) {
  const el = $('.kv-est', container);
  if (!el) return;
  const opts = [];
  for (const gr of g ? [g] : state.groups) for (const v of gr.variants)
    opts.push({ g: gr, v, key: gr.id + '|' + v.path, label: (g ? '' : gr.name + ' · ') + (v.quant || v.name) + ' · ' + fmtBytes(v.size) });
  if (!opts.length) { delete el.dataset.ready; el.hidden = true; container._kv = null; return; }
  const want = g ? g.id + '|' + (g.lastVariant || '') : kvGlobalSel;
  let idx = opts.findIndex(o => o.key === want);
  if (idx < 0 && !g) idx = opts.findIndex(o => o.v.path === o.g.lastVariant);
  idx = Math.max(idx, 0);
  el.dataset.ready = '1';
  el.hidden = false;
  el.innerHTML = `<div class="kv-head"><b>🧮 KV 缓存占用估算</b><span class="muted small">按当前填写的上下文、K/V 精度、运行方式实时计算</span>
      ${opts.length > 1 ? `<select class="kv-model">${opts.map((o, i) => `<option value="${i}"${i === idx ? ' selected' : ''}>${esc(o.label)}</option>`).join('')}</select>`
      : `<span class="small">${esc(opts[0].label)}</span>`}</div><div class="kv-body small muted">读取模型结构…</div>`;
  const sel = $('.kv-model', el), body = $('.kv-body', el);
  const val = k => {
    const f = container.querySelector(`[name="${k}"]`);
    const x = f ? f.value.trim() : '';
    return x !== '' ? x : String(inherit[k] ?? '');
  };
  let seq = 0;
  const update = async () => {
    const o = opts[sel ? +sel.value : 0];
    const my = ++seq;
    try {
      const d = await loadArch(o.g.id, o.v.path);
      if (my !== seq) return;
      const extra = !g && o.g.hasParams ? '；该模型组设置了独立参数，实际以模型参数为准' : '';
      body.classList.remove('muted');
      body.innerHTML = kvHTML(d.arch, d.model, val, extra);
    } catch (e) { if (my === seq) body.textContent = '无法估算：' + e.message; }
  };
  if (sel) sel.onchange = () => { if (!g) kvGlobalSel = opts[+sel.value].key; update(); };
  container._kv = update;
  update();
}
const setupGlobalKV = () => state.defaults && setupKV($('#globalParams'), state.defaults, null);

// ---------- 对话框 ----------
function openDialog(title, bodyHTML, buttons = []) {
  const d = $('#dlg');
  $('#dlgTitle').textContent = title;
  $('#dlgBody').innerHTML = bodyHTML;
  const foot = $('#dlgFoot');
  foot.innerHTML = '';
  for (const b of buttons) {
    const el = document.createElement('button');
    el.type = 'button';
    el.textContent = b.text;
    if (b.cls) el.className = b.cls;
    el.onclick = async () => {
      el.disabled = true;
      try { if (await b.onClick() !== false) d.close(); }
      catch (e) { toast(e.message, true); }
      finally { el.disabled = false; }
    };
    foot.appendChild(el);
  }
  if (!d.open) d.showModal();
  return $('#dlgBody');
}

// ---------- 目录/文件选择器（由服务端列目录，可得到绝对路径） ----------
// mode: 'dir' 选择目录；'server' 选择 llama-server 程序文件或其所在目录。
const RECENT_KEY = 'recentDirs';
function pickPath(title, start, mode) {
  return new Promise(resolve => {
    let cur = '', chosen = '', filter = '', data = null;
    let done = false;
    const finish = v => {
      if (done) return;
      done = true;
      if (v) {
        const d = mode === 'dir' ? v : cur;
        const rec = [d, ...JSON.parse(lsGet(RECENT_KEY) || '[]').filter(x => x !== d)].slice(0, 6);
        lsSet(RECENT_KEY, JSON.stringify(rec));
      }
      resolve(v);
    };
    const isServer = n => /^llama-server(\.exe)?$/i.test(n);
    const body = openDialog(title, `
      <div class="picker">
        <div class="picker-top">
          <button type="button" id="pkUp" title="上级目录">⬆</button>
          <input id="pkPath" spellcheck="false" placeholder="输入路径后回车">
          <input id="pkFilter" placeholder="筛选…" style="flex:0 0 120px">
        </div>
        <div id="pkCrumbs" class="crumbs"></div>
        <div class="picker-main">
          <div id="pkSide" class="picker-side"></div>
          <div id="pkList" class="picker-list"></div>
        </div>
        <div id="pkSel" class="picker-sel"></div>
      </div>`, [
      { text: '取消', onClick: () => { finish(null); } },
      { text: '确定', cls: 'primary', onClick: () => { finish(chosen || cur); } },
    ]);
    $('#dlg').addEventListener('close', () => finish(null), { once: true });
    const join = n => data.path.endsWith(data.sep) ? data.path + n : data.path + data.sep + n;
    const showSel = () => {
      $('#pkSel', body).innerHTML = `将选择：<b>${esc(chosen || cur)}</b>` +
        (mode === 'server' && !chosen ? '（目录，程序会在其中查找 llama-server）' : '');
    };
    const render = () => {
      const f = filter.toLowerCase();
      const dirs = data.dirs.filter(n => !f || n.toLowerCase().includes(f));
      const files = data.files.filter(n => !f || n.toLowerCase().includes(f));
      // 服务端程序排在文件最前
      files.sort((a, b) => isServer(b) - isServer(a));
      $('#pkList', body).innerHTML = dirs.map(n => `<div class="fs-item" data-dir="${esc(join(n))}"><span class="ic">📁</span><span class="nm">${esc(n)}</span></div>`).join('') +
        files.map(n => `<div class="fs-item file${isServer(n) ? ' hl' : ''}${join(n) === chosen ? ' sel' : ''}" data-file="${esc(join(n))}"><span class="ic">${isServer(n) ? '⚙️' : '📄'}</span><span class="nm">${esc(n)}</span>${isServer(n) ? '<span class="hint">推荐</span>' : ''}</div>`).join('') ||
        `<div class="fs-item muted">${f ? '没有匹配项' : '（空目录）'}</div>`;
    };
    const load = async p => {
      try {
        data = await api(`/api/fs?files=${mode === 'server' ? 1 : 0}&path=${encodeURIComponent(p || '')}`);
        cur = data.path; chosen = ''; filter = '';
        $('#pkFilter', body).value = '';
        $('#pkPath', body).value = cur;
        $('#pkUp', body).disabled = !data.parent;
        $('#pkUp', body).onclick = () => load(data.parent);
        // 面包屑
        const parts = [];
        // 首段为卷名（C: 或 \\主机\共享），网络共享再加一段服务器
        const vol = data.volume || '';
        let acc = vol + data.sep;
        if (vol.startsWith('\\\\')) {
          const host = vol.split('\\').slice(0, 3).join('\\');
          parts.push(`<button type="button" data-p="${esc(host)}">🌐 ${esc(host)}</button>`);
          if (vol !== host) parts.push(`<button type="button" data-p="${esc(acc)}">${esc(baseName(vol))}</button>`);
        } else {
          parts.push(`<button type="button" data-p="${esc(acc)}">${esc(vol || data.sep)}</button>`);
        }
        cur.slice(vol.length).split(data.sep).filter(Boolean).forEach(seg => {
          acc = (acc.endsWith(data.sep) ? acc : acc + data.sep) + seg;
          parts.push(`<button type="button" data-p="${esc(acc)}">${esc(seg)}</button>`);
        });
        $('#pkCrumbs', body).innerHTML = parts.join('<span class="sep">›</span>');
        // 侧栏：位置与最近使用
        const recent = JSON.parse(lsGet(RECENT_KEY) || '[]');
        $('#pkSide', body).innerHTML = '<div class="lbl">位置</div>' +
          (data.roots || []).map(x => `<button type="button" data-p="${esc(x)}" title="${esc(x)}" class="${cur === x ? 'on' : ''}">${x.length <= 3 ? '💽' : '🏠'} ${esc(x)}</button>`).join('') +
          (data.net?.length ? '<div class="lbl">网络位置</div>' + data.net.map(x => `<button type="button" data-p="${esc(x)}" title="${esc(x)}" class="${cur === x ? 'on' : ''}">🌐 ${esc(x.length <= 3 ? x : baseName(x) || x)}</button>`).join('') : '') +
          (recent.length ? '<div class="lbl">最近使用</div>' + recent.map(x => `<button type="button" data-p="${esc(x)}" title="${esc(x)}">🕘 ${esc(baseName(x) || x)}</button>`).join('') : '');
        render();
        // 当前目录包含 llama-server 时自动选中
        if (mode === 'server') {
          const hit = data.files.find(isServer);
          if (hit) { chosen = join(hit); render(); }
        }
        showSel();
      } catch (e) { toast(e.message, true); }
    };
    body.addEventListener('click', e => {
      const b = e.target.closest('[data-p]');
      if (b) load(b.dataset.p);
    });
    const list = $('#pkList', body);
    list.onclick = e => {
      const d = e.target.closest('[data-dir]');
      if (d) return load(d.dataset.dir);
      const f = e.target.closest('[data-file]');
      if (f) { chosen = f.dataset.file; render(); showSel(); }
    };
    list.ondblclick = e => {
      const f = e.target.closest('[data-file]');
      if (f) { finish(f.dataset.file); $('#dlg').close(); }
    };
    $('#pkFilter', body).oninput = e => { filter = e.target.value; render(); };
    $('#pkPath', body).onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); load(e.target.value); } };
    load(start);
  });
}

// ---------- 标签页 ----------
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => switchTab(b.dataset.tab));
function switchTab(name) {
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('active', x.dataset.tab === name));
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x.id === 'tab-' + name));
  lsSet('tab', name);
}

// ---------- 系统状态 ----------
// 曲线数据来自服务端采样历史（约 3 分钟），打开页面即可看到完整曲线。
let hist = [];
function histSeries(key) {
  const [k, i] = key.split(':');
  return hist.map(h => ({ t: h.t, v: i === undefined ? h[k] : (h[k] || [])[+i] ?? 0 }));
}
function agoText(ms) {
  const sec = Math.round(ms / 1000);
  return sec < 60 ? `${sec} 秒前` : `${Math.round(sec / 60)} 分钟前`;
}
function sparkSVG(key) {
  const d = histSeries(key);
  const W = 300, H = 48;
  const grid = [0.25, 0.5, 0.75].map(y => `<line x1="0" x2="${W}" y1="${H * y}" y2="${H * y}"/>`).join('');
  if (d.length < 2) {
    return `<div class="spark-wrap"><svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><rect class="bg" width="${W}" height="${H}"/><g class="grid">${grid}</g></svg>
      <div class="spark-cap"><span>采集中…</span><span>现在</span></div></div>`;
  }
  const t0 = d[0].t, t1 = d[d.length - 1].t, span = Math.max(t1 - t0, 1);
  const pts = d.map(p => [((p.t - t0) / span * W).toFixed(1), (H - Math.max(0, Math.min(100, p.v)) / 100 * (H - 2) - 1).toFixed(1)]);
  const line = 'M' + pts.map(p => p.join(',')).join('L');
  const peak = Math.max(...d.map(p => p.v)), avg = d.reduce((a, p) => a + p.v, 0) / d.length;
  return `<div class="spark-wrap"><svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <rect class="bg" width="${W}" height="${H}"/><g class="grid">${grid}</g>
      <path class="area" d="${line}L${W},${H}L0,${H}Z"/><path class="line" d="${line}" vector-effect="non-scaling-stroke"/></svg>
    <div class="spark-cap"><span>${agoText(t1 - t0)}</span><span>峰值 ${peak.toFixed(0)}% · 平均 ${avg.toFixed(0)}%</span><span>现在</span></div></div>`;
}
function levelCls(p) { return p >= 90 ? 'high' : p >= 75 ? 'mid' : ''; }
function metricHTML(label, pct, text, key) {
  const p = Math.max(0, Math.min(100, pct || 0));
  return `<div class="metric"><div class="row"><span>${label}</span><span>${text}</span></div>
    <div class="big"><i class="${levelCls(p)}" style="width:${p}%"></i></div>${key ? sparkSVG(key) : ''}</div>`;
}
function tempText(t) { return t ? `<span class="${t >= 85 ? 'hot' : ''}">${t.toFixed(0)}℃</span>` : '—'; }

async function loadHost() {
  try {
    const h = await api('/api/host');
    const up = h.bootTime ? Math.floor((Date.now() / 1000 - h.bootTime) / 3600) : 0;
    $('#sysHost').textContent = [h.hostname, h.platform || h.os, h.arch, up ? `已运行 ${up} 小时` : ''].filter(Boolean).join(' · ');
    state.host = h;
  } catch (e) { }
}

async function refreshStats() {
  let s;
  try { s = await api('/api/stats'); } catch (e) { return; }
  state.stats = s;
  const swapPct = s.swapTotal ? s.swapUsed / s.swapTotal * 100 : 0;
  // 顶部精简状态：只显示最关键的占用率，便于在其它页面留意是否爆内存
  const vram = (s.gpus || []).filter(g => g.memTotal).map(g => g.memUsed / g.memTotal * 100);
  const pctB = p => `<b class="${p >= 90 ? 'hot' : ''}">${p.toFixed(0)}%</b>`;
  $('#miniStat').innerHTML = `CPU ${pctB(s.cpuPercent)} · 内存 ${pctB(s.memPercent)}` + (vram.length ? ` · 显存 ${vram.map(pctB).join('/')}` : '');
  updateInstanceMem();
  if (!$('#tab-system').classList.contains('active')) return;
  try { hist = await api('/api/stats/history'); } catch (e) { }

  const h = state.host || {};
  let cards = `<div class="card"><h4>CPU <small title="${esc(h.cpuModel)}">${esc(h.cpuModel || '')}</small></h4>
    ${metricHTML('占用率', s.cpuPercent, s.cpuPercent.toFixed(0) + '%', 'cpu')}
    <div class="kv"><span>温度</span><span>${tempText(s.cpuTemp)}</span><span>核心</span><span>${h.physicalCores || '?'} 物理 / ${h.logicalCores || s.cpuCores} 逻辑</span></div></div>`;
  cards += `<div class="card"><h4>内存 <small>${fmtBytes(s.memTotal)}</small></h4>
    ${metricHTML('已用', s.memPercent, `${fmtBytes(s.memUsed)} / ${fmtBytes(s.memTotal)}（${s.memPercent.toFixed(0)}%）`, 'mem')}
    ${s.swapTotal ? metricHTML('交换 / 虚拟内存', swapPct, `${fmtBytes(s.swapUsed)} / ${fmtBytes(s.swapTotal)}`) : ''}
    <div class="kv"><span>可用</span><span>${fmtBytes(s.memTotal - s.memUsed)}</span></div></div>`;
  (s.gpus || []).forEach((g, i) => {
    const mp = g.memTotal ? g.memUsed / g.memTotal * 100 : 0;
    const kv = [['温度', tempText(g.temp)]];
    if (g.power) kv.push(['功耗', `${g.power.toFixed(0)} W${g.powerLimit ? ' / ' + g.powerLimit.toFixed(0) + ' W' : ''}`]);
    if (g.fan) kv.push(['风扇', g.fan.toFixed(0) + '%']);
    if (g.pstate) kv.push(['性能状态', esc(g.pstate)]);
    if (g.driver) kv.push(['驱动', esc(g.driver)]);
    if (g.cuda) kv.push(['CUDA', esc(g.cuda)]);
    cards += `<div class="card"><h4>GPU ${i} <small title="${esc(g.name)}">${esc(g.name)}</small></h4>
      ${metricHTML('占用率', g.util, g.util.toFixed(0) + '%', 'gpu:' + i)}
      ${g.memTotal ? metricHTML('显存', mp, `${fmtBytes(g.memUsed)} / ${fmtBytes(g.memTotal)}（${mp.toFixed(0)}%）`, 'vram:' + i) : ''}
      <div class="kv">${kv.map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join('')}</div></div>`;
  });
  if (!(s.gpus || []).length) cards += `<div class="card"><h4>GPU</h4><div class="muted small">未检测到 NVIDIA / AMD 显卡监控工具（nvidia-smi / rocm-smi），不显示显卡信息。</div></div>`;
  $('#sysCards').innerHTML = cards;

  const alive = state.instances.filter(i => ALIVE.includes(i.status));
  $('#sysProcs').innerHTML = alive.length ? `<table class="procs"><tr><th>模型</th><th>方式</th><th>端口</th><th>进程内存</th><th>CPU</th></tr>${alive.map(i =>
    `<tr><td>${esc(i.modelName)}</td><td>${(i.mode || '').toUpperCase()}</td><td>${i.port}</td><td>${fmtBytes(s.procMem?.[i.id] || 0)}</td><td>${(s.procCpu?.[i.id] || 0).toFixed(0)}%</td></tr>`).join('')}</table>`
    : '<div class="muted small">暂无运行中的模型</div>';
}
$('#miniStat').onclick = () => { switchTab('system'); refreshStats(); };

// ---------- 模型列表（按组折叠） ----------
async function loadModels() {
  try { state.groups = await api('/api/groups'); } catch (e) { toast(e.message, true); }
  renderModels();
  recGroups();
  if (!$('#globalParams .kv-model:focus')) setupGlobalKV();
  // 提示无法访问的目录（如网络共享掉线），使用刚才扫描的结果
  try {
    const bad = (await api('/api/dirs?cached=1')).filter(x => x.error);
    $('#dirWarn').innerHTML = bad.map(x => `<div>⚠ ${esc(x.dir)}：${esc(x.error)}</div>`).join('');
  } catch { /* 忽略 */ }
}
function groupInst(g) {
  const i = state.instances.find(x => x.id === g.id);
  return i && ALIVE.includes(i.status) ? i : null;
}
const ST_TEXT = { loading: '加载中', running: '运行中', stopping: '停止中' };
function renderModels() {
  const q = $('#modelFilter').value.trim().toLowerCase();
  const dirs = state.config?.modelDirs?.length || 0;
  const list = state.groups.filter(g => !q || g.name.toLowerCase().includes(q) || g.variants.some(v => v.file.toLowerCase().includes(q)));
  const total = state.groups.reduce((n, g) => n + g.variants.length, 0);
  $('#modelHint').textContent = dirs ? `共 ${state.groups.length} 组 / ${total} 个模型文件` : '请先在「全局设置」中添加模型目录';
  $('#modelList').innerHTML = list.map(g => {
    const inst = groupInst(g);
    const tags = (inst ? `<span class="tag ${inst.status}">${ST_TEXT[inst.status]}</span>` : '') +
      (g.hasParams ? '<span class="tag custom">独立参数</span>' : '') +
      (g.mmprojs.length ? '<span class="tag vis">视觉</span>' : '');
    const ops = `<div class="ops">
        ${inst ? `<button data-act="stop" class="danger">停止</button>` : `<button data-act="start" class="primary">启动</button>`}
        <button data-act="cli">CLI 命令</button>
        <button data-act="params">参数</button>
        <button data-act="info">介绍</button>
        <button data-act="rec" title="按硬件计算最佳启动参数">推荐配置</button>
      </div>`;
    if (g.variants.length === 1) {
      const v = g.variants[0];
      return `<div class="item" data-gid="${g.id}">
        <div class="main"><div class="name">${esc(g.name)}${tags}</div>
        <div class="muted small">${esc(v.root)} · ${esc(v.file)} · ${fmtBytes(v.size)}${v.parts > 1 ? ` · ${v.parts} 个分片` : ''}</div></div>${ops}</div>`;
    }
    const open = state.openGroups.has(g.id) || (q && list.length <= 5);
    const variants = g.variants.map(v => {
      const running = inst && inst.modelPath === v.path;
      return `<div class="variant" data-gid="${g.id}" data-variant="${esc(v.path)}">
        <div class="main"><strong>${esc(v.quant || v.name)}</strong>${running ? '<span class="tag running">运行中</span>' : ''}${v.path === g.lastVariant ? '<span class="tag last">上次运行</span>' : ''}
          <div class="muted small">${esc(v.file)} · ${fmtBytes(v.size)}${v.parts > 1 ? ` · ${v.parts} 个分片` : ''}</div></div>
        <div class="ops">${inst ? '' : '<button data-act="start">启动此版本</button>'}<button data-act="cli">CLI 命令</button></div>
      </div>`;
    }).join('');
    return `<details class="group" data-gid="${g.id}"${open ? ' open' : ''}>
      <summary class="item" data-gid="${g.id}">
        <div class="main"><div class="name"><span class="arrow">▶</span>${esc(g.name)}<span class="tag">${g.variants.length} 个版本</span>${tags}</div>
        <div class="muted small">${esc(g.root)}${g.dir ? ' · ' + esc(g.dir) + '/' : ''}</div></div>${ops}
      </summary>
      <div class="variants">${variants}</div>
    </details>`;
  }).join('') || '<div class="muted">没有找到模型（支持 目录/模型.gguf 与 目录/子目录/模型.gguf）</div>';
}
$('#modelFilter').oninput = renderModels;
$('#btnRefreshModels').onclick = loadModels;
$('#modelList').addEventListener('toggle', e => {
  const d = e.target;
  if (d.matches?.('details.group')) d.open ? state.openGroups.add(d.dataset.gid) : state.openGroups.delete(d.dataset.gid);
}, true);
$('#modelList').onclick = e => {
  const btn = e.target.closest('button[data-act]');
  if (!btn) return;
  e.preventDefault(); // 避免点击 summary 内按钮时折叠
  const host = btn.closest('[data-gid]');
  const g = state.groups.find(x => x.id === host.dataset.gid);
  const variant = host.dataset.variant || '';
  const act = btn.dataset.act;
  if (act === 'start') runDialog(g, 'start', variant);
  else if (act === 'cli') runDialog(g, 'cli', variant);
  else if (act === 'stop') stopInstance(g.id);
  else if (act === 'params') paramsDialog(g);
  else if (act === 'info') infoDialog(g);
  else if (act === 'rec') openRec(g, variant);
};

function cmdBox(id, label) {
  return `<p class="muted small">${label}</p><div class="cmd-box"><pre class="cmd" id="${id}">…</pre><button type="button" data-copy="${id}">复制</button></div>`;
}

// runDialog 启动模型或生成命令：可选择版本、是否启用视觉、本次附加参数。
async function runDialog(g, mode, variant) {
  let def;
  try { def = await api(`/api/groups/${g.id}/run`); } catch (e) { return toast(e.message, true); }
  const alive = state.instances.filter(i => ['loading', 'running'].includes(i.status) && i.id !== g.id);
  const warn = mode === 'start' && !state.config.allowMulti && alive.length
    ? `<p class="hot">当前为单开模式，启动后将停止：${alive.map(i => esc(i.modelName)).join('、')}</p>` : '';
  const sel = variant || def.variant;
  const variantHTML = g.variants.length > 1 ? `<label>模型版本<select id="rVariant">${g.variants.map(v =>
    `<option value="${esc(v.path)}"${v.path === sel ? ' selected' : ''}>${esc(v.quant || v.name)} · ${fmtBytes(v.size)}${v.path === g.lastVariant ? '（上次运行）' : ''} — ${esc(v.file)}</option>`).join('')}</select></label>` : '';
  const modeHTML = def.gpuOk
    ? `<label style="margin-top:8px">运行方式<span class="seg" id="rMode" style="display:flex;width:max-content;margin-top:4px">${[['gpu', 'GPU'], ['cpu', 'CPU']].map(([v, l]) =>
      `<button type="button" data-mode="${v}" class="${def.mode === v ? 'active' : ''}">${l}</button>`).join('')}</span></label>`
    : '<div class="muted small" style="margin-top:8px">未检测到可用 GPU，将以 CPU 方式运行</div>';
  const visionHTML = g.mmprojs.length ? `<label class="inline" style="margin-top:8px"><input type="checkbox" id="rVision"${def.vision ? ' checked' : ''}> 启用视觉功能（--mmproj）</label>` +
    (g.mmprojs.length > 1 ? `<label>视觉投影文件<select id="rMmproj">${g.mmprojs.map(p => `<option value="${esc(p)}"${p === def.mmproj ? ' selected' : ''}>${esc(baseName(p))}</option>`).join('')}</select></label>` : `<div class="muted small">投影文件：${esc(baseName(g.mmprojs[0]))}</div>`) : '';
  const serverBox = cmdBox('cmdServer', 'llama-server 命令：');
  const cliBox = cmdBox('cmdCli', 'llama-cli 命令（在终端中直接对话）：');
  const body = openDialog((mode === 'start' ? '启动模型：' : '运行命令：') + g.name, `${warn}${variantHTML}${modeHTML}${visionHTML}
    <label style="margin-top:8px">本次附加参数<textarea id="rExtra" rows="2" placeholder="例如：--seed 42">${esc(def.extra || '')}</textarea></label>
    <div id="rWarn" class="hot small"></div>
    ${state.os === 'windows' ? '<div class="muted small">命令为 PowerShell 格式；在 cmd 中使用时去掉开头的「& 」。</div>' : ''}
    ${mode === 'cli' ? cliBox + serverBox : serverBox + cliBox}`,
    mode === 'start' ? [
      { text: '取消', onClick: () => true },
      { text: '在终端运行 llama-cli', onClick: () => runInTerminal() },
      {
        text: '启动', cls: 'primary', onClick: async () => {
          await api(`/api/groups/${g.id}/start`, { method: 'POST', body: req() });
          toast('已启动：' + g.name);
          state.selected = g.id;
          await loadInstances();
          loadModels();
          switchTab('instances');
        }
      },
    ] : [{ text: '关闭', onClick: () => true }, { text: '在终端运行 llama-cli', cls: 'primary', onClick: () => runInTerminal() }]);
  let runMode = def.gpuOk ? def.mode : '';
  const runInTerminal = async () => {
    const r = await api(`/api/groups/${g.id}/terminal`, { method: 'POST', body: req() });
    toast(`已在 ${r.terminal} 中打开 llama-cli`);
  };
  const req = () => ({
    variant: $('#rVariant', body)?.value || sel,
    mode: runMode,
    vision: $('#rVision', body)?.checked ?? false,
    mmproj: $('#rMmproj', body)?.value || g.mmprojs[0] || '',
    extra: $('#rExtra', body).value,
  });
  const preview = async () => {
    try {
      const r = await api(`/api/groups/${g.id}/command`, { method: 'POST', body: req() });
      $('#cmdServer', body).textContent = r.server;
      $('#cmdCli', body).textContent = r.cli;
      $('#rWarn', body).textContent = (r.warn ? r.warn + '。' : '') + (r.autoPort && mode === 'start' ? '端口为自动分配，实际端口以启动后为准。' : '');
    } catch (e) { $('#rWarn', body).textContent = '错误：' + e.message; }
  };
  let t;
  body.oninput = body.onchange = () => { clearTimeout(t); t = setTimeout(preview, 250); };
  body.onclick = e => {
    const b = e.target.closest('[data-copy]');
    if (b) copyText($('#' + b.dataset.copy, body).textContent);
    const m = e.target.closest('[data-mode]');
    if (m) {
      runMode = m.dataset.mode;
      body.querySelectorAll('[data-mode]').forEach(x => x.classList.toggle('active', x === m));
      preview();
    }
  };
  preview();
}

async function paramsDialog(g) {
  let d;
  try { d = await api(`/api/groups/${g.id}/params`); } catch (e) { return toast(e.message, true); }
  const body = openDialog('模型参数：' + g.name,
    `<p class="muted small">参数对该组所有版本生效。留空的参数继承全局配置，优先级：模型参数 → 全局参数 → 内置默认。</p><div class="grid params-grid" id="mParams"></div>`, [
    {
      text: '清空独立参数', cls: 'danger', onClick: async () => {
        if (!confirm('确定清空该模型的独立参数？')) return false;
        await api(`/api/groups/${g.id}/params`, { method: 'PUT', body: {} });
        toast('已清空'); loadModels();
      }
    },
    { text: '取消', onClick: () => true },
    {
      text: '保存', cls: 'primary', onClick: async () => {
        await api(`/api/groups/${g.id}/params`, { method: 'PUT', body: collectFields($('#mParams')) });
        toast('已保存'); loadModels();
      }
    },
  ]);
  renderFields($('#mParams', body), d.params || {}, d.inherit || {}, true);
  setupKV($('#mParams', body), d.inherit || {}, g);
}

// ---------- 模型介绍 ----------
let mdLibs;
function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement('script');
    s.src = src; s.onload = res; s.onerror = rej;
    document.head.appendChild(s);
  });
}
function ensureMarkdown() {
  mdLibs ??= Promise.all([
    loadScript('https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js'),
    loadScript('https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js'),
  ]).then(() => true, () => false);
  return mdLibs;
}
async function renderReadme(el, md) {
  md = (md || '').replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, ''); // 去掉 YAML 头
  if (await ensureMarkdown() && window.marked && window.DOMPurify) {
    el.innerHTML = DOMPurify.sanitize(marked.parse(md));
    el.querySelectorAll('a').forEach(a => { a.target = '_blank'; a.rel = 'noopener noreferrer'; });
  } else {
    el.innerHTML = `<pre style="white-space:pre-wrap">${esc(md)}</pre>`;
  }
}

function recsHTML(recs) {
  if (!recs?.length) return '<div class="recs-box muted small">未在说明中找到推荐运行参数。</div>';
  return `<div class="recs-box"><strong>推荐运行参数</strong> <span class="muted small">（自动提取，请核对出处；说明中常区分思考/非思考模式）</span>
    <table class="recs"><tr><th></th><th>参数</th><th>值</th><th>出处</th></tr>${recs.map((r, i) => `
      <tr><td><input type="checkbox" data-rec="${i}" checked></td><td>${esc(FIELD_LABEL[r.key] || r.key)}</td><td><strong>${r.value}</strong></td>
      <td class="small"><div class="muted">${esc(r.source)}</div>${esc(r.snippet)}</td></tr>`).join('')}</table>
    <button type="button" id="applyRecs" class="primary">应用选中项到该模型参数</button></div>`;
}

async function infoDialog(g, source, repo, refresh) {
  source ||= lsGet('infoSrc') || 'ms';
  const body = openDialog('模型介绍：' + g.name, `
    <div class="toolbar">
      <span class="seg"><button type="button" data-src="ms" class="${source === 'ms' ? 'active' : ''}">ModelScope</button><button type="button" data-src="hf" class="${source === 'hf' ? 'active' : ''}">HuggingFace</button></span>
      <select id="infoRepo" style="width:auto;max-width:100%"></select>
      <button type="button" id="infoRefresh">重新获取</button>
    </div>
    <div id="infoMeta" class="muted small"></div>
    <div id="infoRecs"></div>
    <div id="infoBody" class="readme">正在获取…</div>`);
  body.querySelectorAll('[data-src]').forEach(b => b.onclick = () => { lsSet('infoSrc', b.dataset.src); infoDialog(g, b.dataset.src); });
  $('#infoRefresh', body).onclick = () => infoDialog(g, source, $('#infoRepo').value, true);
  try {
    const q = new URLSearchParams({ source });
    if (repo) q.set('repo', repo);
    if (refresh) q.set('refresh', '1');
    const mi = await api(`/api/groups/${g.id}/info?${q}`);
    const sel = $('#infoRepo', body);
    const cands = mi.candidates || [];
    if (mi.repoId && !cands.some(c => c.repoId === mi.repoId)) cands.unshift({ repoId: mi.repoId });
    sel.innerHTML = cands.map(c => `<option value="${esc(c.repoId)}"${c.repoId === mi.repoId ? ' selected' : ''}>${esc(c.repoId)}${c.downloads ? ` (↓${c.downloads})` : ''}</option>`).join('') || '<option value="">无匹配结果</option>';
    sel.onchange = () => infoDialog(g, source, sel.value);
    $('#infoMeta', body).innerHTML = `搜索关键字：${esc(mi.keyword)}${mi.baseModel ? ' · 基础模型：' + esc(mi.baseModel) : ''} · ` +
      (mi.url ? `<a href="${esc(mi.url)}" target="_blank" rel="noopener">打开模型页</a> · ` : '') +
      `<a href="${esc(mi.searchUrl)}" target="_blank" rel="noopener">在网站中搜索</a> · 获取于 ${new Date(mi.fetchedAt).toLocaleString()}`;
    if (!mi.repoId) { $('#infoBody', body).textContent = '未找到匹配的模型，可点击「在网站中搜索」手动查找。'; return; }
    $('#infoRecs', body).innerHTML = recsHTML(mi.recommends);
    const btn = $('#applyRecs', body);
    if (btn) btn.onclick = async () => {
      try {
        const cur = (await api(`/api/groups/${g.id}/params`)).params || {};
        body.querySelectorAll('[data-rec]:checked').forEach(c => { const r = mi.recommends[c.dataset.rec]; cur[r.key] = r.value; });
        await api(`/api/groups/${g.id}/params`, { method: 'PUT', body: cur });
        toast('已应用到模型参数');
        loadModels();
      } catch (e) { toast(e.message, true); }
    };
    await renderReadme($('#infoBody', body), mi.readme);
  } catch (e) {
    $('#infoBody', body).textContent = '获取失败：' + e.message;
  }
}

// ---------- 运行实例 ----------
const STATUS_TEXT = { loading: '加载中', running: '运行中', stopping: '停止中', stopped: '已停止', error: '异常退出' };
async function loadInstances() {
  try { state.instances = await api('/api/instances'); } catch (e) { return; }
  const alive = state.instances.filter(i => ['loading', 'running'].includes(i.status)).length;
  $('#runCount').textContent = alive || '';
  if (!state.selected || !state.instances.some(i => i.id === state.selected)) {
    state.selected = state.instances.find(i => i.status !== 'stopped')?.id || state.instances[0]?.id || null;
  }
  renderInstances();
  renderModels();
  connectLogs();
}
function instLink(i) {
  const h = ['0.0.0.0', '::', ''].includes(i.host) ? location.hostname : i.host;
  return `http://${h.includes(':') ? `[${h}]` : h}:${i.port}`;
}
function renderInstances() {
  $('#instList').innerHTML = state.instances.map(i => {
    const alive = ALIVE.includes(i.status);
    return `<div class="inst${i.id === state.selected ? ' sel' : ''}" data-id="${i.id}">
      <div class="name"><strong>${esc(i.groupName)}</strong><span class="tag ${i.status}">${STATUS_TEXT[i.status] || i.status}</span><span class="tag">${(i.mode || '').toUpperCase()}</span>${i.vision ? '<span class="tag vis">视觉</span>' : ''}</div>
      ${i.groupName !== i.modelName ? `<div class="small">${esc(i.modelName)}</div>` : ''}
      <div class="muted small">端口 ${i.port} · PID ${i.pid} · 启动于 ${new Date(i.startedAt).toLocaleTimeString()}</div>
      <div class="muted small" data-mem="${i.id}"></div>
      ${alive ? `<div class="spd" data-speed="${i.id}">${speedHTML(i.speed)}</div>` : ''}
      ${i.status === 'running' ? accessHTML(i) : ''}
      ${i.exitMsg && !alive ? `<div class="small muted">${esc(i.exitMsg)}</div>` : ''}
      <div class="ops">
        ${alive ? `<button data-act="stop" class="danger">停止</button>` : `<button data-act="restart" class="primary">重新启动</button><button data-act="remove">移除</button>`}
      </div>
    </div>`;
  }).join('') || '<div class="muted">暂无运行实例，请在「模型」页启动模型。</div>';
  updateInstanceMem();
}
// speedHTML 显示实时 token 速度：处理提示（预填充）的进度与速度、生成速度，空闲时显示上次请求的统计
function speedHTML(sp) {
  if (!sp) return '';
  const f = v => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
  const multi = sp.busy > 1 ? ` · ${sp.busy} 个请求` : '';
  if (state.config?.noLiveSpeed && sp.state !== 'idle') return `<span class="spd-tag p">处理中</span>` +
    (sp.promptTps && sp.promptPct < 1 ? `提示 ${f(sp.promptTps)} t/s · ${(sp.promptPct * 100).toFixed(0)}%` : '<span class="muted">实时速度已关闭，结束后显示统计</span>') + multi;
  if (sp.state === 'prompt') return `<span class="spd-tag p">处理提示</span>` +
    (sp.promptTps ? `<b class="spd-v">${f(sp.promptTps)}</b> t/s · ${(sp.promptPct * 100).toFixed(0)}%（${sp.promptDone} token）` : '<span class="muted">读取输入中…</span>') + multi;
  if (sp.state === 'gen') return `<span class="spd-tag g">生成中</span>` +
    (sp.genTps ? `<b class="spd-v">${f(sp.genTps)}</b> t/s · 已生成 ${sp.genTokens}` : `<span class="muted">${sp.slotsApi ? '计算中…' : '当前版本不提供实时生成速度'}</span>`) + multi;
  const l = sp.last;
  if (!l) return '<span class="spd-tag">空闲</span><span class="muted">等待请求</span>';
  return `<span class="spd-tag">空闲</span><span title="${esc('上次请求：' + new Date(l.at).toLocaleTimeString())}">上次 生成 <b>${f(l.genTps)}</b> t/s（${l.genTokens} token）· 提示 ${f(l.promptTps)} t/s（${l.promptTokens} token）</span>`;
}
// pollSpeed 有实例运行时每秒刷新速度（只更新速度行，不重绘卡片）
async function pollSpeed() {
  const alive = state.instances.some(i => ALIVE.includes(i.status));
  if (alive && !document.hidden) {
    try {
      for (const i of await api('/api/instances')) {
        const cur = state.instances.find(x => x.id === i.id);
        if (cur) cur.speed = i.speed;
        const el = document.querySelector(`[data-speed="${i.id}"]`);
        if (el) el.innerHTML = speedHTML(i.speed);
      }
    } catch (e) { }
  }
  setTimeout(pollSpeed, 1000);
}

// accessHTML 显示接入 AI 工具所需的信息：接口地址（Base URL）、模型名（-a 别名）、API Key，均可复制
function accessHTML(i) {
  const base = instLink(i) + '/v1';
  const alias = instArg(i, '-a', '--alias') || i.modelName;
  const key = instArg(i, '--api-key');
  const row = (label, val, show, tip) => `<div class="acc-row"><span class="acc-k">${label}</span>` +
    `<code class="acc-v" title="${esc(tip || val)}">${esc(show ?? val)}</code>` +
    (val ? `<button type="button" class="acc-copy" data-copytext="${esc(val)}" title="复制">复制</button>` : '') + '</div>';
  return `<div class="acc">
      ${row('接口地址', base, null, 'OpenAI 兼容接口（Base URL），填到 AI 工具的“API 地址”')}
      ${row('模型名', alias, null, '填到 AI 工具的“模型名称”；可在模型参数「模型别名 -a」中修改')}
      ${key ? row('API Key', key, '••••••' + key.slice(-4), '已在参数中设置 --api-key') : row('API Key', '', '未设置（工具要求必填时随便填一个）')}
      <div class="small muted"><a href="${instLink(i)}" target="_blank" rel="noopener">打开内置聊天页面</a></div>
    </div>`;
}
function updateInstanceMem() {
  const s = state.stats;
  if (!s) return;
  document.querySelectorAll('[data-mem]').forEach(el => {
    const id = el.dataset.mem;
    el.textContent = s.procMem?.[id] ? `进程内存 ${fmtBytes(s.procMem[id])} · CPU ${(s.procCpu?.[id] || 0).toFixed(0)}%` : '';
  });
}
$('#instList').onclick = async e => {
  const cp = e.target.closest('[data-copytext]');
  if (cp) return copyText(cp.dataset.copytext);
  const card = e.target.closest('.inst');
  if (!card) return;
  const id = card.dataset.id;
  const btn = e.target.closest('button[data-act]');
  if (!btn) {
    if (state.selected !== id) { state.selected = id; renderInstances(); connectLogs(true); }
    return;
  }
  btn.disabled = true;
  try {
    if (btn.dataset.act === 'stop') await stopInstance(id);
    if (btn.dataset.act === 'remove') { await api(`/api/instances/${id}`, { method: 'DELETE' }); await loadInstances(); }
    if (btn.dataset.act === 'restart') {
      const inst = state.instances.find(i => i.id === id);
      await api(`/api/groups/${id}/start`, { method: 'POST', body: { variant: inst.modelPath } });
      state.selected = id;
      await loadInstances();
      connectLogs(true);
    }
  } catch (err) { toast(err.message, true); }
  btn.disabled = false;
};
async function stopInstance(id) {
  try {
    toast('正在停止…');
    await api(`/api/instances/${id}/stop`, { method: 'POST' });
    toast('已停止');
  } catch (e) { toast(e.message, true); }
  loadInstances();
}

// ---------- 日志 ----------
// 日志通过 SSE 批量接收，DOM 中只保留最近 maxLogLines 行以保证页面流畅。
let logKey = '';
let lineCount = 0;
function connectLogs(force) {
  const inst = state.instances.find(i => i.id === state.selected);
  const key = inst ? inst.id + '@' + inst.startedAt : '';
  if (!force && key === logKey) return;
  logKey = key;
  if (state.es) { state.es.close(); state.es = null; }
  const view = $('#logView');
  view.textContent = '';
  lineCount = 0;
  diagReset();
  $('#logTitle').textContent = inst ? '日志：' + inst.modelName : '日志';
  if (!inst) return;
  const es = new EventSource(`/api/instances/${inst.id}/logs`);
  es.onmessage = ev => appendLogs(JSON.parse(ev.data));
  es.onopen = () => { view.textContent = ''; lineCount = 0; diagReset(); }; // 重连时服务端会重发历史
  state.es = es;
}
function lineClass(t) {
  if (t.startsWith('[面板]') || t.startsWith('$ ') || t.startsWith('& ')) return 'p';
  if (/error|failed|fatal|out of memory/i.test(t)) return 'e';
  if (/warn/i.test(t)) return 'w';
  return '';
}
function appendLogs(lines) {
  if (!lines || !lines.length) return;
  const view = $('#logView');
  const max = state.config?.maxLogLines || 1000;
  if (lines.length > max) lines = lines.slice(-max);
  const frag = document.createDocumentFragment();
  for (const l of lines) {
    diagLine(l.t);
    const div = document.createElement('div');
    const c = lineClass(l.t);
    if (c) div.className = c;
    div.textContent = l.t;
    frag.appendChild(div);
  }
  view.appendChild(frag);
  lineCount += lines.length;
  while (lineCount > max) { view.firstChild.remove(); lineCount--; }
  $('#logInfo').textContent = `显示最近 ${lineCount} 行（上限 ${max}）`;
  if ($('#autoScroll').checked) view.scrollTop = view.scrollHeight;
}
$('#btnClearLog').onclick = () => { $('#logView').textContent = ''; lineCount = 0; };
$('#wrapLog').onchange = e => $('#logView').classList.toggle('wrap', e.target.checked);

// ---------- 日志诊断 ----------
// 识别日志中的常见错误/警告（上下文不足、显存不足、-fit 无效、参数不支持等），结合模型结构（KV 估算）
// 与当前显存/内存余量给出原因和建议值，可一键写入模型参数并重启。只在前端处理当前查看的实例日志。
const diag = { hints: new Map(), timer: null, dismissed: new Set() };
const GiB = 1073741824, MiB = 1048576;
function diagReset() { diag.hints.clear(); renderDiag(); }
function instArg(inst, ...flags) {
  const a = inst?.args || [];
  for (let i = a.length - 2; i >= 0; i--) if (flags.includes(a[i])) return a[i + 1];
  return '';
}
const LOG_RULES = [
  { kind: 'ctx', re: /request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)/,
    take: (m, h) => ({ need: Math.max(+m[1], h?.need || 0), cur: +m[2] }) },
  { kind: 'oom', re: /out of memory|cudaMalloc failed|failed to allocate .*buffer|unable to allocate|ErrorOutOfDeviceMemory|not enough memory/i, take: () => ({}) },
  { kind: 'gpucrash', re: /CUDA error: (.+)|ErrorDeviceLost|vk::DeviceLostError|unspecified launch failure|failed to launch on the GPU/i,
    take: (m, h) => ({ msg: h?.msg || (m[1] || m[0]).trim() }) },
  { kind: 'fit', re: /failed to fit params.*n_gpu_layers already set by user/, take: () => ({}) },
  { kind: 'arg', re: /(?:invalid|unknown) argument:?\s+(\S+)|unrecognized (?:argument|option)\s+'?([^\s']+)/i, take: m => ({ arg: m[1] || m[2] }) },
  { kind: 'train', re: /n_ctx_seq \((\d+)\) > n_ctx_train \((\d+)\)/, take: m => ({ ctx: +m[1], train: +m[2] }) },
  { kind: 'imgmin', re: /require at minimum (\d+) image tokens/, take: m => ({ n: +m[1] }) },
];
function diagLine(t) {
  for (const r of LOG_RULES) {
    const m = t.match(r.re);
    if (!m) continue;
    const old = diag.hints.get(r.kind);
    diag.hints.set(r.kind, { ...old, ...r.take(m, old), count: (old?.count || 0) + 1 });
    clearTimeout(diag.timer);
    diag.timer = setTimeout(renderDiag, 300);
  }
}

// ctxStep 返回不小于 n 的常用上下文长度
function ctxStep(n) {
  for (const c of [8192, 12288, 16384, 24576, 32768, 40960, 49152, 65536, 81920, 98304, 131072, 196608, 262144]) if (c >= n) return c;
  return Math.ceil(n / 65536) * 65536;
}
// memRoom 返回当前可用显存/内存（显存为全部显卡剩余之和；无监控数据时为 null）
function memRoom() {
  const s = state.stats || {};
  const gpus = (s.gpus || []).filter(g => g.memTotal);
  return {
    vram: gpus.length ? gpus.reduce((n, g) => n + g.memTotal - g.memUsed, 0) : null,
    ram: s.memTotal ? s.memTotal - s.memUsed : null,
  };
}

// buildHint 生成某类诊断的展示内容：{level, title, html, acts:[{text, patch | fn}]}
async function buildHint(kind, h, inst) {
  const g = state.groups.find(x => x.id === inst.id);
  const arch = await loadArch(inst.id, inst.modelPath).then(d => d.arch).catch(() => null);
  const room = memRoom();
  const ctk = instArg(inst, '-ctk', '--cache-type-k') || 'f16', ctv = instArg(inst, '-ctv', '--cache-type-v') || 'f16';
  const kv = (c, k = ctk, v = ctv) => arch ? (arch.kPerToken * CT_BYTES[k] + arch.vPerToken * CT_BYTES[v]) / 2 * c : null;
  const onGPU = inst.mode !== 'cpu' && !inst.args.includes('-nkvo');
  const free = onGPU ? room.vram : room.ram, where = onGPU ? '显存' : '内存';
  const reserve = onGPU ? 300 * MiB : GiB;
  if (kind === 'ctx') {
    const np = Math.max(parseInt(instArg(inst, '-np', '--parallel'), 10) || 1, 1);
    const curTotal = parseInt(instArg(inst, '-c', '--ctx-size'), 10) || h.cur * np;
    // 请求长度 + 约 20% 留给回复，再取整到常用值
    const slot = ctxStep(Math.ceil(h.need * 1.2));
    const want = slot * np;
    const lines = [`一次请求有 <b>${h.need}</b> token，超过了每个槽位的上下文 <b>${h.cur}</b>` +
      (np > 1 ? `（-c ${curTotal} ÷ 并发槽 ${np}）` : '') + '。输入加回复都要放进上下文，建议至少 ' +
      `<b>${slot}</b>` + (np > 1 ? `（-c ${want}，或把并发槽数改为 1）` : '') + '。'];
    const acts = [];
    if (arch?.ctxTrain && slot > arch.ctxTrain) lines.push(`⚠ 已超过模型训练长度 ${arch.ctxTrain}，加大上下文效果会变差，建议在客户端减少历史消息或附件。`);
    if (arch) {
      const add = kv(want) - kv(curTotal), add8 = kv(want, 'q8_0', 'q8_0') - kv(curTotal);
      const fits = b => free == null ? null : b <= free - reserve;
      lines.push(`KV 缓存：当前 ${fmtBytes(kv(curTotal))}（${ctk === ctv ? ctk : ctk + '/' + ctv}）→ ${want} 时 ${fmtBytes(kv(want))}，增加 ${fmtBytes(Math.max(add, 0))}；` +
        `改用 q8_0 为 ${fmtBytes(kv(want, 'q8_0', 'q8_0'))}。` + (free != null ? `当前${where}剩余约 ${fmtBytes(free)}。` : `（未取得${where}余量，请自行确认）`));
      if (fits(add) !== false) acts.push({ text: `上下文改为 ${want}`, primary: true, patch: { ctxSize: want } });
      if (ctk !== 'q8_0' && fits(add8) !== false) acts.push({ text: `上下文 ${want} + KV q8_0`, primary: fits(add) === false, patch: { ctxSize: want, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0' } });
      if (fits(add8) === false) {
        lines.push(`${where}放不下更大的 KV 缓存。可选：KV 缓存改放内存（-nkvo，会变慢）` +
          (room.ram != null ? `，内存剩余约 ${fmtBytes(room.ram)}` : '') + '；或用「推荐配置」重新计算 GPU 层数。');
        if (onGPU && (room.ram == null || kv(want, 'q8_0', 'q8_0') < room.ram - GiB))
          acts.push({ text: `上下文 ${want} + KV q8_0 放内存`, patch: { ctxSize: want, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', kvOffload: false } });
      }
    } else acts.push({ text: `上下文改为 ${want}`, primary: true, patch: { ctxSize: want } });
    const img = instArg(inst, '--image-max-tokens');
    if (inst.vision) lines.push(img ? `单张图片已限制为最多 ${img} token，超出部分主要来自文字（历史消息、文件、工具定义）。`
      : '视觉模型的大图可能单张上万 token，可在参数中设置「图片最多 token」（如 1024~2048）。');
    lines.push('也可以在客户端限制携带的历史消息条数，减少单次请求长度。');
    return { level: 'e', title: `上下文不足：请求 ${h.need} token > 上下文 ${h.cur}`, html: lines.join('<br>'), acts };
  }
  if (kind === 'oom') {
    const c = parseInt(instArg(inst, '-c', '--ctx-size'), 10) || 0;
    const lines = [`启动或运行时${where}不足。`];
    const acts = [];
    if (arch && c) lines.push(`当前上下文 ${c} 的 KV 缓存约 ${fmtBytes(kv(c))}，改用 q8_0 约 ${fmtBytes(kv(c, 'q8_0', 'q8_0'))}。`);
    if (ctk !== 'q8_0') acts.push({ text: 'KV 缓存改为 q8_0', primary: true, patch: { cacheTypeK: 'q8_0', cacheTypeV: 'q8_0' } });
    if (c > 8192) acts.push({ text: `上下文减半为 ${Math.max(4096, c / 2)}`, patch: { ctxSize: Math.max(4096, c / 2) } });
    if (onGPU && instArg(inst, '-ngl', '--n-gpu-layers') !== 'auto') acts.push({ text: 'GPU 层数改为 auto（自动适配）', patch: { nGpuLayers: 'auto', fit: 'on' } });
    lines.push('也可以打开「推荐配置」按硬件重新计算 GPU 层数、MoE 专家放置与上下文。');
    if (g) acts.push({ text: '打开推荐配置', fn: () => openRec(g, inst.modelPath) });
    return { level: 'e', title: '显存/内存不足', html: lines.join('<br>'), acts };
  }
  if (kind === 'gpucrash') {
    const acts = [], lines = [`显卡计算出错：<code>${esc(h.msg)}</code>，进程通常随即崩溃（Windows 退出码 0xc0000409）。`];
    const imgMin = +instArg(inst, '--image-min-tokens') || 0, imgMax = +instArg(inst, '--image-max-tokens') || 0;
    if (inst.vision) {
      lines.push('启用了视觉且发生在处理请求时，多半是视觉编码大图时显存/计算资源不足' +
        (imgMin ? `（「图片最少 token」${imgMin} 会把小图也放大）` : '') + '。');
      if (imgMin || !imgMax || imgMax > 1024)
        acts.push({ text: '图片最多 1024、取消最少限制', primary: true, patch: { imageMaxTokens: 1024, imageMinTokens: undefined } });
      if (!inst.args.includes('--no-mmproj-offload'))
        acts.push({ text: '视觉编码改用 CPU', primary: !acts.length, patch: { mmprojOffload: false } });
    }
    const ub = parseInt(instArg(inst, '-ub', '--ubatch-size'), 10) || 512;
    if (ub > 256) acts.push({ text: '物理批大小改为 256', primary: !acts.length, patch: { ubatchSize: 256 } });
    lines.push('其它可能：显存余量太小（可降低上下文或 GPU 层数，留出 0.5~1GB）；显卡驱动或 llama.cpp 版本问题（建议更新）；' +
      'Windows 下单次计算超过约 2 秒触发驱动超时重置（TDR），笔记本小显存显卡较常见，减小图片和批大小可缓解。');
    return { level: 'e', title: '显卡计算出错导致崩溃', html: lines.join('<br>'), acts };
  }
  if (kind === 'fit') return {
    level: 'w', title: '-fit 未生效：GPU 层数已手动指定',
    html: `已指定 -ngl ${esc(instArg(inst, '-ngl', '--n-gpu-layers'))}，自动适配显存（-fit，新版默认开启）放弃调整，按指定参数运行。不影响使用；要消除警告可关闭 -fit，或把 GPU 层数改为 auto 让它自动计算。`,
    acts: [{ text: '关闭自动适配（-fit off）', primary: true, patch: { fit: 'off' } }, { text: 'GPU 层数改为 auto', patch: { nGpuLayers: 'auto' } }],
  };
  if (kind === 'arg') return {
    level: 'e', title: `当前 llama.cpp 不支持参数 ${h.arg}`,
    html: `程序版本较旧，不认识 <code>${esc(h.arg)}</code>。可在「全局设置 → llama.cpp 更新」升级，或在模型参数 / 全局参数 / 附加参数中去掉该项。`,
    acts: [{ text: '检查更新', primary: true, fn: () => { switchTab('settings'); checkUpdate(true); $('#updTargets')?.scrollIntoView({ block: 'center' }); } }],
  };
  if (kind === 'train') return {
    level: 'w', title: `上下文 ${h.ctx} 超过模型训练长度 ${h.train}`,
    html: `超出训练长度的部分模型可能理解变差、胡言乱语。除非模型说明支持扩展（如 YaRN），建议上下文不超过 ${h.train}。`,
    acts: [{ text: `上下文改为 ${h.train}`, primary: true, patch: { ctxSize: h.train } }],
  };
  if (kind === 'imgmin') return instArg(inst, '--image-min-tokens') ? null : {
    level: 'i', title: `视觉模型建议图片至少 ${h.n} token`,
    html: `需要定位物体（grounding，输出坐标框）时，图片 token 少于 ${h.n} 会影响准确度；只做看图描述、OCR 可忽略。每张图会多占上下文。`,
    acts: [{ text: `图片最少 token 设为 ${h.n}`, patch: { imageMinTokens: h.n, ...(+instArg(inst, '--image-max-tokens') < h.n && instArg(inst, '--image-max-tokens') ? { imageMaxTokens: h.n } : {}) } }],
  };
  return null;
}

let diagSeq = 0;
async function renderDiag() {
  const box = $('#logHints');
  const inst = state.instances.find(i => i.id === state.selected);
  const key = inst ? inst.id + '@' + inst.startedAt : '';
  const kinds = [...diag.hints.keys()].filter(k => !diag.dismissed.has(key + k));
  if (!inst || !kinds.length) { box.hidden = true; box.innerHTML = ''; return; }
  const my = ++diagSeq;
  const LV = { e: 0, w: 1, i: 2 };
  const items = (await Promise.all(kinds.map(async k => [k, await buildHint(k, diag.hints.get(k), inst)])))
    .filter(x => x[1]).sort((a, b) => LV[a[1].level] - LV[b[1].level]); // 错误在前
  if (my !== diagSeq) return;
  box.hidden = !items.length;
  const ICON = { e: '⛔', w: '⚠️', i: '💡' };
  box.innerHTML = items.map(([k, h], i) => `<div class="hint ${h.level}" data-k="${k}">
      <div class="hint-head">${ICON[h.level]} <b>${esc(h.title)}</b>${diag.hints.get(k).count > 1 ? `<span class="muted small">×${diag.hints.get(k).count}</span>` : ''}
        <button type="button" class="hint-x" data-dismiss="${k}" title="忽略">×</button></div>
      <div class="hint-body">${h.html}</div>
      ${h.acts.length ? `<div class="hint-acts">${h.acts.map((a, j) => `<button type="button" class="${a.primary ? 'primary' : ''}" data-hint="${i}:${j}"
        title="${a.patch ? esc('写入模型参数：' + Object.entries(a.patch).map(([pk, pv]) => (FIELD_LABEL[pk] || pk) + (pv === undefined ? '（清除，来自全局参数时一并移除）' : ' = ' + pv)).join('，')) : ''}">${esc(a.text)}</button>`).join('')}
        <span class="muted small">写入「${esc(inst.groupName)}」的模型参数并重启</span></div>` : ''}
    </div>`).join('');
  box.onclick = async e => {
    const x = e.target.closest('[data-dismiss]');
    if (x) { diag.dismissed.add(key + x.dataset.dismiss); renderDiag(); return; }
    const b = e.target.closest('[data-hint]');
    if (!b) return;
    const [i, j] = b.dataset.hint.split(':').map(Number);
    const act = items[i][1].acts[j];
    if (act.fn) return act.fn();
    b.disabled = true;
    try { await applyHintPatch(inst, act.patch); } catch (err) { toast(err.message, true); }
    b.disabled = false;
  };
}

// applyHintPatch 合并写入模型参数，运行中的实例先停止再以原版本重新启动
// 要清除的参数（值为 undefined）若来自全局参数，同时从全局参数中移除，否则模型参数留空仍会继承
async function applyHintPatch(inst, patch) {
  const d = await api(`/api/groups/${inst.id}/params`);
  await api(`/api/groups/${inst.id}/params`, { method: 'PUT', body: { ...(d.params || {}), ...patch } });
  const clear = Object.keys(patch).filter(k => patch[k] === undefined);
  const c = clear.length ? (await api('/api/config')).config : null;
  const fromGlobal = clear.filter(k => c?.global?.[k] !== undefined);
  if (fromGlobal.length) {
    fromGlobal.forEach(k => delete c.global[k]);
    await api('/api/config', { method: 'PUT', body: c });
    await loadConfig();
    toast('已同时从全局参数中移除：' + fromGlobal.map(k => FIELD_LABEL[k] || k).join('、'));
  }
  if (ALIVE.includes(inst.status)) {
    toast('已写入模型参数，正在重启…');
    await api(`/api/instances/${inst.id}/stop`, { method: 'POST' });
    for (let t = 0; t < 40; t++) {
      await new Promise(r => setTimeout(r, 500));
      const cur = (await api('/api/instances')).find(i => i.id === inst.id);
      if (!cur || !ALIVE.includes(cur.status)) break;
    }
  }
  await api(`/api/groups/${inst.id}/start`, { method: 'POST', body: { variant: inst.modelPath } });
  toast('已按新参数启动：' + inst.groupName);
  state.selected = inst.id;
  await loadInstances();
  connectLogs(true);
  loadModels();
}

// ---------- 设置 ----------
function renderDirs(dirs) {
  $('#dirList').innerHTML = dirs.map(d => `<div class="dir-item"><div class="dir-row"><input value="${esc(d)}" data-dir spellcheck="false"><button type="button" data-pickdir>选择…</button><button type="button" class="danger" data-deldir>删除</button></div><div class="dir-st small" data-st></div></div>`).join('') ||
    '<div class="muted small">尚未添加模型目录</div>';
  if (dirs.length) loadDirStatus();
}
// 目录状态：模型数量、网络目录的实际路径、不可访问的原因
async function loadDirStatus(cached) {
  let sts;
  try { sts = await api('/api/dirs' + (cached ? '?cached=1' : '')); } catch { return; }
  document.querySelectorAll('#dirList .dir-item').forEach(el => {
    const st = sts.find(x => x.dir === el.querySelector('[data-dir]').value.trim());
    const box = el.querySelector('[data-st]');
    if (!st) { box.textContent = ''; return; }
    const via = st.path && st.path !== st.dir ? ` · 实际路径 ${esc(st.path)}` : '';
    box.innerHTML = (st.net ? '🌐 网络目录 · ' : '') +
      (st.error ? `<span class="hot">${esc(st.error)}</span>` : `<span class="muted">${st.count} 个模型文件${via}</span>`);
  });
  return sts;
}
function currentDirs() {
  return [...document.querySelectorAll('#dirList [data-dir]')].map(i => i.value.trim()).filter(Boolean);
}
$('#dirList').onclick = async e => {
  const row = e.target.closest('.dir-item');
  if (!row) return;
  if (e.target.matches('[data-deldir]')) { row.remove(); if (!currentDirs().length) renderDirs([]); }
  if (e.target.matches('[data-pickdir]')) {
    const p = await pickPath('选择模型目录', row.querySelector('input').value, 'dir');
    if (p) row.querySelector('input').value = p;
  }
};
$('#btnAddDir').onclick = async () => {
  const dirs = currentDirs();
  const p = await pickPath('添加模型目录', dirs[dirs.length - 1] || '', 'dir');
  if (!p) return;
  if (!dirs.includes(p)) dirs.push(p);
  renderDirs(dirs);
  try { await saveSettings(true); toast('已添加目录并保存'); loadModels(); } catch (err) { toast(err.message, true); }
};
document.querySelectorAll('[data-pick]').forEach(b => b.onclick = async () => {
  const input = $('#settingsForm')[b.dataset.pick];
  const p = await pickPath('选择 llama-server（' + (b.dataset.pick === 'serverPathGpu' ? 'GPU 版' : 'CPU 版') + '）', input.value, 'server');
  if (p) input.value = p;
});

async function loadConfig() {
  const d = await api('/api/config');
  state.config = d.config;
  state.defaults = d.defaults;
  state.os = d.os;
  const f = $('#settingsForm');
  f.serverPathGpu.value = d.config.serverPathGpu || '';
  f.serverPathCpu.value = d.config.serverPathCpu || '';
  renderDirs(d.config.modelDirs || []);
  f.allowMulti.checked = !!d.config.allowMulti;
  f.liveSpeed.checked = !d.config.noLiveSpeed;
  f.maxLogLines.value = d.config.maxLogLines;
  f.basePort.value = d.config.basePort;
  f.hfEndpoint.value = d.config.hfEndpoint || '';
  f.proxy.value = d.config.proxy || '';
  f.proxyAll.checked = !!d.config.proxyAll;
  f.githubProxy.value = d.config.githubProxy || '';
  f.githubMirror.value = d.config.githubMirror || '';
  f.autoUpdate.checked = !!d.config.autoUpdate;
  renderFields($('#globalParams'), d.config.global || {}, d.defaults, false);
  setupGlobalKV();
}
function probeHTML(s) {
  if (!s) return '';
  if (s.error && !s.path) return `<span class="hot">${esc(s.error)}</span>`;
  return `路径：${esc(s.path)} · 版本：${esc(s.version || '未知')}` +
    (s.devices?.length ? `<br>设备：${s.devices.map(esc).join('；')}` : '<br>设备：无 GPU 设备（仅 CPU）') +
    (s.error ? `<br><span class="hot">${esc(s.error)}</span>` : '');
}
async function probeServer(refresh) {
  $('#infoGpu').textContent = '检测中…';
  try {
    const s = await api('/api/server' + (refresh ? '?refresh=1' : ''));
    state.server = s;
    $('#infoGpu').innerHTML = probeHTML(s.gpu) + (s.gpuOk ? '' : '<br><span class="hot">GPU 不可用，模型将以 CPU 方式运行</span>');
    $('#infoCpu').innerHTML = s.cpu ? probeHTML(s.cpu) : '未配置';
  } catch (e) { $('#infoGpu').textContent = e.message; }
}
$('#btnProbe').onclick = async () => {
  try {
    await saveSettings(true);
    await probeServer(true);
    renderFields($('#globalParams'), state.config.global || {}, state.defaults, false);
    setupGlobalKV();
  } catch (e) { toast(e.message, true); }
};
async function saveSettings(silent) {
  const f = $('#settingsForm');
  const cfg = {
    serverPathGpu: f.serverPathGpu.value.trim(),
    serverPathCpu: f.serverPathCpu.value.trim(),
    modelDirs: currentDirs(),
    allowMulti: f.allowMulti.checked,
    noLiveSpeed: !f.liveSpeed.checked,
    maxLogLines: parseInt(f.maxLogLines.value, 10) || 1000,
    basePort: parseInt(f.basePort.value, 10) || 8080,
    hfEndpoint: f.hfEndpoint.value.trim(),
    proxy: f.proxy.value.trim(),
    proxyAll: f.proxyAll.checked,
    githubProxy: f.githubProxy.value.trim(),
    githubMirror: f.githubMirror.value.trim(),
    autoUpdate: f.autoUpdate.checked,
    global: collectFields($('#globalParams')),
  };
  await api('/api/config', { method: 'PUT', body: cfg });
  await loadConfig();
  if (!silent) toast('设置已保存');
}
$('#settingsForm').onsubmit = async e => {
  e.preventDefault();
  try { await saveSettings(); await probeServer(true); loadModels(); } catch (err) { toast(err.message, true); }
};

// ---------- 推荐配置 ----------
// 填入内存、显存并选择模型，由服务端读取 GGUF 文件头估算占用，返回推荐参数、命令与原因说明。
const PLAN_TEXT = { gpu: '全部在 GPU', moe: 'GPU + MoE 专家在 CPU', partial: 'GPU + CPU 分层', cpu: '纯 CPU' };
const rc = { filled: false, last: null };
// recGroups 刷新模型下拉框，保留当前选择。
function recGroups(gid, variant) {
  const gs = state.groups || [];
  const sel = $('#rcGroup');
  const cur = gid || sel.value;
  sel.innerHTML = gs.length ? gs.map(g => `<option value="${g.id}">${esc(g.name)}${g.variants.length > 1 ? `（${g.variants.length} 个版本）` : ''}</option>`).join('')
    : '<option value="">（没有模型，请先添加模型目录）</option>';
  if (cur && gs.some(g => g.id === cur)) sel.value = cur;
  recVariants(variant || (gid ? '' : $('#rcVariant').value));
}
function recVariants(variant) {
  const g = state.groups.find(x => x.id === $('#rcGroup').value);
  const vs = g?.variants || [];
  $('#rcVariant').innerHTML = vs.map(v => `<option value="${esc(v.path)}">${esc(v.quant || v.name)} · ${fmtBytes(v.size)}${v.path === g.lastVariant ? '（上次运行）' : ''}</option>`).join('');
  const want = [variant, g?.lastVariant].find(p => p && vs.some(v => v.path === p));
  if (want) $('#rcVariant').value = want;
  $('#rcVisionBox').hidden = !g?.mmprojs?.length;
  $('#rcVision').checked = !!g?.mmprojs?.length;
}
$('#rcGroup').onchange = () => recVariants();

// 内存规格：选具体规格（如 DDR4-3200）即确定传输率，带宽 = 传输率(MT/s) × 8 字节 × 通道数；
// LPDDR 按每 64 位位宽计一个通道。Apple 芯片为统一内存，带宽按型号。
const MEM_SPECS = [
  ['ddr3', 'DDR3', [1066, 1333, 1600, 1866]],
  ['ddr4', 'DDR4', [2133, 2400, 2666, 2933, 3200, 3600]],
  ['ddr5', 'DDR5', [4800, 5200, 5600, 6000, 6400, 7200, 8000]],
  ['lpddr4x', 'LPDDR4X', [3733, 4266]],
  ['lpddr5', 'LPDDR5', [5500, 6400]],
  ['lpddr5x', 'LPDDR5X', [7500, 8533]],
];
const APPLE_CHIPS = [['M1', 68], ['M1 Pro', 200], ['M1 Max', 400], ['M2', 100], ['M2 Pro', 200], ['M2 Max', 400], ['M3', 100], ['M3 Pro', 150], ['M3 Max', 400],
  ['M4', 120], ['M4 Pro', 273], ['M4 Max', 546], ['M5', 153], ['M1 Ultra', 800], ['M2 Ultra', 800], ['M3 Ultra', 819]];
const memOpt = (type, label, mts, extra = '') =>
  `<option value="${type}-${mts}">${label}-${mts}（每通道 ${(mts * 8 / 1000).toFixed(1)} GB/s）${extra}</option>`;
$('#rcMemType').innerHTML = '<option value="">未知（不估算速度）</option>' +
  MEM_SPECS.map(([t, l, list]) => `<optgroup label="${l}${t.startsWith('lp') ? '（轻薄本/手机，板载内存）' : ''}">${list.map(m => memOpt(t, l, m)).join('')}</optgroup>`).join('') +
  `<optgroup label="Apple 芯片（统一内存）">${APPLE_CHIPS.map(([n, bw]) => `<option value="apple:${n}">Apple ${n}（${bw} GB/s）</option>`).join('')}</optgroup>`;
function memTypeInfo() {
  const v = $('#rcMemType').value;
  if (v.startsWith('apple:')) {
    const c = APPLE_CHIPS.find(x => x[0] === v.slice(6));
    return { apple: true, name: 'Apple ' + c[0], bw: c[1] };
  }
  const [t, mts] = v.split('-');
  const spec = MEM_SPECS.find(x => x[0] === t);
  return spec && +mts ? { type: t, label: spec[1] + '-' + mts, mts: +mts } : null;
}
// selectMemSpec 选中检测到的规格；列表中没有该速率时追加一项“本机检测”。
function selectMemSpec(type, mts) {
  const spec = MEM_SPECS.find(x => x[0] === type);
  if (!spec) return false;
  if (!mts) mts = spec[2][Math.floor(spec[2].length / 2)];
  const sel = $('#rcMemType'), v = `${type}-${mts}`;
  if (![...sel.options].some(o => o.value === v)) {
    const g = [...sel.querySelectorAll('optgroup')].find(x => x.label.startsWith(spec[1]));
    g?.insertAdjacentHTML('afterbegin', memOpt(type, spec[1], mts, '（本机检测）'));
  }
  sel.value = v;
  return true;
}
// recMemCalc 按规格与通道计算带宽（带宽一栏可再手动修改）。
function recMemCalc() {
  const m = memTypeInfo();
  $('#rcChBox').hidden = !m || m.apple;
  if (!m) { $('#rcMemBW').value = ''; $('#rcMemHint').textContent = ''; return; }
  if (m.apple) {
    $('#rcMemBW').value = m.bw;
    $('#rcUnified').checked = true;
    $('#rcMemHint').textContent = `${m.name} 为统一内存：显存与内存共用，显存一栏填 GPU 可用部分（macOS 默认约内存的 2/3~3/4）。`;
    return;
  }
  const ch = parseInt($('#rcMemCh').value, 10) || 2;
  $('#rcMemBW').value = Math.round(m.mts * 8 * ch / 100) / 10;
  $('#rcMemHint').textContent = `理论带宽 = ${m.mts} MT/s × 8 字节 × ${ch} 通道 ≈ ${$('#rcMemBW').value} GB/s。` +
    'CPU 参与计算时（纯 CPU、MoE 专家放 CPU、部分层放 GPU），生成速度基本与内存带宽成正比。';
}
function recMemName() {
  const m = memTypeInfo();
  if (!m) return '';
  if (m.apple) return m.name + ' 统一内存';
  const ch = $('#rcMemCh').selectedOptions[0]?.textContent.replace(/（.*/, '') || '';
  return `${m.label} ${ch}`;
}
$('#rcMemType').onchange = $('#rcMemCh').onchange = recMemCalc;
recMemCalc();

// recFillHw 用本机检测到的内存与显存填写表单。
async function recFillHw(silent) {
  let s;
  try { s = await api('/api/stats'); } catch (e) { if (!silent) toast(e.message, true); return; }
  const GB = 2 ** 30, r1 = x => Math.round(x * 10) / 10;
  const ram = s.memTotal / GB;
  const gpus = (s.gpus || []).filter(g => g.memTotal > 0);
  let vram = gpus.reduce((n, g) => n + g.memTotal, 0) / GB;
  // Apple 芯片：GPU 与 CPU 共用内存，macOS 默认允许 GPU 使用约 2/3（大内存约 3/4）
  const unified = state.os === 'darwin' && !gpus.length && state.host?.arch === 'arm64';
  if (unified) vram = ram * (ram > 36 ? 0.75 : 0.67);
  $('#rcRam').value = Math.round(ram);
  $('#rcVram').value = r1(vram);
  $('#rcUnified').checked = unified;
  rc.filled = true;
  // 内存规格（Windows 读 WMI；Linux 需 root 运行 dmidecode；macOS 按芯片型号）
  let ms = {};
  try { ms = await api('/api/memspec'); } catch { /* 忽略 */ }
  // Apple 芯片取名称最长的匹配（如 “M2 Pro” 优先于 “M2”）
  const chip = ms.type === 'apple' && APPLE_CHIPS.filter(([n]) => ms.chip?.includes(n)).sort((a, b) => b[0].length - a[0].length)[0];
  if (chip) {
    $('#rcMemType').value = 'apple:' + chip[0];
  } else if (selectMemSpec(ms.type === 'lpddr4' ? 'lpddr4x' : ms.type, ms.speed)) {
    if (ms.channels) $('#rcMemCh').value = String(ms.channels);
  }
  recMemCalc();
  if (unified) $('#rcVram').value = r1(vram);
  const notes = [ms.modules && ms.modules + ' 条', ms.type !== 'apple' && !ms.speed && '频率未检测到，按常见值', ms.modules && '通道数为推测'].filter(Boolean);
  const memText = ms.type ? ' · ' + recMemName() + (notes.length ? '（' + notes.join('，') + '）' : '') : ' · 内存规格未检测到，请手动选择';
  $('#rcHwInfo').textContent = '本机：内存 ' + r1(ram) + ' GB' + memText + ' · ' + (gpus.length
    ? gpus.map(g => `${g.name} ${r1(g.memTotal / GB)} GB`).join('，') + (gpus.length > 1 ? '（多卡按显存总和计算）' : '')
    : unified ? '统一内存，GPU 可用约 ' + r1(vram) + ' GB' : '未检测到显卡显存（有独立显卡时请手动填写）');
}
$('#btnRecHw').onclick = () => recFillHw();

async function recRun() {
  const gid = $('#rcGroup').value;
  if (!gid) return toast('请先选择模型（需要先在下方添加模型目录）', true);
  const body = {
    variant: $('#rcVariant').value,
    ramGB: parseFloat($('#rcRam').value),
    vramGB: parseFloat($('#rcVram').value) || 0,
    unified: $('#rcUnified').checked,
    ctx: parseInt($('#rcCtx').value, 10) || 0,
    users: parseInt($('#rcUsers').value, 10) || 1,
    vision: !$('#rcVisionBox').hidden && $('#rcVision').checked,
    memBW: parseFloat($('#rcMemBW').value) || 0,
    memName: recMemName(),
  };
  if (!(body.ramGB > 0)) return toast('请填写内存大小', true);
  const box = $('#rcRes'), btn = $('#btnRec');
  box.hidden = false;
  box.innerHTML = '<div class="muted">正在读取模型文件并计算…</div>';
  btn.disabled = true;
  try {
    const d = await api(`/api/groups/${gid}/recommend`, { method: 'POST', body });
    rc.last = { gid, d, body };
    renderRec();
  } catch (e) {
    box.innerHTML = `<div class="rec-warn">${esc(e.message)}</div>`;
  } finally { btn.disabled = false; }
}
$('#btnRec').onclick = recRun;
$('#rcfg').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.tagName === 'INPUT') { e.preventDefault(); recRun(); }
});

// memBar 画一条占用条：各项按硬件总量的比例，末尾斜线为预留。
function memBar(name, total, items, reserve) {
  const GB = 2 ** 30;
  const used = items.reduce((n, x) => n + x.v, 0);
  const pct = v => total > 0 ? Math.min(100, v / total * 100) : 0;
  const over = used + reserve > total;
  return `<span>${name}</span><div class="rec-bar${over ? ' over' : ''}" title="${esc(items.map(x => `${x.label} ${fmtBytes(x.v)}`).join('\n'))}">` +
    items.filter(x => x.v > 0).map(x => `<i class="${x.cls}" style="width:${pct(x.v)}%"></i>`).join('') +
    `<i style="flex:1"></i><i class="r" style="width:${pct(reserve)}%" title="预留 ${fmtBytes(reserve)}"></i></div>` +
    `<span class="${over ? 'hot' : ''}">${(used / GB).toFixed(1)} / ${(total / GB).toFixed(1)} GB</span>`;
}

function renderRec() {
  const { gid, d, body } = rc.last;
  const r = d.result, a = d.arch, m = d.model;
  const g = state.groups.find(x => x.id === gid);
  const GB = 2 ** 30;
  const cls = ['w', 'k', 'c', 'm'];
  const side = key => r.mem.map((x, i) => ({ label: x.label, v: body.unified ? x.gpu + x.cpu : x[key], cls: cls[i] }));
  let bars = '';
  if (body.unified) {
    bars = memBar('内存', body.ramGB * GB, side('cpu'), r.ramReserve);
  } else {
    if (r.plan !== 'cpu') bars += memBar('显存', body.vramGB * GB, side('gpu'), r.vramReserve);
    bars += memBar('内存', body.ramGB * GB, side('cpu'), r.ramReserve);
  }
  const legend = r.mem.map((x, i) => `<span style="--c:var(--rc-${cls[i]})">${esc(x.label)}</span>`).join('') +
    '<span style="--c:var(--line)">预留给系统/驱动</span>';
  const facts = [a.arch && '架构 ' + a.arch, a.layers + ' 层', a.ctxTrain && '训练上下文 ' + a.ctxTrain,
    a.experts ? `MoE ${a.experts} 选 ${a.expertsUsed}` : '稠密模型', '权重 ' + fmtBytes(a.total)].filter(Boolean);
  const flags = x => x.flag ? `<code>${esc(x.flag)}</code>` : '';
  $('#rcRes').innerHTML = `
    <div class="rec-sum"><span class="rec-plan ${r.plan}">${PLAN_TEXT[r.plan]}</span>
      <div style="flex:1"><div>${esc(r.summary)}</div><div class="speed">速度预期：${esc(r.speed)}</div></div>
      ${r.tps ? `<div class="rec-tps" title="按内存带宽估算的生成速度${r.tpsUpper ? '（只算了 CPU 部分，是上限）' : ''}">${r.tpsUpper ? '≤ ' : '≈ '}<b>${r.tps >= 10 ? Math.round(r.tps) : r.tps.toFixed(1)}</b> token/s</div>` : ''}</div>
    <div class="rec-model">${esc(m.file)} · ${facts.map(esc).join(' · ')}</div>
    <div class="rec-mem">${bars}</div>
    <div class="rec-legend">${legend}</div>
    ${r.warnings?.length || d.warn ? `<div class="rec-warn">${[...(r.warnings || []), d.warn].filter(Boolean).map(w => `<div>⚠ ${esc(w)}</div>`).join('')}</div>` : ''}
    <div><div class="cmd-box"><pre class="cmd" id="rcCmd">${esc(d.command)}</pre><button type="button" data-rccopy>复制</button></div>
      ${state.os === 'windows' ? '<div class="muted small">命令为 PowerShell 格式；在 cmd 中使用时去掉开头的「& 」。</div>' : ''}</div>
    <div class="rcfg-ops" style="margin-top:0">
      <button type="button" class="primary" data-rcapply>应用到「${esc(g?.name || m.name)}」的模型参数</button>
      <span class="muted small">只写入上面这些推荐项（运行方式、GPU 层数、上下文、KV 缓存等），其它模型参数保持不变</span>
    </div>
    <div class="sec-title" style="margin:4px 0 0">为什么这样设置</div>
    <div class="rec-why">${r.reasons.map(x => `<div><b>${esc(x.title)}${flags(x)}</b>${tipHTML(x.text)}</div>`).join('')}</div>`;
}
$('#rcRes').onclick = async e => {
  if (e.target.matches('[data-rccopy]')) return copyText($('#rcCmd').textContent);
  if (!e.target.matches('[data-rcapply]') || !rc.last) return;
  const { gid, d } = rc.last;
  e.target.disabled = true;
  try {
    const cur = (await api(`/api/groups/${gid}/params`)).params || {};
    // 先清掉与推荐相关的旧设置，避免残留（如之前设置的 -ncmoe）
    for (const k of ['mode', 'nGpuLayers', 'ctxSize', 'flashAttn', 'cacheTypeK', 'cacheTypeV', 'cpuMoe', 'nCpuMoe', 'parallel', 'kvOffload']) delete cur[k];
    await api(`/api/groups/${gid}/params`, { method: 'PUT', body: { ...cur, ...d.result.params } });
    toast('已写入该模型的参数，下次启动生效');
    loadModels();
  } catch (err) { toast(err.message, true); }
  finally { e.target.disabled = false; }
};
// openRec 从模型列表跳转到推荐配置并预选模型。
function openRec(g, variant) {
  switchTab('settings');
  recGroups(g.id, variant);
  $('#rcfg').scrollIntoView({ behavior: 'smooth', block: 'start' });
  if ($('#rcRam').value) recRun();
}

// ---------- llama.cpp 更新 ----------
// 打开页面检测一次（服务端缓存 30 分钟），设置页可手动检测；更新在服务端后台执行，前端轮询进度。
const upd = { check: null, timer: null, pick: {} };
function buildText(t) { return t.build ? 'b' + t.build : (t.version || '版本未知'); }
function updatable(c) { return (c?.targets || []).filter(t => t.hasUpdate && t.canUpdate && (t.asset || upd.pick[t.key])); }

// 测试 GitHub 连接（使用表单中尚未保存的代理与镜像）
$('#btnNetTest').onclick = async () => {
  const f = $('#settingsForm'), box = $('#netTestRes'), btn = $('#btnNetTest');
  btn.disabled = true;
  box.innerHTML = '<span class="muted">正在测试…（最长约 40 秒）</span>';
  const proxy = f.githubProxy.value.trim() || f.proxy.value.trim();
  try {
    const r = await api('/api/update/test', { method: 'POST', body: { proxy, mirror: f.githubMirror.value.trim() } });
    const item = (name, p) => `<div>${p.ok ? '<span class="ok-text">✔</span>' : '<span class="hot">✘</span>'} ${name}：${esc(p.detail || '')}${p.ms ? `（${p.ms} ms）` : ''}</div>`;
    const via = r.proxy ? `通过${esc(r.proxySource)} <code>${esc(r.proxy)}</code>` : '直连（未检测到任何代理）';
    let tip = '';
    if (!r.api.ok || !r.download.ok) {
      tip = r.mirror?.ok && r.api.ok ? '下载可以使用镜像，保存后即可更新。'
        : r.proxy ? '代理可能未运行或地址/端口不对：确认代理软件已启动，端口与软件中的“HTTP 端口 / 混合端口”一致。'
          : '无法直接访问 GitHub：请填写代理地址（代理软件中的 HTTP 或混合端口，如 http://127.0.0.1:7890），或打开代理软件的“系统代理”。';
    }
    box.innerHTML = `<div class="muted">${via}</div>` + item('GitHub API（检测更新）', r.api) + item('GitHub 下载', r.download) +
      (r.mirror ? item('镜像下载', r.mirror) : '') + (tip ? `<div class="hot">${esc(tip)}</div>` : '');
  } catch (e) { box.innerHTML = `<span class="hot">${esc(e.message)}</span>`; }
  finally { btn.disabled = false; }
};

async function checkUpdate(refresh) {
  $('#updInfo').textContent = '正在检测…';
  try {
    upd.check = await api('/api/update' + (refresh ? '?refresh=1' : ''));
  } catch (e) { $('#updInfo').innerHTML = `<span class="hot">${esc(e.message)}</span> · 可在上方设置 GitHub 代理或镜像，并点“测试连接”`; return null; }
  renderUpdate();
  if (upd.check.task?.running) pollUpdate();
  return upd.check;
}

function renderUpdate() {
  const c = upd.check;
  if (!c) return;
  const rel = c.release;
  $('#updInfo').innerHTML = c.error ? `<span class="hot">${esc(c.error)}</span> · 可在上方设置 GitHub 代理或镜像，并点“测试连接”` :
    `最新发布：<a href="${esc(rel.url)}" target="_blank" rel="noopener">${esc(rel.tag)}</a>（${new Date(rel.published).toLocaleString()}）· 检测于 ${new Date(c.checkedAt).toLocaleTimeString()}`;
  $('#updTargets').innerHTML = (c.targets || []).map(t => {
    const st = !t.path ? `<span class="muted">${esc(t.reason || '未找到程序')}</span>`
      : t.sameAs ? '<span class="muted">与 GPU 版为同一目录，一并更新</span>'
        : !rel ? '' : t.hasUpdate ? `<span class="tag loading">可更新到 ${esc(rel.tag)}</span>` : '<span class="tag running">已是最新</span>';
    const sel = t.path && !t.sameAs && rel && t.canUpdate ? `<label class="inline small" style="margin:6px 0 0">
        <input type="checkbox" data-upd="${t.key}" ${t.hasUpdate ? 'checked' : ''}> 更新包
        <select data-asset="${t.key}">${t.asset ? '' : '<option value="">请选择…</option>'}${(t.candidates || []).map(n =>
          `<option ${(upd.pick[t.key] || t.asset?.name) === n ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select></label>
      ${t.deps?.length ? `<div class="muted small">同时下载：${t.deps.map(d => esc(d.name) + '（' + fmtBytes(d.size) + '）').join('、')}</div>` : ''}` : '';
    return `<div class="upd-target"><div class="row"><b>${esc(t.label)}</b>
      ${t.path ? `<span class="small">${esc(t.path)}</span><span class="chip">当前 ${esc(buildText(t))}</span>` : ''}${st}
      ${t.backend && t.path ? `<span class="muted small">识别为 ${esc(t.backend)} 包</span>` : ''}</div>
      ${t.path && t.reason && !t.canUpdate ? `<div class="hot small">${esc(t.reason)}</div>` : ''}${sel}</div>`;
  }).join('');
  $('#updTargets').querySelectorAll('[data-asset]').forEach(s => s.onchange = () => { upd.pick[s.dataset.asset] = s.value; syncUpdBtn(); });
  $('#updTargets').querySelectorAll('[data-upd]').forEach(s => s.onchange = syncUpdBtn);
  syncUpdBtn();
  renderUpdTask(c.task);
}

function selectedTargets() {
  return [...$('#updTargets').querySelectorAll('[data-upd]:checked')].map(i => i.dataset.upd)
    .filter(k => $(`#updTargets [data-asset="${k}"]`)?.value);
}
function syncUpdBtn() {
  const running = !!upd.check?.task?.running;
  $('#btnDoUpd').disabled = running || !selectedTargets().length;
}

function renderUpdTask(t) {
  const running = !!t?.running;
  $('#btnCancelUpd').hidden = !running;
  $('#btnCheckUpd').disabled = running;
  const box = $('#updTask');
  if (!t || !t.started || t.started.startsWith('0001')) { box.hidden = true; } else {
    box.hidden = false;
    const pct = t.total ? Math.min(100, t.done / t.total * 100) : 0;
    box.innerHTML = `<div class="small">${running ? '⏳' : t.ok ? '<span class="ok-text">✔</span>' : '<span class="hot">✘</span>'} ${esc(t.tag)} · ${esc(t.step)}
      ${t.total ? ` · ${fmtBytes(t.done)} / ${fmtBytes(t.total)}` : ''}${t.error ? ` · <span class="hot">${esc(t.error)}</span>` : ''}</div>
      ${running ? `<div class="bar"><i style="width:${pct.toFixed(1)}%"></i></div>` : ''}
      <pre>${(t.log || []).map(esc).join('\n')}</pre>`;
    const pre = box.querySelector('pre'); pre.scrollTop = pre.scrollHeight;
  }
  // 顶部提示栏
  const bar = $('#updBar');
  const c = upd.check;
  const list = updatable(c);
  if (running) {
    const pct = t.total ? Math.min(100, t.done / t.total * 100) : 0;
    bar.hidden = false;
    bar.innerHTML = `<span>正在更新 llama.cpp 到 <b>${esc(t.tag)}</b>：${esc(t.step)}</span>
      ${t.total ? `<span class="bar"><i style="width:${pct.toFixed(1)}%"></i></span><span class="muted">${fmtBytes(t.done)} / ${fmtBytes(t.total)}</span>` : ''}
      <button type="button" data-upd-go="settings">详情</button>`;
  } else if (list.length && !upd.dismissed) {
    bar.hidden = false;
    bar.innerHTML = `<span>llama.cpp 有新版本 <a href="${esc(c.release.url)}" target="_blank" rel="noopener"><b>${esc(c.release.tag)}</b></a>（${list.map(x => esc(x.label) + ' 当前 ' + esc(buildText(x))).join('，')}）</span>
      <button type="button" class="primary" data-upd-now>立即更新</button><button type="button" data-upd-go="settings">详情</button><button type="button" data-upd-close>忽略</button>`;
  } else bar.hidden = true;
  bar.querySelectorAll('[data-upd-go]').forEach(b => b.onclick = () => { switchTab('settings'); $('#updTargets').scrollIntoView({ block: 'center' }); });
  bar.querySelector('[data-upd-now]')?.addEventListener('click', () => startUpdate(list.map(x => x.key)));
  bar.querySelector('[data-upd-close]')?.addEventListener('click', () => { upd.dismissed = true; bar.hidden = true; });
}

async function startUpdate(keys) {
  if (!keys.length) return;
  const assets = {};
  keys.forEach(k => {
    const v = $(`#updTargets [data-asset="${k}"]`)?.value;
    if (v) assets[k] = v;
  });
  try {
    const t = await api('/api/update', { method: 'POST', body: { targets: keys, assets } });
    upd.check.task = t;
    renderUpdTask(t); syncUpdBtn();
    pollUpdate();
  } catch (e) { toast(e.message, true); }
}

function pollUpdate() {
  clearTimeout(upd.timer);
  upd.timer = setTimeout(async () => {
    let t;
    try { t = await api('/api/update/status'); } catch (e) { pollUpdate(); return; }
    if (upd.check) upd.check.task = t;
    renderUpdTask(t);
    if (t.running) { pollUpdate(); return; }
    syncUpdBtn();
    if (t.ok) toast('llama.cpp 已更新到 ' + t.tag); else if (t.error) toast('更新失败：' + t.error, true);
    await probeServer();
    await checkUpdate(false);
    loadInstances();
  }, 1000);
}

$('#btnCheckUpd').onclick = async () => {
  try { await saveSettings(true); } catch (e) { toast(e.message, true); return; }
  upd.dismissed = false;
  const c = await checkUpdate(true);
  if (c && !c.error) toast(c.hasUpdate ? '发现新版本 ' + c.release.tag : '已是最新版本');
};
$('#btnDoUpd').onclick = () => startUpdate(selectedTargets());
$('#btnCancelUpd').onclick = () => api('/api/update/cancel', { method: 'POST' }).catch(e => toast(e.message, true));

// 打开页面时检测；开启自动更新时直接更新（同一版本上次更新失败则不再自动重试）
async function autoCheckUpdate() {
  const c = await checkUpdate(false);
  if (!c || c.error || !state.config?.autoUpdate || c.task?.running) return;
  if (c.task?.error && c.task.tag === c.release?.tag) return;
  const list = updatable(c).filter(t => t.asset);
  if (list.length) {
    toast('检测到 llama.cpp ' + c.release.tag + '，开始自动更新');
    startUpdate(list.map(t => t.key));
  }
}

// ---------- 引导 ----------
// mirrorHref 按设置中的 GitHub 下载镜像改写下载链接（与服务端 mirrorURL 规则一致），未设置返回空。
function mirrorHref(url) {
  const m = (state.config?.githubMirror || '').trim();
  if (!m) return '';
  return m.includes('{url}') ? m.split('{url}').join(url) : m.replace(/\/+$/, '') + '/' + url;
}
const OS_NAME = { windows: 'Windows', linux: 'Linux', darwin: 'macOS', android: 'Android' };
async function saveConfigPatch(patch) {
  await api('/api/config', { method: 'PUT', body: { ...state.config, ...patch } });
  await loadConfig();
}
async function loadGuide(refresh) {
  const el = $('#guideBody');
  if (refresh || !el.dataset.loaded) el.innerHTML = '<div class="muted">正在检测系统并获取 llama.cpp 最新发布信息…</div>';
  let gi;
  try { gi = await api('/api/guide' + (refresh ? '?refresh=1' : '')); } catch (e) { el.textContent = e.message; return; }
  el.dataset.loaded = '1';
  state.guide = gi;
  const gpuRecs = gi.recs.filter(r => r.kind === 'gpu');
  const cpuRecs = gi.recs.filter(r => r.kind === 'cpu');
  const recHTML = r => `<div class="rec${r.alt ? ' alt' : ''}"><strong>${esc(r.title)}</strong>${r.alt ? ' <span class="tag">备选</span>' : ' <span class="tag running">推荐</span>'}
    ${r.note ? `<div class="muted small">${esc(r.note)}</div>` : ''}
    <div class="dl">${r.assets.map((a, i) => `<a class="btn${i ? ' sec' : ''}" href="${esc(a.url)}" target="_blank" rel="noopener">⬇ ${esc(a.name)} <span style="opacity:.75">${fmtBytes(a.size)}</span></a>` +
      (mirrorHref(a.url) ? `<a class="btn sec" href="${esc(mirrorHref(a.url))}" target="_blank" rel="noopener" title="通过设置中的 GitHub 下载镜像">镜像下载</a>` : '')).join('')}</div></div>`;
  const sv = gi.servers;
  const svLine = (label, si, conf) => !conf && !si?.path ? `<div>${label}：<span class="muted">未配置</span></div>` :
    si?.path ? `<div>${label}：<span class="ok-text">✔</span> ${esc(si.path)} <span class="muted">（${esc(si.version || '版本未知')}${si.devices?.length ? '，' + si.devices.map(esc).join('；') : '，仅 CPU'}）</span></div>`
      : `<div>${label}：<span class="hot">✘ ${esc(si?.error || '未找到')}</span></div>`;
  const step3Done = !!(sv.gpu?.path || sv.cpu?.path);
  const step4Done = gi.modelCount > 0;
  const mac = gi.os === 'darwin';
  el.innerHTML = `
  <div class="step done"><div class="num">1</div><div class="body"><h3>系统检测</h3>
    <div>系统：<b>${esc(OS_NAME[gi.os] || gi.os)}</b> · 架构：<b>${esc(gi.arch)}</b></div>
    <div style="margin-top:4px">显卡：${gi.gpus.length ? gi.gpus.map(g => `<span class="chip">${esc(g.vendor)} · ${esc(g.name)}</span>`).join('') : '<span class="muted">未检测到独立显卡</span>'}
      ${gi.cuda ? `<span class="chip">驱动支持 CUDA ${esc(gi.cuda)}</span>` : ''}</div>
    <div style="margin-top:6px">${mac ? 'macOS 版同一程序同时支持 Metal GPU 与 CPU 运行。' : gpuRecs.length
      ? '可同时使用 <b>GPU</b> 与 <b>CPU</b> 方式运行：建议分别下载 GPU 版与 CPU 版，GPU 版用于日常加速，CPU 版用于显存不足或对比测试。'
      : '未发现可用于加速的显卡，建议仅下载 <b>CPU 版</b>。'}</div>
  </div></div>

  <div class="step"><div class="num">2</div><div class="body"><h3>下载 llama.cpp ${gi.release ? `<a href="${esc(gi.release.url)}" target="_blank" rel="noopener">${esc(gi.release.tag)}</a> <span class="muted small">发布于 ${new Date(gi.release.published).toLocaleString()}</span>` : ''}</h3>
    ${gi.error ? `<div class="hot small">${esc(gi.error)}</div><div class="small">也可直接打开 <a href="https://github.com/ggml-org/llama.cpp/releases" target="_blank" rel="noopener">GitHub Releases</a> 手动下载。</div>` : `
      ${gpuRecs.length ? `<div class="small muted" style="margin-top:4px">GPU 版</div>${gpuRecs.map(recHTML).join('')}` : ''}
      ${cpuRecs.length ? `<div class="small muted" style="margin-top:8px">CPU 版</div>${cpuRecs.map(recHTML).join('')}` : ''}
      ${!gi.recs.length ? '<div class="muted">未找到适合当前系统的预编译包，请参考 llama.cpp 文档自行编译。</div>' : ''}`}
    <div class="muted small" style="margin-top:6px">下载后分别解压到独立目录，例如 <code>${gi.os === 'windows' ? 'D:\\llama.cpp\\gpu' : '~/llama.cpp/gpu'}</code> 与 <code>${gi.os === 'windows' ? 'D:\\llama.cpp\\cpu' : '~/llama.cpp/cpu'}</code>。${gi.os === 'android' ? '在 Termux 中解压并 <code>chmod +x llama-*</code>。' : ''}
      <button type="button" id="gRefresh" style="margin-left:6px">重新获取</button></div>
  </div></div>

  <div class="step${step3Done ? ' done' : ''}"><div class="num">3</div><div class="body"><h3>配置程序路径</h3>
    ${svLine(mac ? '程序' : 'GPU 版', sv.gpu, state.config.serverPathGpu)}
    ${mac ? '' : svLine('CPU 版', sv.cpu, state.config.serverPathCpu)}
    <div class="dl" style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap">
      <button type="button" class="primary" data-gpick="serverPathGpu">选择${mac ? '' : ' GPU 版'}目录…</button>
      ${mac ? '' : '<button type="button" data-gpick="serverPathCpu">选择 CPU 版目录…</button>'}
    </div>
  </div></div>

  <div class="step${step4Done ? ' done' : ''}"><div class="num">4</div><div class="body"><h3>添加模型目录</h3>
    <div>已添加 ${gi.modelDirs} 个目录，共找到 <b>${gi.modelCount}</b> 个模型文件。</div>
    <div class="muted small">可在 <a href="https://www.modelscope.cn/models?name=GGUF" target="_blank" rel="noopener">ModelScope</a> 或 <a href="https://huggingface.co/models?library=gguf" target="_blank" rel="noopener">HuggingFace</a> 下载 GGUF 格式模型，放到 <code>目录/模型.gguf</code> 或 <code>目录/子目录/模型.gguf</code>。</div>
    <button type="button" id="gAddDir" style="margin-top:8px">添加模型目录…</button>
  </div></div>

  <div class="step${step3Done && step4Done ? ' done' : ''}"><div class="num">5</div><div class="body"><h3>开始使用</h3>
    <button type="button" class="primary" id="gGo" ${step3Done && step4Done ? '' : 'disabled'}>去启动模型</button>
  </div></div>`;
  $('#gRefresh').onclick = () => loadGuide(true);
  $('#gGo').onclick = () => switchTab('models');
  el.querySelectorAll('[data-gpick]').forEach(b => b.onclick = async () => {
    const k = b.dataset.gpick;
    const p = await pickPath('选择 llama-server 所在目录', state.config[k] || '', 'server');
    if (!p) return;
    try {
      await saveConfigPatch({ [k]: p });
      await probeServer(true);
      loadGuide();
    } catch (e) { toast(e.message, true); }
  });
  $('#gAddDir').onclick = async () => {
    const p = await pickPath('添加模型目录', '', 'dir');
    if (!p) return;
    try {
      const dirs = state.config.modelDirs || [];
      if (!dirs.includes(p)) await saveConfigPatch({ modelDirs: [...dirs, p] });
      await loadModels();
      loadGuide();
    } catch (e) { toast(e.message, true); }
  };
}
document.querySelector('.tabs [data-tab=guide]').addEventListener('click', () => loadGuide());
document.querySelector('.tabs [data-tab=system]').addEventListener('click', () => refreshStats());

// ---------- 初始化 ----------
(async function init() {
  const t = lsGet('tab'); if (t) switchTab(t);
  try { await loadConfig(); } catch (e) { toast('加载配置失败：' + e.message, true); }
  await probeServer();
  renderFields($('#globalParams'), state.config?.global || {}, state.defaults, false);
  loadHost();
  // 首次使用（找不到 llama-server 或未添加模型目录）时打开引导页
  const noServer = !state.server.gpu?.path && !state.server.cpu?.path;
  if (noServer || !(state.config?.modelDirs || []).length) switchTab('guide');
  if ($('#tab-guide').classList.contains('active')) loadGuide();
  await loadInstances();
  await loadModels();
  autoCheckUpdate();
  recFillHw(true);
  refreshStats();
  setInterval(refreshStats, 2000);
  setInterval(loadInstances, 3000);
  pollSpeed();
})();
