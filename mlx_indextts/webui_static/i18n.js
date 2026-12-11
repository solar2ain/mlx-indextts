"use strict";

const voiceNamesInEnglish = new Map(Object.entries({
  "不羁青年": "Rebellious young man",
  "傲娇御姐": "Aloof mature woman",
  "北京大爷": "Older Beijing man",
  "南方小哥": "Young southern man",
  "嚣张小妞": "Feisty young woman",
  "御姐配音": "Confident mature woman",
  "憨憨萌兽": "Goofy little creature",
  "抖音-读小说": "Douyin novel narrator",
  "播音中年男": "Middle-aged announcer",
  "新闻女声": "Female newsreader",
  "机械战甲": "Armored robot",
  "林黛玉": "Lin Daiyu",
  "沉稳高管": "Composed executive",
  "清澈弟弟": "Clear young male voice",
  "温暖少女": "Warm young woman",
  "温暖闺蜜": "Warm female friend",
  "温柔学姐": "Gentle college senior",
  "温润男声": "Gentle male voice",
  "温润青年": "Warm young man",
  "港普空姐": "Hong Kong flight attendant",
  "热心大婶": "Friendly auntie",
  "率真小老弟": "Frank young man",
  "甜美女声": "Sweet female voice",
  "电台男主播": "Male radio host",
  "花甲奶奶": "Grandmother",
  "说书人": "Storyteller",
  "软糯女孩": "Soft-spoken girl",
  "阅历姐姐": "Worldly woman",
  "随性男青": "Easygoing young man",
}));

const english = {
  "声音工作台 | MLX IndexTTS": "Speech Studio | MLX IndexTTS",
  "MLX IndexTTS 首页": "MLX IndexTTS home",
  "界面语言": "Interface language",
  "跟随系统": "System",
  "连接中": "Connecting",
  "声音工作台": "Speech Studio",
  "输入文稿，选一个参考音色，在 Mac 上合成语音。": "Enter a script and choose a reference voice to synthesize speech on your Mac.",
  "合成试听": "Preview",
  "下载 WAV": "Download WAV",
  "合成音频波形": "Generated audio waveform",
  "定位音频": "Seek audio",
  "点击或拖动波形定位": "Click or drag on the waveform to seek",
  "合成后的音频会显示在这里": "Generated audio will appear here",
  "分段合成进度": "Synthesis progress",
  "合成音频": "Generated audio",
  "CLI 进度日志": "CLI progress log",
  "合成文稿": "Script",
  "示例文稿": "Example scripts",
  "短示例": "Short example",
  "长示例": "Long example",
  "输入你想听到的文字…": "Enter the text you want to hear…",
  "清空": "Clear",
  "合成语音": "Generate",
  "生成时用系统播放器分段播报": "Play audio as it is generated using the system player",
  "合成同时播放": "Generate and play",
  "停止合成": "Stop generation",
  "高级合成参数": "Advanced settings",
  "模型和音色设置": "Model and voice settings",
  "模型": "Model",
  "MLX 缓存上限": "MLX cache limit",
  "常驻模型": "Keep model loaded",
  "释放模型": "Unload model",
  "参考音色": "Reference voice",
  "搜索音色": "Search voices",
  "音色来源": "Voice source",
  "全部音色": "All voices",
  "内置": "Bundled",
  "本机音库": "Local library",
  "我的 NPZ": "My NPZ files",
  "合成时使用内置 NPZ": "Use bundled speaker cache",
  "上传音频或 NPZ": "Upload audio or NPZ",
  "预制此音色 NPZ": "Prepare speaker cache",
  "情绪": "Emotion",
  "情绪参考音频": "Emotion reference audio",
  "上传情绪参考音频": "Upload emotion reference audio",
  "{0} / {1} 字符": "{0} / {1} characters",
  "已常驻 {0}": "{0} is loaded",
  "已选 {0}": "Selected: {0}",
  "音色 {0}": "Voice: {0}",
  "试听": "Preview",
  "试听 {0}": "Preview {0}",
  "停止": "Stop",
  "无法播放该参考音频。": "Could not play the reference audio.",
  "删除「{0}」的 NPZ？": "Delete the speaker cache for “{0}”?",
  "已删除预制音色": "Speaker cache deleted",
  "已预制": "Cached",
  "下载": "Download",
  "下载 {0} 的 NPZ": "Download the NPZ for {0}",
  "删除": "Delete",
  "删除 {0} 的 NPZ": "Delete the NPZ for {0}",
  "{0}（NPZ）": "{0} (NPZ)",
  "没有匹配的音色": "No matching voices",
  "这里还没有音色": "No voices here yet",
  "请求失败（{0}）": "Request failed ({0})",
  "无法读取参考文件。": "Could not read the reference file.",
  "跟随参考音色": "Follow reference voice",
  "平静": "Calm",
  "高兴": "Happy",
  "悲伤": "Sad",
  "愤怒": "Angry",
  "恐惧": "Afraid",
  "反感": "Disgusted",
  "低落": "Melancholic",
  "惊讶": "Surprised",
  "混合情绪": "Mixed emotions",
  "独立音频参考": "Separate reference audio",
  "模型默认": "Model default",
  "自动": "Auto",
  "详细": "Verbose",
  "标准": "Normal",
  "安静": "Quiet",
  "MLX · 优先速度": "MLX · faster",
  "NumPy · 省显存": "NumPy · lower memory",
  "分段和语速": "Segmentation and speed",
  "GPT 采样": "GPT sampling",
  "模型和日志": "Model and logging",
  "声学生成": "Acoustic generation",
  "语言和时长（2.5 only）": "Language and duration (2.5 only)",
  "语速": "Speech speed",
  "段间停顿（毫秒）": "Pause between segments (ms)",
  "段间交叠（毫秒）": "Segment overlap (ms)",
  "每段文本 token 上限": "Max text tokens per segment",
  "每段声学 token 上限": "Max acoustic tokens per segment",
  "由模型决定": "Model default",
  "温度": "Temperature",
  "重复惩罚": "Repetition penalty",
  "随机种子": "Seed",
  "随机": "Random",
  "MLX 计算内存目标（GiB）": "MLX compute memory target (GiB)",
  "扩散步数": "Diffusion steps",
  "CFG 强度": "CFG strength",
  "情绪强度": "Emotion strength",
  "模型时长倍率": "Duration factor",
  "数值越大，合成语音越长，语速越慢。默认值为 1.0。": "Higher values make the generated speech longer and slower. The default is 1.0.",
  "降低模型时长倍率": "Decrease duration factor",
  "提高模型时长倍率": "Increase duration factor",
  "GPT 量化": "GPT quantization",
  "填充模式": "Padding mode",
  "合成语言": "Speech language",
  "CLI 日志": "CLI logging",
  "选择内置参考音色": "Choose a bundled reference voice",
  "正在停止合成…": "Stopping generation…",
  "情绪参考文件须小于或等于 16 MB，且不能为空。": "The emotion reference must be nonempty and no larger than 16 MB.",
  "正在合成第 {0} 段": "Generating segment {0}",
  "第 {0} 段已完成": "Segment {0} ready",
  "{0}，正在缓冲播放": "{0} · buffering playback",
  "音频已保存，播放完成后结束": "Audio saved. Finishing after playback.",
  "音频已保存": "Audio saved",
  "正在预制音色": "Preparing speaker cache",
  "正在处理参考音色和文稿": "Preparing the reference and script",
  "正在复用常驻模型": "Reusing the loaded model",
  "正在加载模型": "Loading model",
  "{0} 秒 / {1} 秒": "{0} s / {1} s",
  "{0} 秒": "{0} s",
  "合成完成": "Generation complete",
  "正在提交任务": "Submitting job",
  "正在生成语音": "Generating speech",
  "已停止播放，音频已保存": "Playback stopped. Audio saved.",
  "已停止合成": "Generation stopped",
  "CLI 任务失败。请展开日志查看错误。": "The CLI job failed. Open the log for details.",
  "音色 NPZ 已预制，可直接合成或下载": "Speaker cache ready to use or download",
  "未发现已转换模型": "No converted models found",
  "请将已转换的模型放到 {0} 后重启。": "Place your converted models in {0} and restart.",
  "本机服务已连接": "Local service connected",
  "本机服务连接失败": "Local service unavailable",
  "请在终端启动 WebUI，然后刷新页面。": "Start the WebUI in a terminal, then refresh this page.",
  "已释放常驻模型": "Model unloaded",
  "请选择不超过 16 MB 的参考文件。": "Choose a reference file no larger than 16 MB.",
  "找不到这个合成任务。": "Synthesis job not found.",
  "等当前任务完成后再删除音色。": "Wait for the current job to finish before deleting a voice.",
  "找不到这份预制音色。": "Speaker cache not found.",
  "请选择可用的已转换模型。": "Choose an available converted model.",
  "无效的合成操作。": "Invalid synthesis action.",
  "已有任务正在运行，请等它完成。": "A job is already running.",
  "合成参数格式无效。": "Invalid synthesis settings.",
  "请选择一个参考音频或 NPZ。": "Choose a reference recording or NPZ file.",
  "当前模型不适用这份内置预制音色。": "This bundled cache is incompatible with the selected model.",
  "请选择用当前模型预制的 NPZ。": "Choose an NPZ prepared with the selected model.",
  "上传的文件无效。": "Invalid upload.",
  "请选择受支持的参考音频或用于合成的 NPZ。": "Choose a supported reference audio or speaker cache file.",
  "无法读取上传的文件。": "Could not read the uploaded file.",
  "参考文件须小于或等于 16 MB，且不能为空。": "The reference file must be nonempty and no larger than 16 MB.",
  "请输入 1–10,000 字符的合成文本。": "Enter between 1 and 10,000 characters.",
  "请通过本机 WebUI 地址访问。": "Open the WebUI using its local address.",
  "等当前任务完成后再释放模型。": "Wait for the current job to finish before unloading the model.",
  "找不到资源。": "Resource not found.",
  "请求须使用 JSON。": "The request must use JSON.",
  "请求为空或超过上传限制。": "The request is empty or exceeds the upload limit.",
  "请求格式无效。": "Invalid request format.",
  "无法读取请求。": "Could not read the request.",
  "MLX 缓存上限超出范围。": "The MLX cache limit is out of range.",
  "请输入情绪混合权重。": "Enter weights for the emotion mix.",
  "情绪权重须在 0 到 1 之间。": "Emotion weights must be between zero and one.",
  "情绪混合至少需要一个大于 0 的权重。": "At least one emotion weight must be greater than zero.",
  "所选模型不支持该情绪模式。": "The selected model does not support this emotion mode.",
};

function readLanguage() {
  try {
    const stored = localStorage.getItem("mlx-indextts-language");
    return stored === "zh" || stored === "en" ? stored : "system";
  } catch {
    return "system";
  }
}

let languagePreference = readLanguage();
let uiLanguage;
const staticStrings = [];
const dynamicStrings = new WeakMap();
const walker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
for (let node = walker.nextNode(); node; node = walker.nextNode()) {
  const phrase = node.textContent.trim();
  if (phrase && Object.hasOwn(english, phrase)) {
    staticStrings.push(() => { node.textContent = translate(phrase); });
  }
}
for (const attr of ["aria-label", "placeholder", "title"]) {
  for (const element of document.querySelectorAll(`[${attr}]`)) {
    const source = element.getAttribute(attr);
    if (Object.hasOwn(english, source)) staticStrings.push(() => element.setAttribute(attr, translate(source)));
  }
}

function message(parts, ...values) {
  return {
    key: parts.reduce((key, part, index) => key + (index ? `{${index - 1}}` : "") + part, ""),
    values,
  };
}

function translate(source) {
  const { key, values } = typeof source === "string" ? { key: source, values: [] } : source;
  let phrase = uiLanguage === "en" ? (english[key] || key) : key;
  if (uiLanguage === "en" && phrase === key) {
    const rangeError = key.match(/^(.*)(超出范围|无效)。$/);
    if (rangeError) phrase = `${english[rangeError[1]] || rangeError[1]} ${rangeError[2] === "无效" ? "is invalid" : "is out of range"}.`;
    const startError = key.match(/^无法启动合成任务。(.*)$/);
    if (startError) phrase = `Could not start the job. ${startError[1]}`;
  }
  return phrase.replace(/\{(\d+)\}/g, (match, index) => {
    const value = values[index];
    return value?.key ? translate(value) : (value ?? match);
  });
}

function formatMessage(parts, ...values) {
  return translate(message(parts, ...values));
}

function localizeElement(element, source, property = "textContent", suffix = "") {
  const update = () => { element[property] = translate(typeof source === "number" ? String(source) : source) + suffix; };
  dynamicStrings.set(element, update);
  element.dataset.localized = "";
  update();
  return element;
}

function applyLanguage(preference) {
  languagePreference = preference;
  uiLanguage = preference === "system" ? (/^zh\b/i.test(navigator.language) ? "zh" : "en") : preference;
  document.documentElement.lang = uiLanguage === "zh" ? "zh-CN" : "en";
  staticStrings.forEach((localize) => localize());
  for (const element of document.querySelectorAll("[data-localized]")) dynamicStrings.get(element)?.();
}

applyLanguage(languagePreference);
