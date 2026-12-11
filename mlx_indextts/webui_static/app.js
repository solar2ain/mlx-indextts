"use strict";

const el = (id) => document.getElementById(id);
const form = el("studio");
const model = el("model");
const manuscript = el("manuscript");
const voices = el("voices");
const status = el("status");
const monitor = el("result-audio");
const download = el("download");
const canvas = el("waveform");
const waveSeek = el("waveform-seek");
const segmentProgress = el("segment-progress");
const usedVoice = el("used-voice");
const preview = new Audio();

const state = {
  options: null,
  reference: { kind: "sample", id: "girl" },
  caches: [],
  busy: false,
  activeJob: null,
  stopping: false,
  previewing: null,
  waveform: null,
  residentModel: null,
  usedVoice: "",
  statusMessage: "合成后的音频会显示在这里",
  connected: null,
};

const shortExampleZh = "清晨下过一阵小雨。石板路还湿着。\n我们沿着河边慢慢往前走。远处传来几声鸟叫。";
const longExampleZh = `清晨下过一阵小雨，石板路还湿着。我们推开院门，沿河慢慢往前走。水面很平，只有几片落叶在桥洞下面打转。

走到街角，面包店刚刚开门。店主把一盘热面包摆上柜台，空气里有淡淡的麦香。我们买了两只，装进纸袋继续赶路。

过了桥，天色渐渐亮起来。河对岸有人在收渔网，还有一条小船贴着岸边划过。船上的人抬了抬手，我们也向他挥手。

路边有一座不大的公园。我们在长椅上坐了一会儿，分着吃完了面包。树梢上的雨水偶尔落下来，敲在椅背上，声音很轻。

再往前就是车站。车还没到，我们站在檐下，看着第一束阳光照到路牌上。原来早起一会儿，一条熟悉的路也会变得不太一样。

列车进站的时候，站台上的人陆续收起雨伞。我们挑了靠窗的座位，望着小城向后退去。阳光照进来，纸袋底还留着一点温热。`;

const shortExampleEn = "It rained early this morning. The stone path is still wet.\nWe take our time walking along the river. A few birds call in the distance.";
const longExampleEn = `It rained early this morning, and the stone path outside is still wet. We open the courtyard gate and follow the river. The water barely moves. A few leaves turn slowly beneath the bridge.

At the corner, a bakery has just opened. The owner sets a tray of warm bread on the counter. We buy two rolls and carry them in a paper bag.

The sky grows brighter as we cross the bridge. Someone on the opposite bank is gathering a fishing net. A small boat passes close to shore, and the person aboard gives us a wave.

We stop on a bench in a small park and share the bread. Drops still fall from the trees. Every so often one taps softly against the back of the bench.

At the station, we wait under the eaves and watch the first light reach the sign. Getting up a little earlier makes a familiar walk feel different.

The train arrives. We find a window seat and watch the town fall away. Sunlight comes in, and the bottom of the paper bag is still a little warm.`;

function showStatus(source, error = false) {
  state.statusMessage = source;
  const localized = translate(source);
  if (status.textContent !== localized) status.textContent = localized;
  status.classList.toggle("error", error);
}

function currentModel() {
  return state.options?.models.find((entry) => entry.id === model.value);
}

function updateControls() {
  const length = manuscript.value.length.toLocaleString("en-US");
  const limit = manuscript.maxLength.toLocaleString("en-US");
  el("text-count").textContent = formatMessage`${length} / ${limit} 字符`;
  el("clear-text").hidden = !manuscript.value;
  const selectedModel = currentModel();
  const valid = Boolean(selectedModel && state.reference && !state.busy);
  model.disabled = state.busy || !state.options?.models.length;
  const canGenerate = valid && Boolean(manuscript.value.trim());
  el("generate").disabled = !canGenerate;
  el("generate-play").disabled = !canGenerate;
  el("stop-job").hidden = !state.busy;
  el("stop-job").disabled = !state.activeJob || state.stopping;
  el("cache-limit").disabled = state.busy;
  el("cache").disabled = !valid || state.reference.kind === "cache" ||
    (state.reference.kind === "upload" && /\.npz$/i.test(state.reference.file.name));
  el("unload").hidden = !state.residentModel;
  el("unload").disabled = state.busy;
  el("resident-status").hidden = !state.residentModel;
  el("resident-status").textContent = state.residentModel ? formatMessage`已常驻 ${state.residentModel}` : "";
  const name = referenceName(state.reference);
  el("selected-voice").textContent = name ? formatMessage`已选 ${name}` : "";
  el("builtin-cache-label").hidden = state.reference?.kind !== "sample" || !selectedModel?.presets.includes(state.reference.id);
}

function referenceName(reference) {
  return state.options?.samples.find((entry) => entry.id === reference?.id)?.name ||
    state.caches.find((entry) => entry.id === reference?.id)?.name || reference?.file?.name || "";
}

function showUsedVoice(name) {
  state.usedVoice = name;
  usedVoice.hidden = !name;
  usedVoice.textContent = name ? formatMessage`音色 ${name}` : "";
}

function selectReference(reference) {
  state.reference = reference;
  for (const input of voices.querySelectorAll("input")) {
    input.checked = input.value === reference?.id;
  }
  updateControls();
}

function voiceRow(reference, name, englishName = "", ...actions) {
  const row = document.createElement("div");
  row.className = "voice";
  const label = document.createElement("label");
  const input = document.createElement("input");
  input.type = "radio";
  input.name = "voice";
  input.value = reference.id;
  input.addEventListener("change", () => selectReference(reference));
  const names = document.createElement("span");
  names.className = "voice-names";
  const title = document.createElement("span");
  title.textContent = name;
  title.title = name;
  names.append(title);
  if (englishName) {
    const subtitle = document.createElement("small");
    subtitle.className = "voice-translation";
    subtitle.lang = "en";
    subtitle.textContent = englishName;
    subtitle.title = englishName;
    names.append(subtitle);
  }
  label.append(input, names);
  row.append(label, ...actions);
  return row;
}

function voiceTag(text) {
  const tag = document.createElement("span");
  tag.className = "voice-tag";
  tag.textContent = text;
  return tag;
}

function stopPreview() {
  preview.pause();
  if (state.previewing) {
    state.previewing.textContent = translate("试听");
    state.previewing.setAttribute("aria-pressed", "false");
    state.previewing = null;
  }
}

function previewButton(url, name) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "voice-action";
  button.textContent = translate("试听");
  button.setAttribute("aria-label", formatMessage`试听 ${name}`);
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", async () => {
    const wasPlaying = state.previewing === button;
    stopPreview();
    if (wasPlaying) return;
    monitor.pause();
    preview.src = url;
    state.previewing = button;
    button.textContent = translate("停止");
    button.setAttribute("aria-pressed", "true");
    try {
      await preview.play();
    } catch (error) {
      if (state.previewing === button) stopPreview();
      if (error.name !== "AbortError") showStatus("无法播放该参考音频。", true);
    }
  });
  return button;
}

async function deleteCache(cache) {
  if (state.busy || !window.confirm(formatMessage`删除「${cache.name}」的 NPZ？`)) return;
  try {
    await requestJSON(`/api/caches/${cache.id}`, { method: "DELETE" });
    state.caches = state.caches.filter((item) => item.id !== cache.id);
    if (state.reference?.id === cache.id) state.reference = { kind: "sample", id: "girl" };
    renderVoices();
    showStatus("已删除预制音色");
  } catch (error) {
    showStatus(error.message, true);
  }
}

function renderVoices() {
  stopPreview();
  const filter = el("voice-source").value;
  const query = el("voice-search").value.trim().toLocaleLowerCase();
  const matches = (...names) => names.some((name) => name && name.toLocaleLowerCase().includes(query));
  const entries = [];
  const selectedModel = currentModel();
  for (const { id, name, local } of state.options.samples) {
    const englishName = voiceNamesInEnglish.get(name);
    if (!matches(name, englishName) || (filter !== "all" && filter !== (local ? "local" : "built-in"))) continue;
    const previewAction = previewButton(`/samples/${id}`, name);
    const actions = selectedModel?.presets.includes(id) ? [voiceTag(translate("已预制")), previewAction] : [previewAction];
    entries.push(voiceRow({ kind: "sample", id }, name, englishName, ...actions));
  }
  for (const cache of state.caches.filter((item) => item.model === model.value)) {
    const englishName = voiceNamesInEnglish.get(cache.name);
    if (!matches(cache.name, englishName) || (filter !== "all" && filter !== "cache")) continue;
    const link = document.createElement("a");
    link.className = "voice-action";
    link.href = `/api/jobs/${cache.id}/file?download=1`;
    link.textContent = translate("下载");
    link.setAttribute("aria-label", formatMessage`下载 ${cache.name} 的 NPZ`);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "voice-action voice-delete";
    remove.textContent = translate("删除");
    remove.setAttribute("aria-label", formatMessage`删除 ${cache.name} 的 NPZ`);
    remove.addEventListener("click", () => deleteCache(cache));
    entries.unshift(voiceRow(cache, formatMessage`${cache.name}（NPZ）`, englishName, link, remove));
  }
  if (state.upload && matches(state.upload.file.name) &&
      (filter === "all" || filter === "local" || (filter === "cache" && /\.npz$/i.test(state.upload.file.name)))) {
    entries.unshift(voiceRow(state.upload, state.upload.file.name));
  }
  if (!entries.length) {
    const empty = document.createElement("p");
    empty.className = "hint";
    empty.textContent = translate(query ? "没有匹配的音色" : "这里还没有音色");
    entries.push(empty);
  }
  voices.replaceChildren(...entries);
  selectReference(state.reference);
}

async function requestJSON(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || formatMessage`请求失败（${response.status}）`);
  return data;
}

function readFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
    reader.onerror = () => reject(new Error("无法读取参考文件。"));
    reader.readAsDataURL(file);
  });
}

async function referencePayload(reference, usePreset = false) {
  if (reference.kind === "upload") {
    return { kind: "upload", name: reference.file.name, data: await readFile(reference.file) };
  }
  const kind = usePreset && reference.kind === "sample" && currentModel()?.presets.includes(reference.id)
    ? "preset" : reference.kind;
  return { kind, id: reference.id };
}

const emotionLabels = {
  reference: "跟随参考音色", calm: "平静", happy: "高兴", sad: "悲伤", angry: "愤怒",
  afraid: "恐惧", disgusted: "反感", melancholic: "低落", surprised: "惊讶",
  mix: "混合情绪", audio: "独立音频参考",
};
const choiceLabels = {
  fp32: "模型默认", auto: "自动", verbose: "详细", normal: "标准", quiet: "安静",
  mlx: "MLX · 优先速度", numpy: "NumPy · 省显存",
};
const parameterSteps = {
  speed: 0.05,
  "interval-silence": 50,
  "segment-overlap": 10,
  "max-text-tokens": 10,
  "max-tokens": 50,
  temperature: 0.05,
  "top-p": 0.01,
  "top-k": 5,
  "repetition-penalty": 0.5,
  "memory-limit": 0.5,
  "cfg-rate": 0.05,
  "emo-alpha": 0.05,
  "duration-factor": 0.05,
};
const parameterHints = {
  speed: "数值越大，语速越快。",
  "duration-factor": "数值越大，合成语音越长，语速越慢。",
};

function parameterStartValue(field) {
  if (typeof field.default === "number") return field.default;
  const version = currentModel()?.version;
  if (field.id === "temperature") return version === "1.5" ? 1 : 0.8;
  if (field.id === "max-tokens") return version === "1.5" ? 800 : 1500;
  if (field.id === "memory-limit") return version === "2.0" ? 12 : 8;
  return field.min;
}

function numericField(label, input, field) {
  input.type = "number";
  input.step = field.integer ? "1" : "any";
  input.min = field.min;
  if (field.max != null) input.max = field.max;
  localizeElement(input, field.default, "placeholder");
  label.htmlFor = input.id;
  const container = document.createElement("div");
  container.className = "numeric-field";
  const controls = document.createElement("div");
  controls.className = "numeric-controls";
  const step = field.step ?? parameterSteps[field.id] ?? 1;
  const adjust = (delta) => {
    const current = Number.isNaN(input.valueAsNumber) ? parameterStartValue(field) : input.valueAsNumber;
    const max = input.max === "" ? Infinity : Number(input.max);
    input.value = Math.min(max, Math.max(field.min, Number((current + delta).toFixed(6))));
  };

  controls.append(input);
  const target = message([field.label]);
  for (const [symbol, name, delta] of [
    ["+", message`增加${target}`, step], ["−", message`减少${target}`, -step],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = symbol;
    localizeElement(button, name, "ariaLabel");
    button.addEventListener("click", () => adjust(delta));
    controls.append(button);
  }
  input.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    event.preventDefault();
    adjust(event.key === "ArrowUp" ? step : -step);
  });
  container.append(label, controls);
  if (parameterHints[field.id]) {
    const hint = localizeElement(document.createElement("small"), parameterHints[field.id]);
    hint.id = `${input.id}-hint`;
    input.setAttribute("aria-describedby", hint.id);
    container.append(hint);
  }
  return container;
}

function renderParameters() {
  const sections = [];
  for (const group of state.options.parameters) {
    const fieldset = document.createElement("fieldset");
    fieldset.dataset.group = group.id;
    const title = document.createElement("legend");
    localizeElement(title, group.name);
    const fields = document.createElement("div");
    fields.className = "parameter-grid";
    for (const field of group.fields) {
      const label = document.createElement("label");
      const caption = document.createElement("span");
      caption.id = `parameter-label-${field.id}`;
      localizeElement(caption, field.label);
      const input = document.createElement(field.choices ? "select" : "input");
      input.id = `parameter-${field.id}`;
      input.setAttribute("aria-labelledby", caption.id);
      label.append(caption);
      if (field.choices) {
        for (const choice of field.choices) input.append(localizeElement(new Option("", choice), choiceLabels[choice] || choice));
        input.value = field.default;
        label.append(input);
        fields.append(label);
      } else {
        fields.append(numericField(label, input, field));
      }
    }
    fieldset.append(title, fields);
    sections.push(fieldset);
  }
  el("parameter-groups").replaceChildren(...sections);
  el("emotion-mix").replaceChildren(...state.options.emotions.map((name) => {
    const label = document.createElement("label");
    label.append(localizeElement(document.createElement("span"), emotionLabels[name]));
    const input = document.createElement("input");
    input.id = `weight-${name}`;
    return numericField(label, input, { label: emotionLabels[name], min: 0, max: 1, default: 0, step: 0.05 });
  }));
  const audio = el("emotion-reference");
  audio.replaceChildren(localizeElement(new Option("", ""), "选择内置参考音色"));
  for (const sample of state.options.samples) audio.append(new Option(sample.name, sample.id));
}

function updateEmotion() {
  const mode = el("emotion").value;
  el("emotion-mix").hidden = mode !== "mix";
  for (const control of el("emotion-mix").querySelectorAll("input, button")) control.disabled = mode !== "mix";
  el("emotion-audio-field").hidden = mode !== "audio";
}

function updateModelSettings() {
  const selected = currentModel();
  const version = selected?.version;
  for (const section of el("parameter-groups").children) {
    section.disabled = section.hidden =
      (section.dataset.group === "acoustics" && version === "1.5") ||
      (section.dataset.group === "v25" && version !== "2.5");
  }
  const quantize = el("parameter-quantize");
  el("parameter-max-tokens").max = selected?.maxMelTokens ?? "";
  if (selected?.quantize) quantize.value = String(selected.quantize);
  else if (quantize.disabled) quantize.value = "fp32";
  quantize.disabled = Boolean(selected?.quantize);
  const emotion = el("emotion");
  const modes = ["reference"];
  if (version && version !== "1.5") modes.push(...state.options.emotions, "mix");
  if (version === "2.5") modes.push("audio");
  const previous = emotion.value;
  emotion.replaceChildren(...modes.map((mode) => localizeElement(new Option("", mode), emotionLabels[mode])));
  emotion.value = modes.includes(previous) ? previous : "reference";
  el("emotion-field").hidden = !version || version === "1.5";
  updateEmotion();
}

function readSettings() {
  const settings = {};
  for (const group of state.options.parameters) {
    for (const field of group.fields) {
      const input = el(`parameter-${field.id}`);
      if (!input.disabled && input.value !== "") settings[field.id] = field.choices ? input.value : input.valueAsNumber;
    }
  }
  settings["cache-limit"] = el("cache-limit").valueAsNumber;
  return settings;
}

async function stopJob() {
  const id = state.activeJob;
  if (!id || state.stopping) return;
  state.stopping = true;
  showStatus("正在停止合成…");
  updateControls();
  try {
    await requestJSON(`/api/jobs/${id}`, { method: "DELETE" });
  } catch (error) {
    if (state.activeJob === id) {
      state.stopping = false;
      showStatus(error.message, true);
      updateControls();
    }
  }
}

async function readEmotion(body) {
  body.emotion = el("emotion").value;
  if (body.emotion === "mix") {
    body.weights = Object.fromEntries(state.options.emotions.map((name) =>
      [name, el(`weight-${name}`).valueAsNumber || 0]
    ));
  } else if (body.emotion === "audio") {
    const file = el("emotion-file").files[0];
    if (file && (!file.size || file.size > state.options.referenceLimit)) throw new Error("情绪参考文件须小于或等于 16 MB。");
    body.emotionReference = file
      ? await referencePayload({ kind: "upload", file })
      : { kind: "sample", id: el("emotion-reference").value };
  }
}

function updateLog(lines, play) {
  if (!lines.length) return;
  const log = el("log");
  const content = lines.join("\n");
  if (log.textContent === content) return;
  log.textContent = content;
  log.scrollTop = log.scrollHeight;
  el("log-box").hidden = false;
  const live = lines.some((line) => line.startsWith("Live playback enabled"));
  for (const line of [...lines].reverse()) {
    const match = line.match(/^(?:Generating segment (\d+\/\d+)|Segment (\d+\/\d+) ready)/);
    if (match) {
      const [segment, count] = (match[1] || match[2]).split("/").map(Number);
      segmentProgress.max = count;
      segmentProgress.value = match[1] ? segment - 1 : segment;
      segmentProgress.hidden = false;
      const progressText = match[1] ? message`正在合成第 ${match[1]} 段` : message`第 ${match[2]} 段已完成`;
      const buffering = live && segmentProgress.value === 0;
      showStatus(buffering ? message`${progressText}，正在缓冲播放` : progressText);
      return;
    }
    if (line.startsWith("Audio saved")) {
      segmentProgress.value = segmentProgress.max;
      if (play) segmentProgress.hidden = false;
      return showStatus(play ? "音频已保存，播放完成后结束" : "音频已保存");
    }
    if (line.startsWith("Computing speaker conditioning")) return showStatus("正在预制音色");
    if (line.startsWith("Preparing reference")) return showStatus("正在处理参考音色和文稿");
    if (line.startsWith("Reusing resident")) return showStatus("正在复用常驻模型");
    if (line.startsWith("Loading") || line.includes("] Loading")) return showStatus("正在加载模型");
  }
}

function drawWaveform() {
  if (canvas.hidden || !state.waveform) return;
  const peaks = state.waveform;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * scale);
  canvas.height = Math.round(canvas.clientHeight * scale);
  const context = canvas.getContext("2d");
  const { width, height } = canvas;
  const columns = Math.max(1, Math.min(peaks.length, Math.floor(width / (3.5 * scale))));
  const duration = monitor.duration;
  const seekable = Number.isFinite(duration) && duration > 0;
  const progress = seekable ? Math.min(1, monitor.currentTime / duration) : 0;
  waveSeek.hidden = !seekable;
  if (seekable) {
    waveSeek.value = Math.round(progress * Number(waveSeek.max));
    waveSeek.setAttribute("aria-valuetext", formatMessage`${monitor.currentTime.toFixed(1)} 秒 / ${duration.toFixed(1)} 秒`);
  }
  for (let column = 0; column < columns; column++) {
    const start = Math.floor(column * peaks.length / columns);
    const end = Math.floor((column + 1) * peaks.length / columns);
    let peak = 0;
    for (let index = start; index < end; index++) peak = Math.max(peak, peaks[index]);
    const bar = Math.max(scale, peak * height * .9);
    context.fillStyle = column / columns < progress ? "#77e2c1" : "#b1afff";
    context.fillRect(column * width / columns, (height - bar) / 2, 1.7 * scale, bar);
  }
  if (progress > 0) {
    context.fillStyle = "#77e2c1";
    context.fillRect(Math.min(progress * width, width - scale), 0, scale, height);
  }
}

async function loadWaveform(url) {
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!Context) return;
  let context;
  try {
    const response = await fetch(url);
    if (!response.ok || Number(response.headers.get("Content-Length")) > 32 * 1024 * 1024) return;
    context = new Context();
    const audio = await context.decodeAudioData(await response.arrayBuffer());
    if (monitor.getAttribute("src") !== url) return;
    const samples = audio.getChannelData(0);
    const size = Math.ceil(samples.length / 1200);
    const peaks = new Float32Array(Math.ceil(samples.length / size));
    for (let index = 0; index < samples.length; index++) {
      const column = Math.floor(index / size);
      peaks[column] = Math.max(peaks[column], Math.abs(samples[index]));
    }
    state.waveform = peaks;
    canvas.hidden = false;
    el("wave-grid").hidden = true;
    drawWaveform();
  } catch {
    // The native audio player remains available when wave decoding is unsupported.
  } finally {
    if (context) await context.close();
  }
}

function showWav(url, lines) {
  monitor.src = url;
  monitor.hidden = false;
  download.href = `${url}?download=1`;
  download.hidden = false;
  showStatus("合成完成");
  const statistics = el("statistics");
  const rtf = lines.join(" ").match(/\bRTF[:= ]+([\d.]+)/i);
  monitor.onloadedmetadata = () => {
    const duration = monitor.duration;
    if (!Number.isFinite(duration)) return;
    localizeElement(statistics, message`${duration.toFixed(2)} 秒`, "textContent",
      rtf ? ` · RTF ${rtf[1].replace(/\.$/, "")}` : "");
    statistics.hidden = false;
    drawWaveform();
  };
  loadWaveform(url);
}

async function run(action, play = false) {
  if (state.busy || !currentModel() || !state.reference) return;
  const reference = state.reference;
  const modelId = model.value;
  if (action === "generate" && !form.reportValidity()) return;
  state.busy = true;
  updateControls();
  stopPreview();
  monitor.pause();
  showStatus("正在提交任务");
  el("log").textContent = "";
  el("log-box").hidden = true;
  el("log-box").open = false;
  segmentProgress.hidden = true;
  if (action === "generate") {
    showUsedVoice(referenceName(reference));
    monitor.hidden = true;
    monitor.removeAttribute("src");
    monitor.load();
    download.hidden = true;
    canvas.hidden = true;
    waveSeek.hidden = true;
    el("statistics").hidden = true;
    el("wave-grid").hidden = false;
    state.waveform = null;
  }
  try {
    const body = {
      model: modelId, action, settings: readSettings(), resident: el("resident").checked,
      reference: await referencePayload(reference, action === "generate" && el("builtin-cache").checked),
    };
    if (action === "generate") {
      body.text = manuscript.value;
      body.play = play;
      await readEmotion(body);
    }
    const { id } = await requestJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.activeJob = id;
    updateControls();
    showStatus(action === "speaker" ? "正在预制音色" : "正在生成语音");
    let job = await requestJSON(`/api/jobs/${id}`);
    while (job.status === "running" || job.status === "stopping") {
      if (!state.stopping) updateLog(job.lines, play);
      await new Promise((resolve) => setTimeout(resolve, 650));
      job = await requestJSON(`/api/jobs/${id}`);
    }
    updateLog(job.lines, play);
    if (action === "generate" && job.voice) showUsedVoice(job.voice);
    state.residentModel = job.residentModel;
    if (job.status === "cancelled") {
      if (job.outputReady) showWav(`/api/jobs/${id}/file`, job.lines);
      showStatus(job.outputReady ? "已停止播放，音频已保存" : "已停止合成");
      return;
    }
    if (job.status === "failed") {
      el("log-box").open = true;
      throw new Error("CLI 任务失败。请展开日志查看错误。");
    }
    if (action === "generate") {
      showWav(`/api/jobs/${id}/file`, job.lines);
    } else {
      const name = reference.kind === "sample"
        ? state.options.samples.find((sample) => sample.id === reference.id).name
        : reference.file.name.replace(/\.[^.]+$/, "");
      const cache = { kind: "cache", id, model: modelId, name };
      state.caches.unshift(cache);
      if (model.value === modelId) state.reference = cache;
      el("voice-search").value = "";
      el("voice-source").value = "cache";
      renderVoices();
      showStatus("音色 NPZ 已预制，可直接合成或下载");
    }
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    segmentProgress.hidden = true;
    state.busy = false;
    state.activeJob = null;
    state.stopping = false;
    updateControls();
  }
}

async function init() {
  try {
    state.options = await requestJSON("/api/options");
    manuscript.maxLength = state.options.textLimit;
    model.replaceChildren(...state.options.models.map(({ id, version }) => {
      const option = document.createElement("option");
      option.value = id;
      option.textContent = id.includes(version) ? id : `IndexTTS ${version} (${id})`;
      return option;
    }));
    if (!state.options.models.length) {
      model.append(localizeElement(new Option("", ""), "未发现已转换模型"));
      model.disabled = true;
      localizeElement(el("model-hint"), message`请将已转换的模型放到 ${state.options.modelsDir} 后重启。`);
      el("model-hint").hidden = false;
    }
    state.caches = state.options.caches.map((cache) => ({ ...cache, kind: "cache" }));
    state.residentModel = state.options.residentModel;
    el("resident").checked = state.options.residentDefault;
    renderParameters();
    updateModelSettings();
    renderVoices();
    state.connected = true;
    refreshConnection();
    el("connection-dot").classList.add("ready");
  } catch {
    state.connected = false;
    refreshConnection();
    showStatus("请在终端启动 WebUI，然后刷新页面。", true);
  }
}

form.addEventListener("invalid", (event) => {
  const details = event.target.closest("details");
  if (details) details.open = true;
}, true);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  run("generate");
});
el("generate-play").addEventListener("click", () => run("generate", true));
el("stop-job").addEventListener("click", stopJob);
el("cache-limit").addEventListener("input", (event) => {
  const label = `${event.target.value} GiB`;
  el("cache-value").textContent = label;
  event.target.setAttribute("aria-valuetext", label);
});
el("cache").addEventListener("click", () => run("speaker"));
manuscript.addEventListener("input", updateControls);
for (const [id, zh, en] of [["insert-short", shortExampleZh, shortExampleEn], ["insert-long", longExampleZh, longExampleEn]]) {
  el(id).addEventListener("click", () => {
    manuscript.value = uiLanguage === "zh" ? zh : en;
    manuscript.focus();
    updateControls();
  });
}
el("clear-text").addEventListener("click", () => {
  manuscript.value = "";
  manuscript.focus();
  updateControls();
});
model.addEventListener("change", () => {
  if (state.reference.kind === "cache") state.reference = { kind: "sample", id: "girl" };
  updateModelSettings();
  renderVoices();
});
el("voice-source").addEventListener("change", renderVoices);
el("voice-search").addEventListener("input", renderVoices);
el("emotion").addEventListener("change", updateEmotion);
el("unload").addEventListener("click", async () => {
  try {
    await requestJSON("/api/resident", { method: "DELETE" });
    state.residentModel = null;
    updateControls();
    showStatus("已释放常驻模型");
  } catch (error) {
    showStatus(error.message, true);
  }
});
el("reference-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file || !state.options) return;
  if (!file.size || file.size > state.options.referenceLimit) {
    showStatus("请选择不超过 16 MB 的参考文件。", true);
    return;
  }
  state.upload = { kind: "upload", id: "uploaded-file", file };
  state.reference = state.upload;
  el("voice-source").value = "all";
  el("voice-search").value = "";
  renderVoices();
});
monitor.addEventListener("play", stopPreview);
monitor.addEventListener("timeupdate", drawWaveform);
waveSeek.addEventListener("input", () => {
  if (!Number.isFinite(monitor.duration)) return;
  monitor.currentTime = monitor.duration * Number(waveSeek.value) / Number(waveSeek.max);
  drawWaveform();
});
preview.addEventListener("ended", stopPreview);
new ResizeObserver(drawWaveform).observe(canvas);
function refreshConnection() {
  if (state.connected !== null) {
    el("connection").textContent = translate(state.connected ? "本机服务已连接" : "本机服务连接失败");
  }
}

const languagePicker = el("ui-language");
languagePicker.value = languagePreference;
function refreshLanguage() {
  applyLanguage(languagePicker.value);
  showStatus(state.statusMessage, status.classList.contains("error"));
  showUsedVoice(state.usedVoice);
  refreshConnection();
  if (state.options) renderVoices();
  drawWaveform();
}
languagePicker.addEventListener("change", () => {
  try {
    localStorage.setItem("mlx-indextts-language", languagePicker.value);
  } catch {
    // Language can still change when browser storage is unavailable.
  }
  refreshLanguage();
});
window.addEventListener("languagechange", () => {
  if (languagePicker.value === "system") refreshLanguage();
});
refreshLanguage();
init();
