// -----------------------------
// App State
// -----------------------------
const state = {
  dataset: [],
  invalidRows: 0,
  datasetPreviewRows: [],
  perceptron: null,
  scaler: null,
  trained: false,
  plants: [],
  selectedIds: new Set(),
  saRunning: false,
  saAnimationFrame: null,
  currentPath: [],
  bestPath: [],
};

// -----------------------------
// DOM References
// -----------------------------
const datasetFile = document.getElementById("datasetFile");
const datasetStatus = document.getElementById("datasetStatus");
const datasetCount = document.getElementById("datasetCount");
const datasetTableBody = document.querySelector("#datasetTable tbody");

const learningRateInput = document.getElementById("learningRate");
const epochsInput = document.getElementById("epochs");
const trainBtn = document.getElementById("trainBtn");
const accuracyOut = document.getElementById("accuracyOut");
const lossOut = document.getElementById("lossOut");
const epochOut = document.getElementById("epochOut");
const historyLog = document.getElementById("historyLog");

const predictForm = document.getElementById("predictForm");
const predMoisture = document.getElementById("predMoisture");
const predLastWatered = document.getElementById("predLastWatered");
const predPlantType = document.getElementById("predPlantType");
const predictResult = document.getElementById("predictResult");

const addPlantForm = document.getElementById("addPlantForm");
const plantMoisture = document.getElementById("plantMoisture");
const plantLastWatered = document.getElementById("plantLastWatered");
const plantType = document.getElementById("plantType");
const plantX = document.getElementById("plantX");
const plantY = document.getElementById("plantY");
const addPlantStatus = document.getElementById("addPlantStatus");

const gardenCanvas = document.getElementById("gardenCanvas");
const ctx = gardenCanvas.getContext("2d");

const saTemp = document.getElementById("saTemp");
const saCooling = document.getElementById("saCooling");
const saIterations = document.getElementById("saIterations");
const runSaBtn = document.getElementById("runSaBtn");
const currentCostOut = document.getElementById("currentCost");
const bestCostOut = document.getElementById("bestCost");
const iterCountOut = document.getElementById("iterCount");
const tempOut = document.getElementById("tempOut");
const saStatus = document.getElementById("saStatus");

// -----------------------------
// Utilities
// -----------------------------
function randBetween(min, max) {
  return min + Math.random() * (max - min);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function shuffle(array) {
  const arr = [...array];
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function euclideanDistance(a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  return Math.sqrt(dx * dx + dy * dy);
}

function pathDistance(orderedPlants) {
  if (orderedPlants.length < 2) {
    return 0;
  }
  let total = 0;
  for (let i = 0; i < orderedPlants.length - 1; i += 1) {
    total += euclideanDistance(orderedPlants[i], orderedPlants[i + 1]);
  }
  return total;
}

function featureScalerFromData(rows) {
  const moistureVals = rows.map((r) => r.soilMoisture);
  const lastWateredVals = rows.map((r) => r.lastWatered);

  const mMin = Math.min(...moistureVals);
  const mMax = Math.max(...moistureVals);
  const wMin = Math.min(...lastWateredVals);
  const wMax = Math.max(...lastWateredVals);

  return {
    mMin,
    mMax,
    wMin,
    wMax,
    transform(sample) {
      const moistureScaled =
        mMax === mMin ? 0 : (sample.soilMoisture - mMin) / (mMax - mMin);
      const wateredScaled =
        wMax === wMin ? 0 : (sample.lastWatered - wMin) / (wMax - wMin);
      const plantTypeScaled = sample.plantType / 2;
      return [moistureScaled, wateredScaled, plantTypeScaled];
    },
  };
}

function safeNumber(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

// -----------------------------
// CSV Parser (Manual)
// -----------------------------
function parseCSV(text) {
  const rows = [];
  let field = "";
  let row = [];
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    const next = text[i + 1];

    if (ch === '"') {
      if (inQuotes && next === '"') {
        field += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      row.push(field.trim());
      field = "";
    } else if ((ch === "\n" || ch === "\r") && !inQuotes) {
      if (ch === "\r" && next === "\n") {
        i += 1;
      }
      row.push(field.trim());
      field = "";
      if (row.some((cell) => cell.length > 0)) {
        rows.push(row);
      }
      row = [];
    } else {
      field += ch;
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field.trim());
    if (row.some((cell) => cell.length > 0)) {
      rows.push(row);
    }
  }

  return rows;
}

function mapHeaders(headers) {
  const normalized = headers.map((h) =>
    String(h)
      .toLowerCase()
      .replace(/[^a-z0-9]/g, ""),
  );
  const findIdx = (patterns) =>
    normalized.findIndex((h) => patterns.some((p) => h.includes(p)));

  const moistureIdx = findIdx(["soilmoisture", "moisture"]);
  const wateredIdx = findIdx(["lastwatered", "hours", "hour"]);
  const typeIdx = findIdx(["planttype", "type"]);
  const labelIdx = findIdx(["label", "needswater", "target", "class"]);

  return { moistureIdx, wateredIdx, typeIdx, labelIdx };
}

function normalizeRows(rawRows) {
  if (!rawRows.length) {
    return { data: [], invalid: 0, previewRows: [] };
  }

  const headerMap = mapHeaders(rawRows[0]);
  const hasHeader = [
    headerMap.moistureIdx,
    headerMap.wateredIdx,
    headerMap.typeIdx,
    headerMap.labelIdx,
  ].every((i) => i >= 0);

  const startIdx = hasHeader ? 1 : 0;
  const indexes = hasHeader
    ? headerMap
    : { moistureIdx: 0, wateredIdx: 1, typeIdx: 2, labelIdx: 3 };

  const data = [];
  const previewRows = [];
  let invalid = 0;

  for (let i = startIdx; i < rawRows.length; i += 1) {
    const row = rawRows[i];
    const soilMoisture = safeNumber(row[indexes.moistureIdx]);
    const lastWatered = safeNumber(row[indexes.wateredIdx]);
    const plantTypeNum = safeNumber(row[indexes.typeIdx]);
    const labelNum = safeNumber(row[indexes.labelIdx]);

    const reasons = [];
    if (soilMoisture === null) {
      reasons.push("Soil moisture is not a number");
    } else if (soilMoisture < 0 || soilMoisture > 100) {
      reasons.push("Soil moisture out of range (0-100)");
    }

    if (lastWatered === null) {
      reasons.push("Last watered is not a number");
    } else if (lastWatered < 0 || lastWatered > 48) {
      reasons.push("Last watered out of range (0-48)");
    }

    if (plantTypeNum === null) {
      reasons.push("Plant type is not a number");
    } else if (![0, 1, 2].includes(plantTypeNum)) {
      reasons.push("Plant type must be 0, 1, or 2");
    }

    if (labelNum === null) {
      reasons.push("Label is not a number");
    } else if (![0, 1].includes(labelNum)) {
      reasons.push("Label must be 0 or 1");
    }

    const valid = reasons.length === 0;

    const sourceRowNumber = hasHeader ? i + 1 : i + 1;

    if (!valid) {
      invalid += 1;
      previewRows.push({
        sourceRowNumber,
        soilMoisture: row[indexes.moistureIdx] ?? "",
        lastWatered: row[indexes.wateredIdx] ?? "",
        plantType: row[indexes.typeIdx] ?? "",
        label: row[indexes.labelIdx] ?? "",
        valid: false,
        reason: reasons.join("; "),
      });
      continue;
    }

    const normalized = {
      soilMoisture,
      lastWatered,
      plantType: plantTypeNum,
      label: labelNum,
    };

    data.push(normalized);
    previewRows.push({
      sourceRowNumber,
      ...normalized,
      valid: true,
      reason: "Valid",
    });
  }

  return { data, invalid, previewRows };
}

// -----------------------------
// XLSX Parser (Manual, No Libraries)
// -----------------------------
function u16(view, offset) {
  return view.getUint16(offset, true);
}

function u32(view, offset) {
  return view.getUint32(offset, true);
}

async function inflateDeflateRaw(uint8Data) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error(
      "Browser does not support DecompressionStream needed for XLSX parsing.",
    );
  }

  const ds = new DecompressionStream("deflate-raw");
  const blob = new Blob([uint8Data]);
  const stream = blob.stream().pipeThrough(ds);
  const decompressed = await new Response(stream).arrayBuffer();
  return new Uint8Array(decompressed);
}

function decodeText(uint8) {
  return new TextDecoder("utf-8").decode(uint8);
}

async function unzipEntries(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  const all = new Uint8Array(arrayBuffer);
  const entries = {};
  let offset = 0;

  // Parse local file headers in sequence.
  while (offset + 30 <= view.byteLength) {
    const signature = u32(view, offset);
    if (signature !== 0x04034b50) {
      offset += 1;
      continue;
    }

    const compression = u16(view, offset + 8);
    const compressedSize = u32(view, offset + 18);
    const fileNameLen = u16(view, offset + 26);
    const extraLen = u16(view, offset + 28);

    const fileNameStart = offset + 30;
    const fileNameEnd = fileNameStart + fileNameLen;
    const fileName = decodeText(all.slice(fileNameStart, fileNameEnd));

    const dataStart = fileNameEnd + extraLen;
    const dataEnd = dataStart + compressedSize;
    if (dataEnd > all.length) {
      break;
    }

    const compressed = all.slice(dataStart, dataEnd);
    let uncompressed;

    if (compression === 0) {
      uncompressed = compressed;
    } else if (compression === 8) {
      uncompressed = await inflateDeflateRaw(compressed);
    } else {
      throw new Error(`Unsupported ZIP compression method: ${compression}`);
    }

    entries[fileName] = uncompressed;
    offset = dataEnd;
  }

  return entries;
}

function getXmlEntry(entries, target) {
  const direct = entries[target];
  if (direct) {
    return decodeText(direct);
  }
  return null;
}

function parseSharedStrings(entries) {
  const xml = getXmlEntry(entries, "xl/sharedStrings.xml");
  if (!xml) {
    return [];
  }
  const doc = new DOMParser().parseFromString(xml, "application/xml");
  const siNodes = Array.from(doc.getElementsByTagName("si"));
  return siNodes.map((node) => {
    const tNodes = Array.from(node.getElementsByTagName("t"));
    return tNodes.map((t) => t.textContent || "").join("");
  });
}

function findFirstWorksheetPath(entries) {
  const worksheetPaths = Object.keys(entries)
    .filter((name) => /^xl\/worksheets\/sheet\d+\.xml$/.test(name))
    .sort();
  return worksheetPaths[0] || null;
}

function colLettersToIndex(colLetters) {
  let index = 0;
  for (let i = 0; i < colLetters.length; i += 1) {
    index = index * 26 + (colLetters.charCodeAt(i) - 64);
  }
  return index - 1;
}

function parseWorksheetRows(sheetXml, sharedStrings) {
  const doc = new DOMParser().parseFromString(sheetXml, "application/xml");
  const rowNodes = Array.from(doc.getElementsByTagName("row"));
  const rows = [];

  rowNodes.forEach((rowNode) => {
    const cells = Array.from(rowNode.getElementsByTagName("c"));
    const rowArr = [];

    cells.forEach((cell) => {
      const ref = cell.getAttribute("r") || "A1";
      const colLetters = ref.match(/[A-Z]+/i)?.[0]?.toUpperCase() || "A";
      const idx = colLettersToIndex(colLetters);
      const type = cell.getAttribute("t");
      const vNode = cell.getElementsByTagName("v")[0];
      let value = "";

      if (vNode) {
        value = vNode.textContent || "";
      } else {
        const isNode = cell.getElementsByTagName("is")[0];
        if (isNode) {
          value = Array.from(isNode.getElementsByTagName("t"))
            .map((t) => t.textContent || "")
            .join("");
        }
      }

      if (type === "s") {
        const sIdx = Number(value);
        value = Number.isFinite(sIdx) ? sharedStrings[sIdx] || "" : "";
      }

      rowArr[idx] = String(value);
    });

    rows.push(rowArr.map((v) => (v === undefined ? "" : v)));
  });

  return rows;
}

async function parseXlsx(file) {
  const arrayBuffer = await file.arrayBuffer();
  const entries = await unzipEntries(arrayBuffer);

  const sharedStrings = parseSharedStrings(entries);
  const worksheetPath = findFirstWorksheetPath(entries);
  if (!worksheetPath) {
    throw new Error("No worksheet found in XLSX file.");
  }

  const sheetXml = getXmlEntry(entries, worksheetPath);
  if (!sheetXml) {
    throw new Error("Worksheet XML could not be read.");
  }

  const rows = parseWorksheetRows(sheetXml, sharedStrings);
  return normalizeRows(rows);
}

// -----------------------------
// Perceptron (From Scratch)
// -----------------------------
class Perceptron {
  constructor(inputSize) {
    this.weights = Array.from({ length: inputSize }, () => randBetween(-1, 1));
    this.bias = randBetween(-1, 1);
  }

  stepActivation(z) {
    return z >= 0 ? 1 : 0;
  }

  predict(inputs) {
    let sum = this.bias;
    for (let i = 0; i < this.weights.length; i += 1) {
      sum += this.weights[i] * inputs[i];
    }
    return this.stepActivation(sum);
  }

  train(samples, labels, learningRate, epochs) {
    const history = [];

    for (let epoch = 1; epoch <= epochs; epoch += 1) {
      let errors = 0;
      for (let i = 0; i < samples.length; i += 1) {
        const x = samples[i];
        const yTrue = labels[i];
        const yPred = this.predict(x);
        const error = yTrue - yPred;

        if (error !== 0) {
          errors += 1;
        }

        for (let j = 0; j < this.weights.length; j += 1) {
          this.weights[j] += learningRate * error * x[j];
        }
        this.bias += learningRate * error;
      }

      const accuracy = (samples.length - errors) / samples.length;
      const loss = errors / samples.length;
      history.push({ epoch, accuracy, loss });
    }

    return history;
  }
}

// -----------------------------
// Simulated Annealing (From Scratch)
// -----------------------------
class SimulatedAnnealing {
  constructor(allPlants, selectedPlants, options) {
    this.allPlants = allPlants;
    this.selectedPlants = selectedPlants;
    this.temperature = options.temperature;
    this.coolingRate = options.coolingRate;
    this.maxIterations = options.maxIterations;
  }

  routeCost(route) {
    const selectedSet = new Set(route.map((p) => p.id));

    let missed = 0;
    for (let i = 0; i < this.allPlants.length; i += 1) {
      const p = this.allPlants[i];
      if (p.predictedNeedsWater === 1 && !selectedSet.has(p.id)) {
        missed += 1;
      }
    }

    let extra = 0;
    for (let i = 0; i < route.length; i += 1) {
      if (route[i].predictedNeedsWater === 0) {
        extra += 1;
      }
    }

    const distance = pathDistance(route);
    return missed + distance + extra;
  }

  randomRoute() {
    return shuffle(this.selectedPlants);
  }

  randomNeighbor(route) {
    if (route.length < 2) {
      return [...route];
    }

    const next = [...route];
    let i = Math.floor(Math.random() * next.length);
    let j = Math.floor(Math.random() * next.length);

    while (j === i) {
      j = Math.floor(Math.random() * next.length);
    }

    [next[i], next[j]] = [next[j], next[i]];
    return next;
  }

  acceptanceProbability(delta, temp) {
    return Math.exp(-delta / temp);
  }

  // Returns generator-friendly state snapshots for animation.
  *runSteps() {
    let current = this.randomRoute();
    let currentCost = this.routeCost(current);

    let best = [...current];
    let bestCost = currentCost;

    let temp = this.temperature;

    for (let iteration = 1; iteration <= this.maxIterations; iteration += 1) {
      const neighbor = this.randomNeighbor(current);
      const neighborCost = this.routeCost(neighbor);
      const delta = neighborCost - currentCost;

      if (
        delta < 0 ||
        Math.random() < this.acceptanceProbability(delta, temp)
      ) {
        current = neighbor;
        currentCost = neighborCost;
      }

      if (currentCost < bestCost) {
        best = [...current];
        bestCost = currentCost;
      }

      temp *= this.coolingRate;
      if (temp < 1e-6) {
        temp = 1e-6;
      }

      yield {
        iteration,
        temp,
        currentRoute: [...current],
        bestRoute: [...best],
        currentCost,
        bestCost,
      };
    }
  }
}

// -----------------------------
// Rendering
// -----------------------------
function renderDatasetTable() {
  if (!state.dataset.length) {
    datasetTableBody.innerHTML =
      '<tr><td colspan="5" class="muted-cell">No valid rows found.</td></tr>';
    return;
  }

  const rows = state.dataset
    .map(
      (r, i) => `
      <tr>
        <td>${i + 1}</td>
        <td>${r.soilMoisture}</td>
        <td>${r.lastWatered}</td>
        <td>${r.plantType}</td>
        <td>${r.label}</td>
      </tr>
    `,
    )
    .join("");

  datasetTableBody.innerHTML = rows;
}

function modelPredictFromRaw(rawSample) {
  if (!state.trained || !state.perceptron || !state.scaler) {
    return 0;
  }
  const features = state.scaler.transform(rawSample);
  return state.perceptron.predict(features);
}

function drawPath(route, color, width, dashed = false) {
  if (!route || route.length < 2) {
    return;
  }

  ctx.save();
  ctx.beginPath();
  if (dashed) {
    ctx.setLineDash([8, 6]);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = width;

  const first = toCanvasPoint(route[0]);
  ctx.moveTo(first.x, first.y);

  for (let i = 1; i < route.length; i += 1) {
    const p = toCanvasPoint(route[i]);
    ctx.lineTo(p.x, p.y);
  }

  ctx.stroke();
  ctx.restore();
}

function toCanvasPoint(plant) {
  const padding = 20;
  const x = padding + (plant.x / 100) * (gardenCanvas.width - 2 * padding);
  const y =
    padding + ((100 - plant.y) / 100) * (gardenCanvas.height - 2 * padding);
  return { x, y };
}

function renderGarden() {
  ctx.clearRect(0, 0, gardenCanvas.width, gardenCanvas.height);

  drawPath(state.bestPath, "#1f4c1a", 3, false);
  drawPath(state.currentPath, "#ba5d2a", 2, true);

  state.plants.forEach((plant) => {
    const { x, y } = toCanvasPoint(plant);
    const selected = state.selectedIds.has(plant.id);

    ctx.beginPath();
    ctx.arc(x, y, selected ? 8 : 6.5, 0, Math.PI * 2);
    ctx.fillStyle = selected
      ? "#2d7cd6"
      : plant.predictedNeedsWater === 1
        ? "#d64435"
        : "#2f9d57";
    ctx.fill();

    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    ctx.fillStyle = "#233a2f";
    ctx.font = "12px Trebuchet MS";
    ctx.fillText(`#${plant.id}`, x + 8, y - 7);
  });
}

function updateDatasetStats(statusText) {
  datasetStatus.textContent = statusText;
  datasetCount.textContent = `Rows: ${state.dataset.length}`;
}

function setTrainOutputs({ accuracy, loss, epoch }) {
  accuracyOut.textContent =
    accuracy != null ? `${(accuracy * 100).toFixed(2)}%` : "-";
  lossOut.textContent = loss != null ? `${(loss * 100).toFixed(2)}%` : "-";
  epochOut.textContent = epoch != null ? String(epoch) : "-";
}

function setSaOutputs({ currentCost, bestCost, iteration, temperature }) {
  currentCostOut.textContent =
    currentCost != null ? currentCost.toFixed(3) : "-";
  bestCostOut.textContent = bestCost != null ? bestCost.toFixed(3) : "-";
  iterCountOut.textContent = iteration != null ? String(iteration) : "0";
  tempOut.textContent = temperature != null ? temperature.toFixed(4) : "-";
}

// -----------------------------
// Interaction Handlers
// -----------------------------
async function handleFileLoad(file) {
  if (!file) {
    return;
  }

  const ext = file.name.toLowerCase().split(".").pop();

  try {
    let result;

    if (ext === "csv") {
      const text = await file.text();
      result = normalizeRows(parseCSV(text));
    } else if (ext === "xlsx") {
      result = await parseXlsx(file);
    } else {
      throw new Error("Unsupported format. Please use CSV or XLSX.");
    }

    state.dataset = result.data;
    state.invalidRows = result.invalid;
    state.datasetPreviewRows = result.previewRows;

    renderDatasetTable();
    updateDatasetStats(`Loaded: ${file.name}`);

    state.trained = false;
    state.perceptron = null;
    state.scaler = null;
    historyLog.textContent = "Dataset loaded. Train the perceptron.";
    setTrainOutputs({ accuracy: null, loss: null, epoch: null });
  } catch (err) {
    state.dataset = [];
    state.invalidRows = 0;
    state.datasetPreviewRows = [];
    renderDatasetTable();
    updateDatasetStats(`Error: ${err.message}`);
  }
}

function handleTrain() {
  if (!state.dataset.length) {
    historyLog.textContent = "No dataset available. Load data first.";
    return;
  }

  const lr = Number(learningRateInput.value);
  const epochs = Number(epochsInput.value);

  if (
    !Number.isFinite(lr) ||
    lr <= 0 ||
    !Number.isFinite(epochs) ||
    epochs < 1
  ) {
    historyLog.textContent = "Invalid learning rate or epochs.";
    return;
  }

  state.scaler = featureScalerFromData(state.dataset);
  const samples = state.dataset.map((row) => state.scaler.transform(row));
  const labels = state.dataset.map((row) => row.label);

  state.perceptron = new Perceptron(3);
  const history = state.perceptron.train(samples, labels, lr, epochs);
  const last = history[history.length - 1];

  state.trained = true;
  setTrainOutputs({
    accuracy: last.accuracy,
    loss: last.loss,
    epoch: last.epoch,
  });

  historyLog.textContent = history
    .map(
      (h) =>
        `Epoch ${h.epoch}: accuracy=${(h.accuracy * 100).toFixed(2)}%  loss=${(h.loss * 100).toFixed(2)}%`,
    )
    .join("\n");

  // Refresh plant predictions after retraining.
  state.plants = state.plants.map((plant) => ({
    ...plant,
    predictedNeedsWater: modelPredictFromRaw(plant),
  }));
  renderGarden();
  addPlantStatus.textContent =
    "Model trained. New plants will be classified automatically.";
}

function handlePredict(event) {
  event.preventDefault();

  const sample = {
    soilMoisture: Number(predMoisture.value),
    lastWatered: Number(predLastWatered.value),
    plantType: Number(predPlantType.value),
  };

  if (
    !Number.isFinite(sample.soilMoisture) ||
    sample.soilMoisture < 0 ||
    sample.soilMoisture > 100 ||
    !Number.isFinite(sample.lastWatered) ||
    sample.lastWatered < 0 ||
    sample.lastWatered > 48 ||
    ![0, 1, 2].includes(sample.plantType)
  ) {
    predictResult.textContent = "Prediction: invalid input.";
    return;
  }

  if (!state.trained) {
    predictResult.textContent = "Prediction: model not trained yet.";
    return;
  }

  const pred = modelPredictFromRaw(sample);
  predictResult.textContent = `Prediction: ${pred} (${pred === 1 ? "Needs Water" : "No Water"})`;
}

function handleAddPlant(event) {
  event.preventDefault();

  const sample = {
    soilMoisture: Number(plantMoisture.value),
    lastWatered: Number(plantLastWatered.value),
    plantType: Number(plantType.value),
    x: clamp(Number(plantX.value), 0, 100),
    y: clamp(Number(plantY.value), 0, 100),
  };

  const valid =
    Number.isFinite(sample.soilMoisture) &&
    sample.soilMoisture >= 0 &&
    sample.soilMoisture <= 100 &&
    Number.isFinite(sample.lastWatered) &&
    sample.lastWatered >= 0 &&
    sample.lastWatered <= 48 &&
    [0, 1, 2].includes(sample.plantType) &&
    Number.isFinite(sample.x) &&
    Number.isFinite(sample.y);

  if (!valid) {
    addPlantStatus.textContent =
      "Invalid plant data. Check ranges and try again.";
    return;
  }

  const predictedNeedsWater = modelPredictFromRaw(sample);
  const plant = {
    id: state.plants.length
      ? Math.max(...state.plants.map((p) => p.id)) + 1
      : 1,
    ...sample,
    predictedNeedsWater,
  };

  state.plants.push(plant);
  state.selectedIds.add(plant.id);
  addPlantStatus.textContent = `Plant #${plant.id} added (${predictedNeedsWater === 1 ? "Needs Water" : "No Water"}).`;
  renderGarden();
  addPlantForm.reset();
}

function togglePlantSelectionAtCanvas(canvasX, canvasY) {
  const hitRadius = 10;
  for (let i = state.plants.length - 1; i >= 0; i -= 1) {
    const plant = state.plants[i];
    const p = toCanvasPoint(plant);
    const d = Math.sqrt((canvasX - p.x) ** 2 + (canvasY - p.y) ** 2);
    if (d <= hitRadius) {
      if (state.selectedIds.has(plant.id)) {
        state.selectedIds.delete(plant.id);
      } else {
        state.selectedIds.add(plant.id);
      }
      renderGarden();
      return;
    }
  }
}

function getSelectedPlants() {
  return state.plants.filter((p) => state.selectedIds.has(p.id));
}

function handleRunSA() {
  if (state.saRunning) {
    return;
  }

  const selected = getSelectedPlants();
  if (!selected.length) {
    saStatus.textContent = "No plants selected for optimization.";
    return;
  }

  if (!state.plants.length) {
    saStatus.textContent = "Add plants first.";
    return;
  }

  const options = {
    temperature: Number(saTemp.value),
    coolingRate: Number(saCooling.value),
    maxIterations: Number(saIterations.value),
  };

  if (
    !Number.isFinite(options.temperature) ||
    options.temperature <= 0 ||
    !Number.isFinite(options.coolingRate) ||
    options.coolingRate <= 0 ||
    options.coolingRate >= 1 ||
    !Number.isFinite(options.maxIterations) ||
    options.maxIterations < 1
  ) {
    saStatus.textContent = "Invalid SA parameters.";
    return;
  }

  const sa = new SimulatedAnnealing(state.plants, selected, options);
  const iterator = sa.runSteps();

  state.saRunning = true;
  runSaBtn.disabled = true;
  saStatus.textContent = "Optimization running (animated)...";

  function animate() {
    const step = iterator.next();
    if (step.done) {
      state.saRunning = false;
      runSaBtn.disabled = false;
      saStatus.textContent = "Optimization finished.";
      return;
    }

    const s = step.value;
    state.currentPath = s.currentRoute;
    state.bestPath = s.bestRoute;

    setSaOutputs({
      currentCost: s.currentCost,
      bestCost: s.bestCost,
      iteration: s.iteration,
      temperature: s.temp,
    });

    renderGarden();

    // Always animated: process one SA iteration per animation frame.
    state.saAnimationFrame = requestAnimationFrame(animate);
  }

  animate();
}

// -----------------------------
// Events
// -----------------------------
datasetFile.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  handleFileLoad(file);
});

trainBtn.addEventListener("click", handleTrain);
predictForm.addEventListener("submit", handlePredict);
addPlantForm.addEventListener("submit", handleAddPlant);
runSaBtn.addEventListener("click", handleRunSA);

gardenCanvas.addEventListener("click", (event) => {
  const rect = gardenCanvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (gardenCanvas.width / rect.width);
  const y = (event.clientY - rect.top) * (gardenCanvas.height / rect.height);
  togglePlantSelectionAtCanvas(x, y);
});

window.addEventListener("beforeunload", () => {
  if (state.saAnimationFrame) {
    cancelAnimationFrame(state.saAnimationFrame);
  }
});

// -----------------------------
// Initial render
// -----------------------------
updateDatasetStats("No dataset loaded");
setTrainOutputs({ accuracy: null, loss: null, epoch: null });
setSaOutputs({
  currentCost: null,
  bestCost: null,
  iteration: 0,
  temperature: null,
});
renderGarden();
