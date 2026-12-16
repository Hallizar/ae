import { pipeline, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1';

const MODEL_ID = 'onnx-community/BEN2-ONNX';
let modelPromise = null;
let modelLabel = 'BEN2 · WebGPU FP16';

const send = (type, payload = {}) => self.postMessage({ type, ...payload });

async function getModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      if (!self.navigator?.gpu) {
        throw new Error('Для локальной обработки нужна поддержка WebGPU. Откройте инструмент в актуальном Chrome или Edge.');
      }
      const adapter = await self.navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('WebGPU не нашёл совместимый графический адаптер. Обработка через медленный CPU-режим намеренно отключена.');
      send('status', { message: 'Загружаю BEN2 (около 220 МБ, только один раз)…' });
      const instance = await pipeline('background-removal', MODEL_ID, {
        device: 'webgpu',
        dtype: 'fp16'
      });
      send('ready', { engine: modelLabel });
      return instance;
    })().catch(error => {
      // Keep the rejected promise: don't retry a 220 MB model download for
      // every queued file after a permanent device/runtime failure.
      throw new Error('Не удалось запустить BEN2 через WebGPU. ' + (error?.message || String(error)));
    });
  }
  return modelPromise;
}

function boxBlur(src, width, height, radius) {
  const horizontal = new Float32Array(src.length);
  const output = new Float32Array(src.length);
  const span = radius * 2 + 1;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    for (let x = -radius; x <= radius; x++) {
      const sx = Math.max(0, Math.min(width - 1, x));
      sum += src[row + sx];
    }
    for (let x = 0; x < width; x++) {
      horizontal[row + x] = sum / Math.min(width, span);
      const removeX = Math.max(0, x - radius);
      const addX = Math.min(width - 1, x + radius + 1);
      sum += src[row + addX] - src[row + removeX];
    }
  }

  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let y = -radius; y <= radius; y++) {
      const sy = Math.max(0, Math.min(height - 1, y));
      sum += horizontal[sy * width + x];
    }
    for (let y = 0; y < height; y++) {
      output[y * width + x] = sum / Math.min(height, span);
      const removeY = Math.max(0, y - radius);
      const addY = Math.min(height - 1, y + radius + 1);
      sum += horizontal[addY * width + x] - horizontal[removeY * width + x];
    }
  }
  return output;
}

// Edge-aware guided refinement: it follows real image edges and never expands
// the segmentation mask by a fixed number of pixels.
function refineAlpha(maskPixels, guidePixels, width, height) {
  const length = width * height;
  const guide = new Float32Array(length);
  const alpha = new Float32Array(length);
  const guideSq = new Float32Array(length);
  const guideAlpha = new Float32Array(length);

  for (let i = 0, p = 0; i < length; i++, p += 4) {
    guide[i] = (0.299 * guidePixels[p] + 0.587 * guidePixels[p + 1] + 0.114 * guidePixels[p + 2]) / 255;
    alpha[i] = maskPixels[p + 3] / 255;
    guideSq[i] = guide[i] * guide[i];
    guideAlpha[i] = guide[i] * alpha[i];
  }

  const radius = Math.max(2, Math.round(Math.min(width, height) / 180));
  const meanGuide = boxBlur(guide, width, height, radius);
  const meanAlpha = boxBlur(alpha, width, height, radius);
  const meanGuideSq = boxBlur(guideSq, width, height, radius);
  const meanGuideAlpha = boxBlur(guideAlpha, width, height, radius);
  const a = new Float32Array(length);
  const b = new Float32Array(length);

  for (let i = 0; i < length; i++) {
    const variance = Math.max(0, meanGuideSq[i] - meanGuide[i] * meanGuide[i]);
    const covariance = meanGuideAlpha[i] - meanGuide[i] * meanAlpha[i];
    a[i] = covariance / (variance + 0.0015);
    b[i] = meanAlpha[i] - a[i] * meanGuide[i];
  }

  const meanA = boxBlur(a, width, height, radius);
  const meanB = boxBlur(b, width, height, radius);
  const refined = new Uint8ClampedArray(length);
  for (let i = 0; i < length; i++) {
    const guided = Math.max(0, Math.min(1, meanA[i] * guide[i] + meanB[i]));
    // Conservative blend avoids halos and avoids growing the detected object.
    const value = alpha[i] * 0.72 + guided * 0.28;
    refined[i] = Math.round(Math.max(0, Math.min(1, value)) * 255);
  }
  return refined;
}

async function makeTransparentPng(sourceBlob, modelImage) {
  const source = await createImageBitmap(sourceBlob);
  const width = source.width;
  const height = source.height;
  const modelCanvas = modelImage.toCanvas();
  const modelWidth = modelCanvas.width;
  const modelHeight = modelCanvas.height;

  // Refine at a bounded working size to prevent large product photos from
  // allocating several full-resolution float buffers. 1024px bounds peak RAM.
  const scale = Math.min(1, 1024 / Math.max(modelWidth, modelHeight));
  const refineWidth = Math.max(1, Math.round(modelWidth * scale));
  const refineHeight = Math.max(1, Math.round(modelHeight * scale));
  const refineCanvas = new OffscreenCanvas(refineWidth, refineHeight);
  const refineCtx = refineCanvas.getContext('2d', { willReadFrequently: true });
  refineCtx.drawImage(modelCanvas, 0, 0, refineWidth, refineHeight);
  const maskImage = refineCtx.getImageData(0, 0, refineWidth, refineHeight);

  const guideCanvas = new OffscreenCanvas(refineWidth, refineHeight);
  const guideCtx = guideCanvas.getContext('2d', { willReadFrequently: true });
  guideCtx.drawImage(source, 0, 0, refineWidth, refineHeight);
  const guideImage = guideCtx.getImageData(0, 0, refineWidth, refineHeight);

  const refined = refineAlpha(maskImage.data, guideImage.data, refineWidth, refineHeight);
  for (let i = 0, p = 3; i < refined.length; i++, p += 4) maskImage.data[p] = refined[i];
  refineCtx.putImageData(maskImage, 0, 0);

  const output = new OffscreenCanvas(width, height);
  const outputCtx = output.getContext('2d');
  outputCtx.drawImage(source, 0, 0);
  outputCtx.globalCompositeOperation = 'destination-in';
  outputCtx.imageSmoothingEnabled = true;
  outputCtx.imageSmoothingQuality = 'high';
  outputCtx.drawImage(refineCanvas, 0, 0, width, height);
  outputCtx.globalCompositeOperation = 'source-over';

  const png = await output.convertToBlob({ type: 'image/png' });
  source.close();
  return png;
}

self.onmessage = async (event) => {
  const { type, id, blob } = event.data || {};
  if (type !== 'process' || !blob) return;
  try {
    const segmenter = await getModel();
    send('status', { id, message: 'Выделяю товар моделью BEN2…' });
    const input = await RawImage.fromBlob(blob);
    const output = await segmenter(input);
    const modelImage = Array.isArray(output) ? output[0] : output;
    if (!modelImage || typeof modelImage.toCanvas !== 'function') {
      throw new Error('BEN2 вернула результат в неизвестном формате.');
    }
    send('status', { id, message: 'Уточняю границы по исходным пикселям…' });
    const png = await makeTransparentPng(blob, modelImage);
    if (!png.size) throw new Error('Не удалось сформировать PNG.');
    send('result', { id, blob: png, engine: modelLabel });
  } catch (error) {
    console.error('[HALLIZAR BEN2]', error);
    send('error', { id, message: error?.message || String(error) });
  }
};
