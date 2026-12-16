import { pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1';

let enginePromise = null;
let engineName = '';
const send = (type, payload = {}) => self.postMessage({ type, ...payload });

async function createEngine() {
  if (enginePromise) return enginePromise;
  enginePromise = (async () => {
    const canUseGPU = typeof navigator !== 'undefined' && !!navigator.gpu;
    let adapter = null;
    if (canUseGPU) {
      try { adapter = await navigator.gpu.requestAdapter(); } catch {}
    }
    const features = adapter ? adapter.features : new Set();
    const memory = self.navigator?.deviceMemory || 4;
    const highMemoryDesktop = memory >= 8;
    const supportsFP16 = features.has?.('shader-f16') || false;

    const candidates = [];
    // BEN2 is the preferred model for general objects and product photography.
    if (adapter && highMemoryDesktop && supportsFP16) {
      candidates.push({
        id: 'onnx-community/BEN2-ONNX',
        options: { device: 'webgpu', dtype: 'fp16' },
        label: 'BEN2 · WebGPU FP16'
      });
    }
    if (adapter && highMemoryDesktop && !supportsFP16) {
      candidates.push({
        id: 'Swedemom/ben2-fp32-onnx',
        options: { device: 'webgpu', dtype: 'fp32' },
        label: 'BEN2 · WebGPU FP32'
      });
    }
    // Browser-safe 512px BiRefNet is the fallback for devices that cannot run BEN2.
    if (adapter && supportsFP16) {
      candidates.push({
        id: 'studioludens/birefnet-lite-512',
        options: { device: 'webgpu', dtype: 'fp16' },
        label: 'BiRefNet Lite 512 · WebGPU'
      });
    }
    candidates.push({
      id: 'studioludens/birefnet-lite-512',
      options: { device: 'wasm', dtype: 'fp32' },
      label: 'BiRefNet Lite 512 · WASM'
    });

    let lastError;
    for (const candidate of candidates) {
      try {
        send('status', { message: 'Подготавливаю ' + candidate.label + '…' });
        const instance = await pipeline('background-removal', candidate.id, candidate.options);
        engineName = candidate.label;
        send('ready', { engine: engineName });
        return instance;
      } catch (error) {
        lastError = error;
        console.warn('[HALLIZAR background remover] model backend failed:', candidate.label, error);
        send('status', { message: candidate.label + ' недоступна, пробую совместимую модель…' });
      }
    }
    throw new Error('Не удалось запустить локальную модель. ' + (lastError?.message || 'Проверьте поддержку WebGPU и память браузера.'));
  })().catch(error => {
    enginePromise = null;
    throw error;
  });
  return enginePromise;
}

self.onmessage = async (event) => {
  const { type, id, blob } = event.data || {};
  if (type !== 'process' || !blob) return;
  try {
    const segmenter = await createEngine();
    send('status', { id, message: 'Выделяю объект с помощью ' + engineName + '…' });
    const { RawImage } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1');
    const input = await RawImage.fromBlob(blob);
    const output = await segmenter(input);
    const result = Array.isArray(output) ? output[0] : output;
    if (!result || typeof result.toBlob !== 'function') {
      throw new Error('Модель вернула результат в неизвестном формате.');
    }
    const png = await result.toBlob();
    if (!(png instanceof Blob) || !png.size) throw new Error('Модель вернула пустое изображение.');
    send('result', { id, blob: png, engine: engineName });
  } catch (error) {
    console.error('[HALLIZAR background remover]', error);
    send('error', { id, message: error?.message || String(error) });
  }
};
