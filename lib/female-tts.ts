import fs from "node:fs/promises";
import path from "node:path";
import * as ort from "onnxruntime-web";
import { getPhonemes, initialize, setVoice } from "espeak-phonemizer";

interface VoiceConfig {
  audio: {
    sample_rate: number;
  };
  espeak: {
    voice: string;
  };
  inference: {
    noise_scale: number;
    length_scale: number;
    noise_w: number;
  };
  phoneme_id_map: Record<string, number[]>;
}

interface TtsEngine {
  config: VoiceConfig;
  session: ort.InferenceSession;
  scales: ort.Tensor;
  bosId: number;
  eosId: number;
  padId: number;
}

const MAX_TEXT_LENGTH = 600;
const MAX_CACHE_ENTRIES = 48;
const SENTENCE_PAUSE_SECONDS = 0.14;

const globalForTts = globalThis as typeof globalThis & {
  __femaleTtsEnginePromise?: Promise<TtsEngine>;
  __femaleTtsQueue?: Promise<unknown>;
  __femaleTtsCache?: Map<string, Uint8Array>;
};

function getAudioCache(): Map<string, Uint8Array> {
  if (!globalForTts.__femaleTtsCache) {
    globalForTts.__femaleTtsCache = new Map<string, Uint8Array>();
  }
  return globalForTts.__femaleTtsCache;
}

function getEngine(): Promise<TtsEngine> {
  if (!globalForTts.__femaleTtsEnginePromise) {
    globalForTts.__femaleTtsEnginePromise = createEngine().catch((error) => {
      globalForTts.__femaleTtsEnginePromise = undefined;
      throw error;
    });
  }
  return globalForTts.__femaleTtsEnginePromise;
}

async function createEngine(): Promise<TtsEngine> {
  const modelDir = path.join(process.cwd(), "models", "tts");
  const configPath = path.join(modelDir, "id_ID-news_tts-medium-q8.onnx.json");
  const modelPath = path.join(modelDir, "id_ID-news_tts-medium-q8.onnx");
  const espeakDistDir = path.join(
    process.cwd(),
    "node_modules",
    "espeak-phonemizer",
    "dist"
  );

  const [configRaw, modelBytes] = await Promise.all([
    fs.readFile(configPath, "utf8"),
    fs.readFile(modelPath),
  ]);
  const config = JSON.parse(configRaw) as VoiceConfig;

  await initialize(espeakDistDir);
  await setVoice(config.espeak.voice || "id");

  ort.env.wasm.numThreads = process.env.VERCEL ? 1 : 4;
  ort.env.wasm.wasmPaths =
    path.join(process.cwd(), "node_modules", "onnxruntime-web", "dist") +
    path.sep;
  const session = await ort.InferenceSession.create(modelBytes);
  const scales = new ort.Tensor(
    "float32",
    Float32Array.from([
      config.inference.noise_scale,
      config.inference.length_scale,
      config.inference.noise_w,
    ]),
    [3]
  );

  const map = config.phoneme_id_map;
  return {
    config,
    session,
    scales,
    bosId: map["^"]?.[0] ?? 1,
    eosId: map["$"]?.[0] ?? 2,
    padId: map["_"]?.[0] ?? 0,
  };
}

/** Normalizes brand terms and punctuation so eSpeak Indonesian reads naturally. */
function normalizeIndonesianSpeechText(input: string): string {
  return input
    .replace(/\bGoSpeak\b/gi, "Go Spik")
    .replace(/\breal-time\b/gi, "ril taim")
    .replace(/[“”"]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, MAX_TEXT_LENGTH);
}

function textToSentenceIds(engine: TtsEngine, text: string): number[][] {
  const map = engine.config.phoneme_id_map;
  const clauses = getPhonemes(text);
  const sentences: number[][] = [];
  let ids: number[] = [engine.bosId, engine.padId];

  for (const clause of clauses) {
    const normalizedPhonemes = (clause.phonemes || "").normalize("NFD");
    for (const ch of Array.from(normalizedPhonemes)) {
      const mapped = map[ch];
      if (!mapped) continue;
      for (const id of mapped) {
        ids.push(id, engine.padId);
      }
    }

    const terminatorIds = clause.terminator ? map[clause.terminator] : undefined;
    if (terminatorIds) {
      for (const id of terminatorIds) {
        ids.push(id, engine.padId);
      }
    }

    if (clause.isSentenceEnd) {
      ids.push(engine.eosId);
      sentences.push(ids);
      ids = [engine.bosId, engine.padId];
    }
  }

  if (ids.length > 2) {
    ids.push(engine.eosId);
    sentences.push(ids);
  }

  return sentences;
}

function encodeWavPcm16(samples: Float32Array, sampleRate: number): Uint8Array {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) {
      view.setUint8(offset + i, value.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);

  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(clamped * 32767), true);
  }

  return new Uint8Array(buffer);
}

function runSerialized<T>(task: () => Promise<T>): Promise<T> {
  const prev = globalForTts.__femaleTtsQueue ?? Promise.resolve();
  const next = prev.catch(() => undefined).then(task);
  globalForTts.__femaleTtsQueue = next;
  return next;
}

/** Preloads the local Piper Indonesian female voice engine in memory. */
export async function warmUpFemaleTts(): Promise<void> {
  await getEngine();
}

/** Synthesizes Indonesian female speech as a 22.05 kHz mono 16-bit PCM WAV buffer. */
export async function synthesizeIndonesianFemaleSpeech(
  rawText: string
): Promise<Uint8Array> {
  const text = normalizeIndonesianSpeechText(rawText);
  if (!text) {
    throw new Error("Text must not be empty.");
  }

  const cache = getAudioCache();
  const cached = cache.get(text);
  if (cached) {
    cache.delete(text);
    cache.set(text, cached);
    return cached;
  }

  return runSerialized(async () => {
    const again = cache.get(text);
    if (again) return again;

    const engine = await getEngine();
    const sentenceIds = textToSentenceIds(engine, text);
    if (sentenceIds.length === 0) {
      throw new Error("Unable to phonemize input text.");
    }

    const sampleRate = engine.config.audio.sample_rate;
    const pauseSamples = Math.floor(sampleRate * SENTENCE_PAUSE_SECONDS);
    const chunks: Float32Array[] = [];

    for (let i = 0; i < sentenceIds.length; i++) {
      const ids = sentenceIds[i];
      const input = new ort.Tensor(
        "int64",
        BigInt64Array.from(ids, (id) => BigInt(id)),
        [1, ids.length]
      );
      const inputLengths = new ort.Tensor(
        "int64",
        BigInt64Array.from([BigInt(ids.length)]),
        [1]
      );
      const output = await engine.session.run({
        input,
        input_lengths: inputLengths,
        scales: engine.scales,
      });

      const audioTensor = output.output;
      if (!(audioTensor?.data instanceof Float32Array)) {
        throw new Error("Unexpected ONNX output tensor type.");
      }

      chunks.push(new Float32Array(audioTensor.data));
      if (i < sentenceIds.length - 1) {
        chunks.push(new Float32Array(pauseSamples));
      }
    }

    const totalSamples = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const wav = encodeWavPcm16(merged, sampleRate);
    if (cache.size >= MAX_CACHE_ENTRIES) {
      const oldestKey = cache.keys().next().value;
      if (oldestKey !== undefined) {
        cache.delete(oldestKey);
      }
    }
    cache.set(text, wav);
    return wav;
  });
}
