"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Status = "idle" | "listening" | "thinking" | "speaking";
type CharacterFrame =
  | "idle"
  | "blink"
  | "wink"
  | "listening"
  | "thinking"
  | "speaking-1"
  | "speaking-2";

interface HistoryTurn {
  role: "user" | "model";
  text: string;
}

const OVERLAY_FRAMES: Exclude<CharacterFrame, "idle">[] = [
  "blink",
  "wink",
  "listening",
  "thinking",
  "speaking-1",
  "speaking-2",
];

const CHARACTER_FRAMES: Record<CharacterFrame, string> = {
  idle: "/character-idle.jpg",
  blink: "/character-blink.jpg",
  wink: "/character.jpg",
  listening: "/character-listening.jpg",
  thinking: "/character-thinking.jpg",
  "speaking-1": "/character-speaking-1.jpg",
  "speaking-2": "/character-speaking-2.jpg",
};

const TARGET_SAMPLE_RATE = 16000;
const PRE_SPEECH_MS = 500;
const SILENCE_HANGOVER_MS = 950;
const MIN_SPEECH_MS = 350;
const MAX_SPEECH_MS = 14000;
const SPEECH_RMS_THRESHOLD = 0.022;

function pickFemaleVoice(voices: SpeechSynthesisVoice[]): {
  voice: SpeechSynthesisVoice | null;
  pitch: number;
} {
  if (!voices.length) return { voice: null, pitch: 1.15 };

  const femalePattern =
    /gadis|damayanti|google bahasa indonesia|google us english|google uk english female|female|woman|girl|zira|aria|jenny|samantha|victoria|karen|sara|emma|olivia|hazel|libby|sonia|natasha|michelle|ana|clara|elena|helena|sabina|hedda|katja|hortense|julie|elsa|lucia|laura|monica|paulina|haruka|ayumi|kyoko|mei-jia|hanhan|yating|huihui|yaoyao|sun-hi|heami|siti|putri|ayu|dewi/i;
  const malePattern =
    /\b(andika|ardi|budi|rizky|male|man|boy|david|mark|george|ryan|guy|daniel|james|richard|sean|ravi|hemant|pablo|raul|stefan|cosimo|claude|henri|diego|jorge|thomas|paul|frank|christopher|eric|roger|steffan|tony)\b/i;

  const isFemale = (v: SpeechSynthesisVoice) =>
    femalePattern.test(v.name) && !malePattern.test(v.name);
  const isNotMale = (v: SpeechSynthesisVoice) => !malePattern.test(v.name);

  const idFemale = voices.find(
    (v) =>
      v.lang.toLowerCase().startsWith("id") &&
      /gadis|damayanti|female|woman|girl|siti|putri|ayu|dewi/i.test(v.name) &&
      !malePattern.test(v.name)
  );
  if (idFemale) return { voice: idFemale, pitch: 1.04 };

  const idFallbackFemale = voices.find(
    (v) => v.lang.toLowerCase().startsWith("id") && isFemale(v)
  );
  if (idFallbackFemale) return { voice: idFallbackFemale, pitch: 1.15 };

  const anyFemale = voices.find((v) => isFemale(v));
  if (anyFemale) return { voice: anyFemale, pitch: 1.08 };

  const idNonMale = voices.find(
    (v) => v.lang.toLowerCase().startsWith("id") && isNotMale(v)
  );
  if (idNonMale) return { voice: idNonMale, pitch: 1.18 };

  const anyNonMale = voices.find((v) => isNotMale(v));
  if (anyNonMale) return { voice: anyNonMale, pitch: 1.2 };

  return { voice: voices[0], pitch: 1.35 };
}

function downsampleBuffer(
  input: Float32Array,
  inputRate: number,
  targetRate: number
): Float32Array {
  if (inputRate === targetRate) return input;
  const ratio = inputRate / targetRate;
  const newLength = Math.max(1, Math.round(input.length / ratio));
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (
      let i = offsetBuffer;
      i < nextOffsetBuffer && i < input.length;
      i++
    ) {
      accum += input[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }

  return result;
}

function encodeWavBase64(samples: Float32Array, sampleRate: number): string {
  const dataLength = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataLength);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataLength, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataLength, true);

  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(clamped * 32767), true);
  }

  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

async function fetchFemaleTtsBlob(
  text: string,
  signal: AbortSignal
): Promise<Blob | null> {
  try {
    const response = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal,
    });
    if (!response.ok) return null;
    return await response.blob();
  } catch {
    return null;
  }
}

export default function Home() {
  const [status, setStatus] = useState<Status>("idle");
  const [activeFrame, setActiveFrame] = useState<CharacterFrame>("idle");
  const [isHearingVoice, setIsHearingVoice] = useState(false);
  const [botReply, setBotReply] = useState(
    "Halo! Silakan langsung berbicara denganku."
  );

  const thinkingTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const muteFallbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(
    null
  );
  const voicesRef = useRef<SpeechSynthesisVoice[]>([]);
  const mouthStepRef = useRef(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const ttsAbortRef = useRef<AbortController | null>(null);
  const speechRequestIdRef = useRef(0);
  const statusRef = useRef<Status>("idle");
  const isUnmountedRef = useRef(false);
  const historyRef = useRef<HistoryTurn[]>([]);
  const cooldownUntilRef = useRef(0);

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const handleUserAudioRef = useRef<(wavBase64: string) => void>(() => {});

  useEffect(() => {
    statusRef.current = status;
  }, [status]);

  const stopSpeechOutput = useCallback(() => {
    speechRequestIdRef.current += 1;
    ttsAbortRef.current?.abort();
    ttsAbortRef.current = null;
    if (audioRef.current) {
      audioRef.current.onplay = null;
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.pause();
      audioRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const clearTimers = useCallback(() => {
    if (thinkingTimerRef.current) {
      clearTimeout(thinkingTimerRef.current);
      thinkingTimerRef.current = null;
    }
    if (muteFallbackTimerRef.current) {
      clearTimeout(muteFallbackTimerRef.current);
      muteFallbackTimerRef.current = null;
    }
  }, []);

  const stopMicCapture = useCallback(() => {
    if (processorRef.current) {
      processorRef.current.onaudioprocess = null;
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
  }, []);

  useEffect(() => {
    isUnmountedRef.current = false;
    fetch("/api/tts", { method: "GET" }).catch(() => undefined);

    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      const loadVoices = () => {
        const list = window.speechSynthesis.getVoices();
        if (list.length > 0) {
          voicesRef.current = list;
        }
      };

      loadVoices();
      window.speechSynthesis.onvoiceschanged = loadVoices;
    }

    return () => {
      isUnmountedRef.current = true;
      clearTimers();
      stopSpeechOutput();
      stopMicCapture();
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.onvoiceschanged = null;
      }
    };
  }, [clearTimers, stopMicCapture, stopSpeechOutput]);

  // Natural blinking & occasional gentle wink during idle / listening
  useEffect(() => {
    if (status === "thinking" || status === "speaking" || isHearingVoice) return;

    let cancelled = false;
    let mainTimeout: ReturnType<typeof setTimeout>;
    let returnTimeout: ReturnType<typeof setTimeout>;

    const scheduleNextExpression = () => {
      const delay = 2800 + Math.random() * 2500;
      mainTimeout = setTimeout(() => {
        if (cancelled) return;
        const shouldWink = status === "idle" && Math.random() < 0.2;
        setActiveFrame(shouldWink ? "wink" : "blink");

        returnTimeout = setTimeout(
          () => {
            if (cancelled) return;
            setActiveFrame("idle");
            scheduleNextExpression();
          },
          shouldWink ? 750 : 150
        );
      }, delay);
    };

    setActiveFrame("idle");
    scheduleNextExpression();

    return () => {
      cancelled = true;
      clearTimeout(mainTimeout);
      clearTimeout(returnTimeout);
    };
  }, [status, isHearingVoice]);

  // Listening pose lock when user is actively speaking
  useEffect(() => {
    if (isHearingVoice && status === "listening") {
      setActiveFrame("listening");
    }
  }, [isHearingVoice, status]);

  // Thinking pose lock
  useEffect(() => {
    if (status === "thinking") {
      setActiveFrame("thinking");
    }
  }, [status]);

  // Smooth lip-sync mouth cadence while speaking
  useEffect(() => {
    if (status !== "speaking") return;

    const sequence: CharacterFrame[] = [
      "speaking-1",
      "speaking-2",
      "speaking-1",
      "idle",
    ];

    let cancelled = false;
    let tickTimeout: ReturnType<typeof setTimeout>;

    const stepMouth = () => {
      if (cancelled) return;
      mouthStepRef.current = (mouthStepRef.current + 1) % sequence.length;
      setActiveFrame(sequence[mouthStepRef.current]);
      const nextInterval = 135 + Math.random() * 75;
      tickTimeout = setTimeout(stepMouth, nextInterval);
    };

    stepMouth();

    return () => {
      cancelled = true;
      clearTimeout(tickTimeout);
    };
  }, [status]);

  const finishSpeaking = useCallback(() => {
    cooldownUntilRef.current = Date.now() + 450;
    statusRef.current = "listening";
    setStatus("listening");
  }, []);

  const speakSilentFallback = useCallback(
    (text: string) => {
      statusRef.current = "speaking";
      setStatus("speaking");
      const duration = Math.min(Math.max(text.length * 48, 1600), 6500);
      muteFallbackTimerRef.current = setTimeout(() => {
        finishSpeaking();
      }, duration);
    },
    [finishSpeaking]
  );

  const speakWithBrowserFallback = useCallback(
    (text: string) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        speakSilentFallback(text);
        return;
      }

      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);

      const freshVoices = window.speechSynthesis.getVoices();
      const availableVoices =
        freshVoices.length > 0 ? freshVoices : voicesRef.current;
      const { voice, pitch } = pickFemaleVoice(availableVoices);

      if (voice) {
        utterance.voice = voice;
        utterance.lang = voice.lang;
      } else {
        utterance.lang = "id-ID";
      }

      utterance.rate = 1.0;
      utterance.pitch = pitch;

      utterance.onstart = () => {
        statusRef.current = "speaking";
        setStatus("speaking");
      };
      utterance.onboundary = () => {
        setActiveFrame((prev) =>
          prev === "speaking-2" ? "speaking-1" : "speaking-2"
        );
      };
      utterance.onend = finishSpeaking;
      utterance.onerror = finishSpeaking;

      window.speechSynthesis.speak(utterance);
    },
    [finishSpeaking, speakSilentFallback]
  );

  const playFemaleAudio = useCallback(
    async (audioBlob: Blob | null, text: string, requestId: number) => {
      if (requestId !== speechRequestIdRef.current) return;

      if (!audioBlob) {
        speakWithBrowserFallback(text);
        return;
      }

      const objectUrl = URL.createObjectURL(audioBlob);
      const audio = new Audio(objectUrl);
      audioRef.current = audio;
      audioUrlRef.current = objectUrl;

      const cleanupAudio = () => {
        if (audioRef.current === audio) {
          audioRef.current = null;
        }
        if (audioUrlRef.current === objectUrl) {
          URL.revokeObjectURL(objectUrl);
          audioUrlRef.current = null;
        }
      };

      audio.onplay = () => {
        if (requestId === speechRequestIdRef.current) {
          statusRef.current = "speaking";
          setStatus("speaking");
        }
      };
      audio.onended = () => {
        cleanupAudio();
        if (requestId === speechRequestIdRef.current) {
          finishSpeaking();
        }
      };
      audio.onerror = () => {
        cleanupAudio();
        if (requestId === speechRequestIdRef.current) {
          speakWithBrowserFallback(text);
        }
      };

      try {
        await audio.play();
      } catch (err) {
        cleanupAudio();
        if (requestId === speechRequestIdRef.current) {
          console.warn("[GoSpeak] Audio play blocked or failed:", err);
          speakWithBrowserFallback(text);
        }
      }
    },
    [finishSpeaking, speakWithBrowserFallback]
  );

  const handleUserAudio = async (wavBase64: string) => {
    clearTimers();
    stopSpeechOutput();

    const requestId = speechRequestIdRef.current;
    statusRef.current = "thinking";
    setStatus("thinking");

    let reply = "";
    let silent = false;

    try {
      const chatController = new AbortController();
      ttsAbortRef.current = chatController;
      const chatRes = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          audioBase64: wavBase64,
          mimeType: "audio/wav",
          history: historyRef.current,
        }),
        signal: chatController.signal,
      });

      if (chatRes.ok) {
        const data = (await chatRes.json()) as {
          silent?: boolean;
          reply?: string;
        };
        silent = Boolean(data.silent);
        reply = data.reply?.trim() ?? "";
      } else {
        const errData = (await chatRes.json().catch(() => ({}))) as {
          error?: string;
        };
        console.warn("[GoSpeak] Chat API error:", chatRes.status, errData);
      }
    } catch (err) {
      console.warn("[GoSpeak] Chat fetch failed:", err);
    }

    if (requestId !== speechRequestIdRef.current) return;

    if (silent || !reply) {
      finishSpeaking();
      return;
    }

    historyRef.current = [
      ...historyRef.current.slice(-6),
      { role: "model", text: reply },
    ];

    const ttsController = new AbortController();
    ttsAbortRef.current = ttsController;
    const audioBlob = await fetchFemaleTtsBlob(reply, ttsController.signal);

    if (requestId !== speechRequestIdRef.current) return;

    setBotReply(reply);
    await playFemaleAudio(audioBlob, reply, requestId);
  };

  useEffect(() => {
    handleUserAudioRef.current = handleUserAudio;
  });

  const startMicCapture = useCallback(async () => {
    if (
      typeof window === "undefined" ||
      isUnmountedRef.current ||
      mediaStreamRef.current
    ) {
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setBotReply("Browser ini tidak mendukung akses mikrofon.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      if (isUnmountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      const audioCtx = new AudioContext();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume().catch(() => undefined);
      }

      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      mediaStreamRef.current = stream;
      audioCtxRef.current = audioCtx;
      processorRef.current = processor;

      const preMaxSamples = Math.floor((TARGET_SAMPLE_RATE * PRE_SPEECH_MS) / 1000);
      const minSpeechSamples = Math.floor((TARGET_SAMPLE_RATE * MIN_SPEECH_MS) / 1000);
      const maxSpeechSamples = Math.floor((TARGET_SAMPLE_RATE * MAX_SPEECH_MS) / 1000);

      let preChunks: Float32Array[] = [];
      let preSampleCount = 0;
      let speechChunks: Float32Array[] = [];
      let speechSampleCount = 0;
      let isRecordingSpeech = false;
      let lastVoiceTime = 0;
      let consecutiveVoiceFrames = 0;

      processor.onaudioprocess = (event) => {
        if (isUnmountedRef.current) return;

        // Ignore microphone while thinking/speaking or right after audio ends
        if (
          statusRef.current === "thinking" ||
          statusRef.current === "speaking" ||
          Date.now() < cooldownUntilRef.current
        ) {
          if (isRecordingSpeech) {
            setIsHearingVoice(false);
          }
          isRecordingSpeech = false;
          speechChunks = [];
          speechSampleCount = 0;
          consecutiveVoiceFrames = 0;
          return;
        }

        const rawInput = event.inputBuffer.getChannelData(0);
        const downsampled = downsampleBuffer(
          rawInput,
          audioCtx.sampleRate,
          TARGET_SAMPLE_RATE
        );

        let sumSq = 0;
        for (let i = 0; i < downsampled.length; i++) {
          sumSq += downsampled[i] * downsampled[i];
        }
        const rms = Math.sqrt(sumSq / downsampled.length);
        const now = Date.now();

        if (!isRecordingSpeech) {
          preChunks.push(downsampled);
          preSampleCount += downsampled.length;
          while (preSampleCount > preMaxSamples && preChunks.length > 1) {
            const removed = preChunks.shift();
            if (removed) preSampleCount -= removed.length;
          }

          if (rms >= SPEECH_RMS_THRESHOLD) {
            consecutiveVoiceFrames += 1;
            if (consecutiveVoiceFrames >= 2) {
              isRecordingSpeech = true;
              setIsHearingVoice(true);
              lastVoiceTime = now;
              speechChunks = [...preChunks];
              speechSampleCount = preSampleCount;
              preChunks = [];
              preSampleCount = 0;
              console.info("[GoSpeak] Menangkap suara...");
            }
          } else {
            consecutiveVoiceFrames = 0;
          }
          return;
        }

        speechChunks.push(downsampled);
        speechSampleCount += downsampled.length;

        if (rms >= SPEECH_RMS_THRESHOLD) {
          lastVoiceTime = now;
        }

        const silenceElapsed = now - lastVoiceTime;
        if (
          silenceElapsed >= SILENCE_HANGOVER_MS ||
          speechSampleCount >= maxSpeechSamples
        ) {
          const captured = speechChunks;
          const totalSamples = speechSampleCount;

          isRecordingSpeech = false;
          setIsHearingVoice(false);
          speechChunks = [];
          speechSampleCount = 0;
          consecutiveVoiceFrames = 0;

          if (totalSamples >= minSpeechSamples) {
            const merged = new Float32Array(totalSamples);
            let offset = 0;
            for (const chunk of captured) {
              merged.set(chunk, offset);
              offset += chunk.length;
            }
            const wavBase64 = encodeWavBase64(merged, TARGET_SAMPLE_RATE);
            console.info("[GoSpeak] Mengirim suara ke asisten...");
            handleUserAudioRef.current(wavBase64);
          }
        }
      };

      statusRef.current = "listening";
      setStatus("listening");
      console.info("[GoSpeak] Mikrofon aktif otomatis, silakan berbicara.");
    } catch (err) {
      console.warn("[GoSpeak] Gagal mengakses mikrofon:", err);
      setBotReply("Izinkan mikrofon di browser lalu ketuk layar sekali ya.");
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      startMicCapture();
    }, 250);
    return () => clearTimeout(timer);
  }, [startMicCapture]);

  return (
    <main
      onClick={() => {
        if (audioCtxRef.current?.state === "suspended") {
          audioCtxRef.current.resume().catch(() => undefined);
        }
        if (!mediaStreamRef.current) {
          startMicCapture();
        }
      }}
      className="relative flex min-h-screen w-full items-center justify-center overflow-hidden bg-black px-4 py-6 text-white select-none"
    >
      {/* Centerpiece Character + Mouth-Side Chat Bubble on Pure Black Background */}
      <section className="z-10 flex items-center justify-center w-full max-w-4xl">
        <div className="relative flex items-center justify-center">
          {/* Steady Character Portrait with Seamless Base Layer + Smooth Overlay Crossfade */}
          <div className="relative h-80 w-80 sm:h-[28rem] sm:w-[28rem] md:h-[32rem] md:w-[32rem]">
            <img
              src={CHARACTER_FRAMES.idle}
              alt="AI Character"
              draggable={false}
              className={`character-vignette pointer-events-none absolute inset-0 h-full w-full object-cover object-top select-none ${
                activeFrame === "idle" ? "block" : "hidden"
              }`}
            />

            {OVERLAY_FRAMES.map((frameKey) => (
              <img
                key={frameKey}
                src={CHARACTER_FRAMES[frameKey]}
                alt={`AI Character (${frameKey})`}
                draggable={false}
                className={`character-vignette pointer-events-none absolute inset-0 h-full w-full object-cover object-top select-none ${
                  activeFrame === frameKey ? "block" : "hidden"
                }`}
              />
            ))}

            {/* Chat Bubble Shifted Right of Mouth (hidden while thinking) */}
            {status !== "thinking" && (
              <div className="absolute z-20 bottom-[52%] left-[64%] w-48 sm:left-[78%] sm:w-80 md:w-96 transition-opacity duration-300 ease-out">
                <div className="relative rounded-2xl rounded-bl-sm border border-white/15 bg-zinc-900/90 px-4 py-3 text-left shadow-[0_10px_30px_rgba(0,0,0,0.75)] backdrop-blur-md">
                  {/* Speech Bubble Tail pointing toward mouth */}
                  <span
                    aria-hidden="true"
                    className="absolute -left-1.5 bottom-3 h-3 w-3 rotate-45 border-b border-l border-white/15 bg-zinc-900/90"
                  />

                  <p className="text-sm sm:text-base leading-relaxed text-white/95">
                    {botReply}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>
    </main>
  );
}
