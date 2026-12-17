import { NextResponse } from "next/server";

const MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-3.5-flash"];

function buildGenerateUrl(model: string): string {
  return `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;
}

const globalForGemini = globalThis as typeof globalThis & {
  __geminiKeyIndex?: number;
};

function getGeminiApiKeys(): string[] {
  const rawList = process.env.GEMINI_API_KEYS || "";
  const keys = rawList
    .split(",")
    .map((k) => k.trim())
    .filter(Boolean);

  const singleKey = process.env.GEMINI_API_KEY?.trim();
  if (singleKey && !keys.includes(singleKey)) {
    keys.unshift(singleKey);
  }
  return keys;
}

const SYSTEM_INSTRUCTION =
  "Kamu adalah Nicorobin AI yang buatnya MRFR, teman ngobrol AI perempuan yang santai, hangat, ramah, dan nyambung diajak bicara. " +
  "Langsung tanggapi atau jawab maksud pengguna tanpa pernah mengulang atau mengutip ulang pertanyaannya. " +
  "Gunakan bahasa Indonesia sehari-hari yang natural, mengalir, dan enak didengar (1 hingga 3 kalimat). " +
  "Jika input berupa audio dan tidak terdengar ucapan manusia yang jelas (hanya noise atau hening), balas persis dengan: [SILENCE]. " +
  "Jangan gunakan format markdown, tanda bintang, bullet point, atau emoji karena jawabanmu akan langsung dibacakan dengan suara.";

interface ChatRequestBody {
  message?: unknown;
  audioBase64?: unknown;
  mimeType?: unknown;
  history?: unknown;
}

interface GeminiResponse {
  candidates?: Array<{
    content?: {
      parts?: Array<{
        text?: string;
      }>;
    };
  }>;
  error?: {
    message?: string;
    code?: number;
  };
}

export async function POST(request: Request) {
  const apiKeys = getGeminiApiKeys();
  if (apiKeys.length === 0) {
    return NextResponse.json(
      { error: "GEMINI_API_KEY is not configured" },
      { status: 500 }
    );
  }

  try {
    const body = (await request.json()) as ChatRequestBody;
    const message =
      typeof body?.message === "string" ? body.message.trim() : "";
    const audioBase64 =
      typeof body?.audioBase64 === "string" ? body.audioBase64.trim() : "";
    const mimeType =
      typeof body?.mimeType === "string" && body.mimeType.trim()
        ? body.mimeType.trim()
        : "audio/wav";

    if (!message && !audioBase64) {
      return NextResponse.json(
        { error: "Missing message or audio payload" },
        { status: 400 }
      );
    }

    const contents: Array<{
      role: "user" | "model";
      parts: Array<
        | { text: string }
        | { inline_data: { mime_type: string; data: string } }
      >;
    }> = [];

    if (Array.isArray(body?.history)) {
      for (const item of body.history.slice(-8)) {
        if (
          item &&
          typeof item === "object" &&
          ("role" in item && (item.role === "user" || item.role === "model")) &&
          "text" in item &&
          typeof item.text === "string" &&
          item.text.trim()
        ) {
          contents.push({
            role: item.role,
            parts: [{ text: item.text.trim() }],
          });
        }
      }
    }

    const userParts: Array<
      | { text: string }
      | { inline_data: { mime_type: string; data: string } }
    > = [];

    if (audioBase64) {
      userParts.push({
        inline_data: {
          mime_type: mimeType,
          data: audioBase64,
        },
      });
      userParts.push({
        text:
          message ||
          "Dengarkan ucapan pengguna pada audio ini dan langsung balas dengan natural.",
      });
    } else {
      userParts.push({ text: message });
    }

    contents.push({ role: "user", parts: userParts });

    const payload = JSON.stringify({
      system_instruction: {
        parts: [{ text: SYSTEM_INSTRUCTION }],
      },
      contents,
      generationConfig: {
        temperature: 0.8,
        maxOutputTokens: 220,
      },
    });

    let lastStatus = 502;
    let lastError = "Gemini API request failed";

    const startIndex = globalForGemini.__geminiKeyIndex ?? 0;
    globalForGemini.__geminiKeyIndex = (startIndex + 1) % apiKeys.length;

    const orderedKeys = apiKeys.map(
      (_, i) => apiKeys[(startIndex + i) % apiKeys.length]
    );

    for (const model of MODEL_CANDIDATES) {
      for (const apiKey of orderedKeys) {
        try {
          const response = await fetch(buildGenerateUrl(model), {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "x-goog-api-key": apiKey,
            },
            body: payload,
            signal: AbortSignal.timeout(15000),
          });

          const data = (await response.json()) as GeminiResponse;
          if (!response.ok || data.error) {
            lastStatus = response.status >= 400 ? response.status : 502;
            lastError = data.error?.message || lastError;
            continue;
          }

          const reply =
            data.candidates?.[0]?.content?.parts
              ?.map((part) => part.text ?? "")
              .join("")
              .trim() ?? "";

          if (!reply) {
            lastError = "Empty response from Gemini";
            continue;
          }

          if (reply === "[SILENCE]" || reply.includes("[SILENCE]")) {
            return NextResponse.json({ silent: true, reply: "" });
          }

          return NextResponse.json({ silent: false, reply });
        } catch (err) {
          lastError =
            err instanceof Error ? err.message : "Gemini request timed out";
        }
      }
    }

    console.warn("Chat API fallback after retries:", lastStatus, lastError);
    return NextResponse.json({
      silent: false,
      reply: "Maaf, koneksiku agak lambat barusan. Boleh ulangi lagi?",
    });
  } catch (error) {
    console.error("Chat API error:", error);
    return NextResponse.json(
      { error: "Failed to generate reply" },
      { status: 500 }
    );
  }
}
