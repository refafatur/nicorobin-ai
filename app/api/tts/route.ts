import { NextResponse, connection } from "next/server";
import {
  synthesizeIndonesianFemaleSpeech,
  warmUpFemaleTts,
} from "@/lib/female-tts";

export async function GET() {
  await connection();
  try {
    await warmUpFemaleTts();
    return NextResponse.json({ ready: true });
  } catch (error) {
    console.error("Female TTS warmup failed:", error);
    return NextResponse.json(
      { ready: false, error: "TTS engine unavailable" },
      { status: 500 }
    );
  }
}

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as { text?: unknown };
    const text = typeof body?.text === "string" ? body.text.trim() : "";

    if (!text) {
      return NextResponse.json(
        { error: "Missing text payload" },
        { status: 400 }
      );
    }

    const wav = await synthesizeIndonesianFemaleSpeech(text);
    const arrayBuffer = wav.buffer.slice(
      wav.byteOffset,
      wav.byteOffset + wav.byteLength
    ) as ArrayBuffer;

    return new Response(arrayBuffer, {
      status: 200,
      headers: {
        "Content-Type": "audio/wav",
        "Cache-Control": "no-store",
      },
    });
  } catch (error) {
    console.error("Female TTS synthesis failed:", error);
    return NextResponse.json(
      { error: "Failed to synthesize speech" },
      { status: 500 }
    );
  }
}
