
import os
import re
import io
import unicodedata
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydub import AudioSegment

APP_DIR = Path(__file__).parent
OUT_DIR = APP_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Multi Voice Story AI")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


class Dialogue(BaseModel):
    speaker: str
    text: str
    emotion: str = "normal"


class GenerateRequest(BaseModel):
    dialogues: list[Dialogue]
    voices: dict[str, dict]
    model: str = "s2.1-pro-free"


def normalize_name(name):
    name = unicodedata.normalize("NFC", str(name or ""))
    name = name.replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", name.strip().lower())


ALIASES = {
    "ইয়ামিন": [
        "ইয়ামিন", "ইয়ামিন", "ইয়ামীন",
        "ইয়ামীন", "ইমিন", "yamin", "yameen"
    ],
    "ফয়সাল": [
        "ফয়সাল", "ফয়সাল", "ফয়সল",
        "ফয়সাল মামা", "ফয়সাল মামা",
        "faisal", "foysal"
    ],
    "শারমিন": [
        "শারমিন", "শর্মিন", "সারমিন", "sharmin"
    ],
    "বন্ধু": [
        "বন্ধু", "বর্ণনাকারী", "কথক", "narrator"
    ]
}

ALIAS_MAP = {}

for canonical, names in ALIASES.items():
    for name in names:
        ALIAS_MAP[normalize_name(name)] = canonical


def fix_speaker(name):
    return ALIAS_MAP.get(normalize_name(name))


# প্রতিটি চরিত্রের কথা বলার আলাদা ধরন
def speaker_direction(speaker):

    directions = {
        "ইয়ামিন": (
            "[lively, playful, expressive young character, "
            "natural conversational Bengali delivery] "
        ),

        "ফয়সাল": (
            "[expressive adult male character, humorous, "
            "animated natural conversational delivery] "
        ),

        "শারমিন": (
            "[warm, natural, expressive conversational "
            "female delivery] "
        ),

        "বন্ধু": (
            "[expressive Bengali storyteller, engaging narration, "
            "natural pacing and pauses] "
        )
    }

    return directions.get(
        speaker,
        "[natural conversational delivery] "
    )


# আবেগ অনুযায়ী অভিনয়ের নির্দেশনা
def emotion_tag(emotion):

    tags = {
        "normal": "[natural and relaxed delivery] ",

        "happy": "[happy, cheerful and smiling voice] ",

        "sad": "[sad, gentle and emotional voice] ",

        "crying": "[crying, emotional and trembling voice] ",

        "laughing": "[laughing naturally with amusement] ",

        "angry": "[angry, frustrated and forceful voice] ",

        "scared": "[frightened, nervous and shaky voice] ",

        "worried": "[worried, concerned and hesitant voice] ",

        "surprised": "[surprised, expressive reaction] ",

        "excited": "[excited, energetic and enthusiastic voice] ",

        "whisper": "[whispering softly and quietly] ",

        "shout": "[shouting loudly with strong emotion] ",

        "soft": "[speaking gently and softly] ",

        "emotional": "[deeply emotional and expressive voice] "
    }

    return tags.get(
        normalize_name(emotion),
        "[natural conversational delivery] "
    )


def detect_emotion(text):
    t = normalize_name(text)

    rules = [
        ("laughing", ["হা হা", "হাহা", "হিহি", "খিলখিল", "হেসে উঠ"]),
        ("crying", ["কাঁদতে", "কান্না", "চোখের পানি", "কেঁদে", "হাউমাউ"]),
        ("scared", ["ভয়", "ভয়", "বাঁচাও", "ভূত", "আতঙ্ক", "পালাও"]),
        ("angry", ["রাগ", "চুপ কর", "মারব", "ধমক", "বদমাশ", "বেয়াদব"]),
        ("sad", ["কষ্ট", "দুঃখ", "মন খারাপ", "একা", "হারিয়ে", "হারিয়ে", "আফসোস"]),
        ("worried", ["চিন্তা", "কী হবে", "কি হবে", "বিপদ", "সমস্যা"]),
        ("surprised", ["একি", "এ কী", "সত্যি", "বিশ্বাস হচ্ছে না", "অবাক", "কী বললে"]),
        ("excited", ["দারুণ", "অসাধারণ", "তাড়াতাড়ি", "তাড়াতাড়ি", "চলো চলো"]),
        ("happy", ["খুশি", "আনন্দ", "ভালো লাগছে", "ভাল লাগছে", "জিতে গেছি", "ধন্যবাদ", "বাহ"]),
    ]

    for emotion, words in rules:
        if any(word in t for word in words):
            return emotion

    return "normal"


@app.get("/", response_class=HTMLResponse)
def home():
    return (
        APP_DIR / "static" / "index.html"
    ).read_text(encoding="utf-8")


@app.post("/api/parse")
def parse_story(payload: dict):

    story = payload.get("story", "")

    if not story.strip():
        raise HTTPException(400, "গল্প লিখুন।")

    lines = []

    for raw in story.splitlines():

        raw = raw.strip()

        if not raw:
            continue

        match = re.match(r"^([^:：]{1,40})[:：]\s*(.+)$", raw)

        if match:

            original_speaker = match.group(1).strip()
            speaker = fix_speaker(original_speaker)

            if speaker is None:
                raise HTTPException(
                    400,
                    f"অচেনা চরিত্রের নাম: {original_speaker}"
                )

            text = match.group(2).strip()

            lines.append({
                "speaker": speaker,
                "text": text,
                "emotion": detect_emotion(text)
            })

    if not lines:
        raise HTTPException(
            400,
            "প্রতিটি সংলাপের শুরুতে চরিত্রের নাম ও কোলন দিন।"
        )

    return {
        "dialogues": lines,
        "speakers": list(
            dict.fromkeys(x["speaker"] for x in lines)
        )
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):

    api_key = os.getenv("FISH_API_KEY")

    if not api_key:
        raise HTTPException(
            500,
            "সার্ভারে FISH_API_KEY সেট করা নেই।"
        )

    if not req.dialogues:
        raise HTTPException(400, "কোনো সংলাপ পাওয়া যায়নি।")

    clips = []

    for idx, dialogue in enumerate(req.dialogues, start=1):

        speaker = fix_speaker(dialogue.speaker)

        if speaker is None:
            raise HTTPException(
                400,
                f"অচেনা চরিত্রের নাম: {dialogue.speaker}"
            )

        voice = req.voices.get(speaker)

        if not voice or not str(
            voice.get("voice_id", "")
        ).strip():

            raise HTTPException(
                400,
                f"{speaker} চরিত্রের Voice ID সেট করা নেই।"
            )

        original_text = dialogue.text.strip()

        if not original_text:
            continue

        emotion = dialogue.emotion or "normal"

        # চরিত্রের ধরন + আবেগ + আসল বাংলা সংলাপ
        final_text = (
            speaker_direction(speaker)
            + emotion_tag(emotion)
            + original_text
        )

        try:

            response = requests.post(
                "https://api.fish.audio/v1/tts",

                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "model": req.model or "s2.1-pro-free",
                },

                json={
                    "text": final_text,
                    "reference_id": voice["voice_id"].strip(),
                    "format": "mp3",
                },

                timeout=180
            )

            if response.status_code != 200:

                raise HTTPException(
                    502,
                    f"Fish Audio ত্রুটি (সংলাপ {idx}): "
                    + response.text[:500]
                )

            clip = AudioSegment.from_file(
                io.BytesIO(response.content),
                format="mp3"
            )

            clips.append(clip)

        except HTTPException:
            raise

        except Exception as e:

            raise HTTPException(
                502,
                f"সংলাপ {idx} তৈরি করা যায়নি: {str(e)}"
            )

    if not clips:
        raise HTTPException(
            400,
            "তৈরি করার মতো কোনো সংলাপ পাওয়া যায়নি।"
        )

    final_audio = AudioSegment.empty()

    for i, clip in enumerate(clips):

        if i:
            final_audio += AudioSegment.silent(
                duration=350
            )

        final_audio += clip

    out = OUT_DIR / "story_output.mp3"

    final_audio.export(
        out,
        format="mp3",
        bitrate="192k"
    )

    return {
        "audio_url": "/api/download",
        "dialogue_count": len(clips)
    }


@app.get("/api/download")
def download():

    path = OUT_DIR / "story_output.mp3"

    if not path.exists():
        raise HTTPException(
            404,
            "এখনো অডিও তৈরি হয়নি।"
        )

    return FileResponse(
        path,
        media_type="audio/mpeg",
        filename="multi_voice_story.mp3"
    )
