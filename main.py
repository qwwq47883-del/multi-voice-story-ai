
import os
import re
import io
import time
import uuid
import threading
import unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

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

# একই সময়ে একটিই গল্পের কাজ চলবে।
# প্রতিটি গল্পে সর্বোচ্চ ৩টি TTS অনুরোধ একসঙ্গে চলবে।
GENERATION_LOCK = threading.Lock()
LATEST_OUTPUT = None


class Dialogue(BaseModel):
    speaker: str
    text: str
    emotion: str = "normal"


class GenerateRequest(BaseModel):
    dialogues: list[Dialogue]
    voices: dict[str, dict]
    model: str = "s3-pro-free"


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


EMOTION_TAGS = {
    "normal": "",
    "happy": "[speak happily] ",
    "sad": "[sad] ",
    "crying": "[crying] ",
    "laughing": "[laughing] ",
    "angry": "[angry] ",
    "scared": "[speak fearfully] ",
    "worried": "[speak worriedly] ",
    "surprised": "[speak with surprise] ",
    "excited": "[excited] ",
    "whisper": "[whisper] ",
    "shout": "[shout] ",
    "soft": "[speak softly] ",
    "emotional": "[speak emotionally] "
}


def prepare_text(text, emotion):
    emotion = normalize_name(emotion)
    tag = EMOTION_TAGS.get(emotion, "")
    return tag + text.strip()


def detect_emotion(text):
    t = normalize_name(text)

    rules = [
        ("laughing", ["হা হা", "হাহা", "হিহি", "খিলখিল"]),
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


def generate_one_clip(task):
    idx, dialogue, api_key, model, job_id = task

    final_text = prepare_text(
        dialogue["text"],
        dialogue["emotion"]
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model,
    }

    payload = {
        "text": final_text,
        "reference_id": dialogue["voice_id"],
        "format": "mp3",
    }

    response = None

    for attempt in range(3):
        try:
            api_started = time.perf_counter()

            print(
                f"[{job_id}] [TTS] Dialogue {idx} started; "
                f"chars={len(final_text)}; attempt={attempt + 1}",
                flush=True
            )

            response = requests.post(
                "https://api.fish.audio/v1/tts",
                headers=headers,
                json=payload,
                timeout=180
            )

            api_elapsed = time.perf_counter() - api_started

            print(
                f"[{job_id}] [TTS] Dialogue {idx} finished; "
                f"status={response.status_code}; "
                f"seconds={api_elapsed:.1f}",
                flush=True
            )

            if response.status_code == 200:
                break

            if response.status_code not in [429, 502, 503, 504]:
                raise RuntimeError(
                    f"Fish Audio ত্রুটি (সংলাপ {idx}): "
                    + response.text[:500]
                )

        except requests.RequestException as e:
            print(
                f"[{job_id}] [TTS] Dialogue {idx} request error: {str(e)}",
                flush=True
            )

            if attempt == 2:
                raise RuntimeError(
                    f"সংলাপ {idx} তৈরি করা যায়নি: {str(e)}"
                )

        if attempt < 2:
            wait_time = 2 * (attempt + 1)

            print(
                f"[{job_id}] [TTS] Retrying dialogue {idx} "
                f"after {wait_time} seconds",
                flush=True
            )

            time.sleep(wait_time)

    if response is None or response.status_code != 200:
        raise RuntimeError(
            f"Fish Audio সংলাপ {idx} তৈরি করতে পারেনি। "
            f"Status: {response.status_code if response else 'No response'}"
        )

    decode_started = time.perf_counter()

    try:
        clip = AudioSegment.from_file(
            io.BytesIO(response.content),
            format="mp3"
        )

        print(
            f"[{job_id}] [AUDIO] Dialogue {idx} decoded in "
            f"{time.perf_counter() - decode_started:.1f}s",
            flush=True
        )

        return clip

    except Exception as e:
        raise RuntimeError(
            f"সংলাপ {idx}-এর অডিও পড়া যায়নি: {str(e)}"
        )


@app.post("/api/generate")
def generate(req: GenerateRequest):
    global LATEST_OUTPUT

    total_started = time.perf_counter()
    job_id = uuid.uuid4().hex[:8]

    api_key = os.getenv("FISH_API_KEY")

    if not api_key:
        raise HTTPException(
            500,
            "সার্ভারে FISH_API_KEY সেট করা নেই।"
        )

    if not req.dialogues:
        raise HTTPException(400, "কোনো সংলাপ পাওয়া যায়নি।")

    tasks = []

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

        tasks.append((
            idx,
            {
                "text": original_text,
                "emotion": dialogue.emotion,
                "voice_id": voice["voice_id"].strip()
            },
            api_key,
            req.model or "s3-pro-free",
            job_id
        ))

    if not tasks:
        raise HTTPException(
            400,
            "তৈরি করার মতো কোনো সংলাপ পাওয়া যায়নি।"
        )

    print(
        f"[{job_id}] [TTS] Generation started; "
        f"dialogues={len(tasks)}; "
        f"model={req.model}; workers=3",
        flush=True
    )

    # একই সময়ে অন্য গল্পের কাজ চললে এই কাজটি অপেক্ষা করবে।
    GENERATION_LOCK.acquire()

    try:
        # ঠিক ৩টি সংলাপ একসঙ্গে তৈরি হবে।
        # ফলাফল মূল সংলাপের ক্রমেই পাওয়া যাবে।
        with ThreadPoolExecutor(max_workers=3) as executor:
            clips = list(
                executor.map(generate_one_clip, tasks)
            )

        if not clips:
            raise RuntimeError("কোনো অডিও তৈরি হয়নি।")

        merge_started = time.perf_counter()

        final_audio = AudioSegment.empty()

        for i, clip in enumerate(clips):
            if i:
                final_audio += AudioSegment.silent(duration=350)

            final_audio += clip

        print(
            f"[{job_id}] [AUDIO] Merge completed in "
            f"{time.perf_counter() - merge_started:.1f}s",
            flush=True
        )

        # প্রতিটি গল্পের জন্য আলাদা MP3 ফাইল।
        out = OUT_DIR / f"story_{job_id}.mp3"

        export_started = time.perf_counter()

        final_audio.export(
            out,
            format="mp3",
            bitrate="192k"
        )

        print(
            f"[{job_id}] [AUDIO] Export completed in "
            f"{time.perf_counter() - export_started:.1f}s",
            flush=True
        )

        LATEST_OUTPUT = out

        total_elapsed = time.perf_counter() - total_started

        print(
            f"[{job_id}] [TTS] TOTAL generation time: "
            f"{total_elapsed:.1f}s",
            flush=True
        )

        return {
            "audio_url": f"/api/download/{job_id}",
            "dialogue_count": len(clips)
        }

    except Exception as e:
        print(
            f"[{job_id}] [TTS] Generation failed: {str(e)}",
            flush=True
        )

        raise HTTPException(
            502,
            str(e)
        )

    finally:
        GENERATION_LOCK.release()


@app.get("/api/download/{job_id}")
def download_job(job_id: str):
    # শুধু নির্দিষ্ট কাজের তৈরি অডিও ডাউনলোড হবে।
    if not re.fullmatch(r"[a-f0-9]{8}", job_id):
        raise HTTPException(400, "ভুল অডিও আইডি।")

    path = OUT_DIR / f"story_{job_id}.mp3"

    if not path.exists():
        raise HTTPException(
            404,
            "এই অডিও পাওয়া যায়নি। আবার তৈরি করুন।"
        )

    return FileResponse(
        path,
        media_type="audio/mpeg",
        filename="multi_voice_story.mp3"
    )


@app.get("/api/download")
def download():
    # পুরোনো Download URL-ও চালু রাখা হলো।
    if LATEST_OUTPUT is None or not LATEST_OUTPUT.exists():
        raise HTTPException(
            404,
            "এখনো অডিও তৈরি হয়নি।"
        )

    return FileResponse(
        LATEST_OUTPUT,
        media_type="audio/mpeg",
        filename="multi_voice_story.mp3"
    )
