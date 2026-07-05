import os
import json
import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import base64
import io

try:
    from google import genai
except ImportError:
    genai = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load dictionary
dict_path = os.path.join(os.path.dirname(__file__), "..", "dictionary.json")
try:
    with open(dict_path, "r") as f:
        gloss_dict = json.load(f)
except Exception:
    gloss_dict = []

# Optional: initialize genai client
client = None
if genai and os.getenv("GEMINI_API_KEY"):
    client = genai.Client()

class SignRequest(BaseModel):
    glossId: str

class SpeechRequest(BaseModel):
    transcript: str

@app.post("/sign-to-speech")
async def sign_to_speech(req: SignRequest):
    # Lookup gloss
    entry = next((item for item in gloss_dict if item["glossId"] == req.glossId), None)
    if not entry:
        phrase = req.glossId.replace("_", " ").title()
    else:
        phrase = entry["englishPhrase"]
    
    sentence = phrase
    try:
        if client:
            # call gemini with 3s timeout
            async def call_gemini():
                prompt = f"Convert this Indian Sign Language (ISL) gloss sequence into a natural, conversational, polite spoken English sentence. Return ONLY the sentence. Gloss: '{phrase}'"
                # Using synchronous call in thread for simplicity if async client not setup
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt
                )
                return response.text.strip()
                
            sentence = await asyncio.wait_for(asyncio.to_thread(call_gemini), timeout=3.0)
            sentence = await sentence # to_thread returns coroutine? No, returns result directly. Wait.
            # actually to_thread returns a coroutine that we await. So wait_for takes care of it.
    except Exception as e:
        print(f"Gemini fallback triggered due to: {e}")
        # fallback to just the canned phrase
        sentence = phrase

    # TTS using gTTS
    audioUrl = ""
    try:
        if gTTS:
            tts = gTTS(text=sentence, lang='en')
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            audio_b64 = base64.b64encode(fp.read()).decode('utf-8')
            audioUrl = f"data:audio/mp3;base64,{audio_b64}"
    except Exception as e:
        print(f"TTS fallback triggered: {e}")

    return {
        "sentence": sentence,
        "audioUrl": audioUrl
    }

# Simple in-memory context for demo (rolling window of 2 exchanges)
conversation_context = []

@app.post("/speech-to-sign")
async def speech_to_sign(req: SpeechRequest):
    global conversation_context
    transcript = req.transcript.lower()
    is_question = "?" in transcript or any(w in transcript for w in ["what", "where", "how", "who", "why", "can"])
    gloss_sequence = []

    # Prompt structure
    prompt = f"""
    You are an AI translating spoken English into a simplified Indian Sign Language (ISL) gloss sequence.
    Available Dictionary (JSON): {json.dumps([{'glossId': g['glossId'], 'englishPhrase': g['englishPhrase']} for g in gloss_dict])}
    
    Recent Context: {conversation_context[-2:]}
    Current Transcript: "{req.transcript}"
    
    Rules:
    1. Reorder into ISL Topic-Comment structure (e.g., Object-Subject-Verb or Time-Location-Topic-Comment).
    2. ONLY use glossIds from the Available Dictionary. Never invent new ones.
    3. Return a raw JSON array of glossIds. Example: ["bathroom", "where"]
    """

    try:
        if client:
            async def call_gemini_s2s():
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt
                )
                text = response.text.strip()
                # Extract JSON array
                start = text.find('[')
                end = text.rfind(']') + 1
                if start != -1 and end != 0:
                    return json.loads(text[start:end])
                return []

            gloss_sequence = await asyncio.wait_for(asyncio.to_thread(call_gemini_s2s), timeout=3.0)
            gloss_sequence = await gloss_sequence
    except Exception as e:
        print(f"Gemini S2S fallback triggered: {e}")
        gloss_sequence = None

    if not gloss_sequence:
        # Fallback: simple keyword matching
        gloss_sequence = []
        for g in gloss_dict:
            if g['glossId'].replace("_", " ") in transcript or any(v in transcript for v in g.get('variants', [])):
                gloss_sequence.append(g['glossId'])
        # If nothing matches, at least return something to prove it works
        if not gloss_sequence:
            gloss_sequence = ["hello"] if "hello" in transcript else []

    # Update context
    conversation_context.append({"user": req.transcript, "glosses": gloss_sequence})
    
    return {
        "glossSequence": [g for g in gloss_sequence if any(d['glossId'] == g for d in gloss_dict)],
        "isQuestion": is_question
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
