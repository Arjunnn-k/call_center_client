"""
Generate Static Audio Files for Task Entry Prompts

This script pre-generates WAV audio files for static task entry messages
using the Cartesia TTS service (via the official Python SDK).

Usage:
    python generate_static_audio.py

The generated files will be saved to the static-audio/ directory.
"""

import os
from pathlib import Path
import asyncio
from dotenv import load_dotenv

load_dotenv(".env.local")

# Output directory for generated audio files
OUTPUT_DIR = Path(__file__).parent / "static-audio"

# Cartesia TTS config
CARTESIA_VOICE_ID = "9b155ffa-4eb4-4ff7-969b-c770916b4aaa"
CARTESIA_LANGUAGE = "hi"
CARTESIA_MODEL_ID = "sonic-3"  # TTS model

# Static prompts to generate audio for
STATIC_PROMPTS = {
    "collect_concerns.wav": (
        "क्या आपको अपनी निसान से कोई दिक्कत महसूस हुई है—जैसे आवाज़, AC कूलिंग, "
        "Mileage कम होना या कुछ और जो हम Servicing के time चेक करें?"
    ),
    "select_service_center.wav": (
        "आपके area में हमारे दो authorized service centers हैं — एक राम मंदिर में और "
        "दूसरा नवी मुंबई में. Aapke liye kaunsa center ज़्यादा convenient रहेगा?"
    ),
    "select_service_type.wav": (
        "हम pick-up और drop service भी देते हैं। आप उसे लेना चाहेंगे या "
        "खुद service centre आएँगे?"
    ),
    "book_pickup.wav": (
        "Aap Vehicle pick-up के लिए कौन सी date और time आपके लिए सबसे convenient होगा? "
        "हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।"
    ),
    "book_visit.wav": (
        "Aapke visit के लिए जो exact date और time आपके लिए सबसे convenient हो, कृपया बता दीजिए। "
        "हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।"
    ),
}


def save_bytes_iter_as_wav(bytes_iter, output_path: Path):
    """
    Write the Cartesia bytes stream chunks to a single WAV file.
    """
    with open(output_path, "wb") as f:
        for chunk in bytes_iter:
            f.write(chunk)
    print(f"Saved: {output_path.name}")


async def generate_all():
    """Generate all static audio files."""
    from cartesia import Cartesia

    print("\nInitializing Cartesia client…")
    client = Cartesia(api_key=os.getenv("CARTESIA_API_KEY"))

    # Create Output Directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR.absolute()}")

    success_count = 0
    total = len(STATIC_PROMPTS)

    for filename, text in STATIC_PROMPTS.items():
        print(f"\nGenerating: {filename}")
        try:
            # Cartesia SDK returns an iterator of bytes which must be written chunk-by-chunk
            audio_bytes_iter = client.tts.bytes(
                model_id=CARTESIA_MODEL_ID,
                transcript=text,
                voice={"mode": "id", "id": CARTESIA_VOICE_ID},
                language=CARTESIA_LANGUAGE,
                output_format={
                    "container": "wav",        # wav container
                    "encoding": "pcm_s16le",   # 16-bit PCM
                    "sample_rate": 16000       # typical sample rate
                },
            )
            save_bytes_iter_as_wav(audio_bytes_iter, OUTPUT_DIR / filename)
            success_count += 1

        except Exception as e:
            print(f"Error generating {filename}: {e}")

    print("\n=================================")
    print("Static Audio Generation Complete!")
    print(f"  Generated: {success_count}/{total} files")
    print(f"  Output: {OUTPUT_DIR.absolute()}")
    print("=================================")


if __name__ == "__main__":
    asyncio.run(generate_all())
