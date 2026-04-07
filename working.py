import sounddevice as sd
import numpy as np
import queue
import re
import threading
import whisper

# =========================
# CONFIG
# =========================
SAMPLE_RATE = 16000
DURATION = 5  # seconds per chunk

# =========================
# GLOBAL STATE
# =========================
called_numbers = set()
game_state = "RUNNING"  # RUNNING / PAUSED
q = queue.Queue()

# Load Whisper model
model = whisper.load_model("base")

# =========================
# AUDIO RECORDING
# =========================
def audio_callback(indata, frames, time, status):
    q.put(indata.copy())


def record_chunk():
    audio_data = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=audio_callback):
        for _ in range(int(SAMPLE_RATE / 1024 * DURATION)):
            audio_data.append(q.get())
    return np.concatenate(audio_data, axis=0)

# =========================
# SPEECH TO TEXT
# =========================
def speech_to_text(audio):
    audio = audio.flatten()
    result = model.transcribe(audio, fp16=False)
    return result['text']

# =========================
# TEXT NORMALIZATION
# =========================
def normalize_text(text):
    text = text.lower()

    replacements = {
        "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9",
    }

    for word, digit in replacements.items():
        text = text.replace(word, digit)

    # handle "double 3" -> "33"
    text = re.sub(r"double (\d)", lambda m: m.group(1)*2, text)

    # handle "2 and 8" -> "28"
    text = re.sub(r"(\d) and (\d)", lambda m: m.group(1)+m.group(2), text)

    return text

# =========================
# NUMBER EXTRACTION
# =========================
def extract_numbers(text):
    nums = re.findall(r'\b([1-9][0-9]?)\b', text)
    return [int(n) for n in nums if 1 <= int(n) <= 90]

# =========================
# STORE NUMBERS
# =========================
def add_numbers(nums):
    for n in nums:
        if n not in called_numbers:
            print(f"New Number Called: {n}")
            called_numbers.add(n)

# =========================
# VALIDATE TICKET
# =========================
def validate_ticket(ticket_nums):
    missing = [n for n in ticket_nums if n not in called_numbers]
    if not missing:
        return True, []
    return False, missing

# =========================
# MAIN LOOP
# =========================
def game_loop():
    global game_state

    print("Game Started! Speak numbers...")

    while True:
        if game_state == "RUNNING":
            audio = record_chunk()
            text = speech_to_text(audio)
            print(f"Heard: {text}")

            normalized = normalize_text(text)
            nums = extract_numbers(normalized)

            add_numbers(nums)

        elif game_state == "PAUSED":
            print("\n--- VALIDATION MODE ---")
            print("Speak ticket numbers...")

            audio = record_chunk()
            text = speech_to_text(audio)
            print(f"Ticket Input: {text}")

            ticket_nums = extract_numbers(normalize_text(text))
            print(f"Parsed Ticket Numbers: {ticket_nums}")

            valid, missing = validate_ticket(ticket_nums)

            if valid:
                print("VALID WIN! 🎉")
            else:
                print(f"INVALID! Missing numbers: {missing}")

            print("Resuming game...\n")
            game_state = "RUNNING"

# =========================
# CONTROL THREAD
# =========================
def control_loop():
    global game_state

    while True:
        cmd = input("Type 'p' to pause, 'r' to resume: ").strip().lower()

        if cmd == 'p':
            game_state = "PAUSED"
        elif cmd == 'r':
            game_state = "RUNNING"

# =========================
# START THREADS
# =========================
if __name__ == "__main__":
    threading.Thread(target=control_loop, daemon=True).start()
    game_loop()
