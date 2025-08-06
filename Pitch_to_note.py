import os
from moviepy import VideoFileClip, AudioFileClip
import crepe
import librosa
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# --- Part 1: Convert input to WAV ---
def convert_to_wav(input_path, output_wav_path):
    ext = os.path.splitext(input_path)[1].lower()

    video_exts = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    audio_exts = ['.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac']

    if ext in video_exts:
        try:
            video = VideoFileClip(input_path)
            if video.audio:
                video.audio.write_audiofile(output_wav_path)
                print(f"✅ Extracted audio from video to {output_wav_path}")
            else:
                print("❌ No audio stream found in the video.")
        except Exception as e:
            print(f"❌ Error processing video: {e}")

    elif ext in audio_exts:
        try:
            audio = AudioFileClip(input_path)
            audio.write_audiofile(output_wav_path)
            print(f"✅ Converted audio to {output_wav_path}")
        except Exception as e:
            print(f"❌ Error processing audio file: {e}")

    else:
        print(f"❌ Unsupported file format: {ext}")

# --- Part 2: Load WAV Audio ---
def load_audio(path, sr=16000):
    print(f"\n🎧 Loading audio file: {os.path.basename(path)}")
    y, _ = librosa.load(path, sr=sr, mono=True)
    print(f"📈 Loaded {len(y)} samples at {sr} Hz")
    return y, sr

# --- Part 3: Convert frequency (Hz) to musical note ---
def hz_to_note(freq):
    if freq <= 0:
        return None
    A4 = 440.0
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F',
             'F#', 'G', 'G#', 'A', 'A#', 'B']
    note_number = int(round(12 * np.log2(freq / A4))) + 57
    note_index = note_number % 12
    octave = note_number // 12
    return f"{notes[note_index]}{octave}"

# --- Part 4: Run pitch analysis using CREPE ---
def analyze_pitch(audio, sr):
    print("\n🎵 Analyzing pitch with CREPE...")
    time, frequency, confidence, _ = crepe.predict(audio, sr, viterbi=True)
    print("✅ Pitch analysis complete.")
    return time, frequency, confidence

# --- Part 5: Summarize notes ---
def summarize_notes(frequency, confidence, threshold=0.5):
    notes = [hz_to_note(f) for f, c in zip(frequency, confidence) if c > threshold and f > 0]
    note_counts = Counter(notes)
    return note_counts, min(frequency[confidence > threshold]), max(frequency[confidence > threshold])

# --- Part 6: Plot note timeline ---
def plot_pitch_notes(time, frequency, confidence, threshold=0.5):
    note_labels = []
    note_times = []

    for t, f, c in zip(time, frequency, confidence):
        if c > threshold:
            note = hz_to_note(f)
            if note:
                note_labels.append(note)
                note_times.append(t)

    unique_notes = sorted(set(note_labels))
    note_to_y = {n: i for i, n in enumerate(unique_notes)}
    y = [note_to_y[n] for n in note_labels]

    plt.figure(figsize=(12, 5))
    plt.scatter(note_times, y, c='blue', s=10)
    plt.yticks(range(len(unique_notes)), unique_notes)
    plt.xlabel("Time (s)")
    plt.ylabel("Note")
    plt.title("Pitch to Note Over Time")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    input_file = "Video.mp4"         # Change to audio or video input file
    wav_file = "converted_audio.wav" # Output WAV file

    convert_to_wav(input_file, wav_file)

    audio, sr = load_audio(wav_file)
    time, frequency, confidence = analyze_pitch(audio, sr)

    # Summary
    note_counts, f_min, f_max = summarize_notes(frequency, confidence)
    top_notes = note_counts.most_common(5)

    print("\n🎼 Most common notes:")
    for note, count in top_notes:
        print(f"  {note}: {count} times")

    print(f"\n📊 Pitch range: {f_min:.2f} Hz to {f_max:.2f} Hz")

    plot_pitch_notes(time, frequency, confidence)