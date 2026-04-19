#!/usr/bin/env python3
"""
Add a count-in click track to an audio file.

Usage:
    python add_count_in.py input.mp3 --lead-in "1 2 3 4 1 &"
    python add_count_in.py input.m4a --bpm 120 --lead-in "1 2 3 4"
    python add_count_in.py input.wav --lead-in "1 & 2 & 3 & 4 &" --music-enters "&"

Lead-in notation:
    Use beat numbers (1, 2, 3, 4) and "&" for the upbeat (halfway between beats).
    Each symbol gets a click. The LAST symbol is where the music enters —
    it gets a click too, and the music starts immediately after it
    (or on it, depending on --music-enters).

    Examples:
        "1 2 3 4"           → 4 clicks, music enters right on the next beat 1
        "1 2 3 4 1"         → 5 clicks, music enters right after beat 1 (on the downbeat)
        "1 2 3 4 1 &"       → 5 clicks + music enters on the "&" of 1
        "1 2 3 4 1 2 3 4"   → 2 full bars of count-in

    The script figures out the timing from the BPM — each beat number is
    one beat apart, "&" is half a beat after the previous beat.

Options:
    --bpm BPM             Set BPM manually (otherwise auto-detected)
    --music-enters WHERE  Where the music starts AFTER the last click:
                            "beat" = immediately, no gap (default)
                            "&"    = half a beat after the last click
    --click-freq HZ       Click tone frequency in Hz (default: 1200)
    --click-vol VOL       Click volume 0.0-1.0 (default: 0.8)
    --output FILE         Output filename (default: input_countin.mp3)
    --trim-silence        Auto-trim leading silence from the input
    --no-trim             Don't trim leading silence (default: auto-detect)
    --analyze-tuning      Analyze tuning offset from A=440 and report cents
                            deviation. Does not generate an output file.

Requires: librosa, numpy, soundfile, ffmpeg
Install:  pip install librosa numpy soundfile
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf


def analyze_tuning(audio_path, sr=44100):
    """
    Analyze tuning offset from A=440 across the entire track.

    Detects pitched notes, finds each one's deviation from the nearest
    equal-temperament semitone, and reports the median offset in cents.
    """
    import librosa

    y, sr = librosa.load(audio_path, sr=sr, mono=True)

    # Skip leading silence
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    rms_times = librosa.frames_to_time(range(len(rms)), sr=sr, hop_length=256)
    threshold = np.max(rms) * 0.02
    first_sound_idx = np.argmax(rms > threshold)
    music_start = rms_times[first_sound_idx]
    start_sample = int(music_start * sr)
    segment = y[start_sample:]

    # Pitch detection with pyin
    f0, voiced_flag, voiced_probs = librosa.pyin(
        segment, fmin=60, fmax=2000, sr=sr,
        frame_length=2048, hop_length=512,
    )

    # Calculate cents deviation from nearest semitone for each detected pitch
    cents_deviations = []
    for freq, prob in zip(f0, voiced_probs):
        if freq is None or np.isnan(freq) or prob < 0.4:
            continue
        # Semitones from A4=440
        semitones = 12 * np.log2(freq / 440.0)
        nearest = round(semitones)
        cents_off = (semitones - nearest) * 100
        cents_deviations.append(cents_off)

    if not cents_deviations:
        print("Could not detect enough pitched notes to analyze tuning.")
        return None

    cents_deviations = np.array(cents_deviations)
    median_offset = np.median(cents_deviations)
    implied_a4 = 440.0 * 2 ** (median_offset / 1200)

    print(f"Tuning Analysis")
    print(f"===============")
    print(f"Pitched frames analyzed: {len(cents_deviations)}")
    print(f"Median offset: {median_offset:+.1f} cents from A=440")
    print(f"Implied A4: {implied_a4:.1f} Hz")
    print()
    if abs(median_offset) < 5:
        print("Verdict: Effectively in tune with A=440.")
    else:
        direction = "flat" if median_offset < 0 else "sharp"
        print(f"Verdict: {abs(median_offset):.0f} cents {direction} of A=440.")
        print(f"To match A=440, pitch-shift by {-median_offset:+.0f} cents.")

    return median_offset


def detect_bpm(audio_path, sr=44100):
    """Auto-detect BPM using librosa."""
    import librosa

    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if hasattr(tempo, "__len__"):
        tempo = tempo[0]
    return round(float(tempo), 1)


def find_music_start(audio_path, sr=44100, threshold_pct=0.02):
    """Find where the music actually starts (in seconds)."""
    import librosa

    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    rms_times = librosa.frames_to_time(range(len(rms)), sr=sr, hop_length=256)
    threshold = np.max(rms) * threshold_pct
    first_sound_idx = np.argmax(rms > threshold)
    return float(rms_times[first_sound_idx])


def make_click(sr, freq=1200, duration=0.03, volume=0.8):
    """Generate a short, punchy click sound."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    click = (
        0.6 * np.sin(2 * np.pi * freq * t)
        + 0.3 * np.sin(2 * np.pi * freq * 1.5 * t)
        + 0.1 * np.sin(2 * np.pi * freq * 2.5 * t)
    )
    envelope = np.exp(-t * 120)
    return click * envelope * volume


def parse_lead_in(notation, bpm):
    """
    Parse lead-in notation into a list of click times (in seconds).

    Each beat number (1-9) advances one full beat from the previous beat number.
    "&" is half a beat after the previous position.

    Returns list of click times relative to the start.
    """
    beat_dur = 60.0 / bpm
    tokens = notation.strip().split()
    times = []
    current_time = 0.0

    for i, token in enumerate(tokens):
        if i == 0:
            # First token always starts at 0
            times.append(0.0)
        elif token == "&":
            # "&" is half a beat after the previous beat position
            times.append(current_time + beat_dur * 0.5)
        else:
            # Beat number — one full beat after the last beat-number position
            times.append(current_time + beat_dur)

        current_time = times[-1]

    return times


def build_count_in(click_times, music_enters, bpm, sr, click_freq, click_vol):
    """
    Build the count-in audio array.

    click_times: list of times (seconds) where clicks go
    music_enters: "beat" (music right after last click) or "&" (half beat gap)
    """
    beat_dur = 60.0 / bpm

    # Calculate total duration: last click + gap for music entry
    last_click = click_times[-1]
    if music_enters == "&":
        total_dur = last_click + beat_dur * 0.5
    else:
        # Music enters on the next beat after the last click
        total_dur = last_click + beat_dur

    total_samples = int(total_dur * sr)
    count_in = np.zeros(total_samples)

    click = make_click(sr, freq=click_freq, volume=click_vol)

    for t in click_times:
        start = int(t * sr)
        end = start + len(click)
        if end <= total_samples:
            count_in[start:end] += click

    # Normalize
    peak = np.max(np.abs(count_in))
    if peak > 0:
        count_in = count_in / peak * click_vol

    return count_in


def load_audio_as_mono(input_path, sr=44100):
    """Load any audio format as mono WAV using ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_path,
            "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
            tmp_path,
        ],
        capture_output=True,
        check=True,
    )

    audio, _ = sf.read(tmp_path)
    os.unlink(tmp_path)
    return audio


def export_mp3(audio_array, sr, output_path, bitrate="192k"):
    """Export numpy array to MP3 via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    sf.write(tmp_path, audio_array, sr)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", tmp_path,
            "-codec:a", "libmp3lame", "-b:a", bitrate,
            output_path,
        ],
        capture_output=True,
        check=True,
    )

    os.unlink(tmp_path)


def main():
    parser = argparse.ArgumentParser(
        description="Add a count-in click track to an audio file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", help="Input audio file (mp3, m4a, wav, etc.)")
    parser.add_argument("--lead-in", default=None,
                        help='Beat notation, e.g. "1 2 3 4 1 &" (required for count-in)')
    parser.add_argument("--bpm", type=float, default=None,
                        help="BPM (auto-detected if omitted)")
    parser.add_argument("--music-enters", choices=["beat", "&"], default="beat",
                        help='Where music starts after last click (default: beat)')
    parser.add_argument("--click-freq", type=float, default=1200,
                        help="Click frequency in Hz (default: 1200)")
    parser.add_argument("--click-vol", type=float, default=0.8,
                        help="Click volume 0.0-1.0 (default: 0.8)")
    parser.add_argument("--output", default=None,
                        help="Output filename (default: <input>_countin.mp3)")
    parser.add_argument("--trim-silence", action="store_true", default=None,
                        help="Auto-trim leading silence from input")
    parser.add_argument("--no-trim", action="store_true",
                        help="Don't trim leading silence")
    parser.add_argument("--analyze-tuning", action="store_true",
                        help="Analyze tuning offset from A=440 and exit")
    parser.add_argument("--sr", type=int, default=44100,
                        help="Sample rate (default: 44100)")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: File not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    sr = args.sr

    # ---- Tuning analysis mode ----
    if args.analyze_tuning:
        analyze_tuning(args.input, sr=sr)
        return

    # ---- Require lead-in for count-in mode ----
    if not args.lead_in:
        print("Error: --lead-in is required (unless using --analyze-tuning)", file=sys.stderr)
        sys.exit(1)

    # ---- BPM ----
    if args.bpm:
        bpm = args.bpm
        print(f"Using BPM: {bpm}")
    else:
        print("Auto-detecting BPM...")
        bpm = detect_bpm(args.input, sr=sr)
        print(f"Detected BPM: {bpm}")

    # ---- Parse lead-in ----
    click_times = parse_lead_in(args.lead_in, bpm)
    beat_dur = 60.0 / bpm
    print(f"Lead-in: {args.lead_in}")
    print(f"Click times: {[f'{t:.3f}s' for t in click_times]}")

    # ---- Build count-in ----
    count_in = build_count_in(
        click_times, args.music_enters, bpm, sr,
        args.click_freq, args.click_vol,
    )
    print(f"Count-in duration: {len(count_in)/sr:.3f}s")

    # ---- Load original ----
    original = load_audio_as_mono(args.input, sr=sr)
    print(f"Original duration: {len(original)/sr:.2f}s")

    # ---- Trim silence ----
    trim = args.trim_silence
    if args.no_trim:
        trim = False
    elif trim is None:
        # Auto-detect: trim if there's > 0.1s of silence
        music_start = find_music_start(args.input, sr=sr)
        trim = music_start > 0.1
        if trim:
            print(f"Auto-detected {music_start:.3f}s of leading silence — trimming")

    if trim:
        music_start = find_music_start(args.input, sr=sr)
        trim_sample = int(music_start * sr)
        original = original[trim_sample:]
        print(f"Trimmed to: {len(original)/sr:.2f}s")

    # ---- Combine ----
    combined = np.concatenate([count_in, original])
    print(f"Final duration: {len(combined)/sr:.2f}s")

    # ---- Export ----
    if args.output:
        output_path = args.output
    else:
        base, _ = os.path.splitext(args.input)
        output_path = f"{base}_countin.mp3"

    export_mp3(combined, sr, output_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
