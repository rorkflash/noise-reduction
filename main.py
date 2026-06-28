import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, lfilter, iirpeak


# -----------------------------
# Basic helpers
# -----------------------------

def normalize(x, peak=0.95):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.max(np.abs(x)) + 1e-12) * peak


def bandpass(x, fs, low_hz, high_hz, order=4):
    nyq = fs / 2
    sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)


def delay_signal(x, delay_samples):
    if delay_samples <= 0:
        return x
    return np.concatenate([np.zeros(delay_samples), x[:-delay_samples]])


# -----------------------------
# Synthetic heartbeat generator
# -----------------------------

def gaussian_pulse(t, center, width):
    return np.exp(-0.5 * ((t - center) / width) ** 2)


def generate_heartbeat(fs, duration, bpm=72):
    """
    Generates synthetic lub-dub heart sounds.
    Not medically accurate, but useful for DSP testing.
    """
    t = np.arange(int(fs * duration)) / fs
    heart = np.zeros_like(t)

    beat_period = 60.0 / bpm

    for beat_start in np.arange(0.2, duration, beat_period):
        # S1 - "lub"
        s1_center = beat_start
        s1 = gaussian_pulse(t, s1_center, 0.035)
        s1 *= np.sin(2 * np.pi * 55 * t) + 0.4 * np.sin(2 * np.pi * 90 * t)

        # S2 - "dub"
        s2_center = beat_start + 0.28
        s2 = gaussian_pulse(t, s2_center, 0.025)
        s2 *= np.sin(2 * np.pi * 75 * t) + 0.3 * np.sin(2 * np.pi * 130 * t)

        heart += s1 + 0.75 * s2

    # Keep in heart-sound band
    heart = bandpass(heart, fs, 20, 180)
    return normalize(heart, 0.8)


# -----------------------------
# Synthetic voice-like generator
# -----------------------------

def apply_formants(x, fs, formants):
    """
    Applies simple resonant filters to make harmonic source sound voice-like.
    """
    y = np.zeros_like(x)

    for freq, q, gain in formants:
        b, a = iirpeak(freq / (fs / 2), q)
        y += gain * lfilter(b, a, x)

    return normalize(y, 0.9)


def generate_voice_like(fs, duration, base_f0=130, seed=1):
    """
    Generates synthetic voice-like sound.
    This is not real speech, but behaves like voice/noise for testing.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * duration)
    t = np.arange(n) / fs

    # Pitch movement
    vibrato = 1.0 + 0.03 * np.sin(2 * np.pi * 4.5 * t)
    slow_pitch = 1.0 + 0.08 * np.sin(2 * np.pi * 0.35 * t + rng.random())
    f0 = base_f0 * vibrato * slow_pitch

    phase = 2 * np.pi * np.cumsum(f0) / fs

    # Harmonic excitation
    source = np.zeros(n)
    max_harmonic = int((fs / 2) // base_f0)

    for k in range(1, min(max_harmonic, 35)):
        source += (1.0 / k) * np.sin(k * phase + rng.random() * 2 * np.pi)

    # Speech-like amplitude envelope
    envelope = np.zeros(n)
    cursor = 0

    while cursor < n:
        syllable_len = int(rng.uniform(0.12, 0.35) * fs)
        pause_len = int(rng.uniform(0.03, 0.18) * fs)

        end = min(cursor + syllable_len, n)
        local_len = end - cursor

        if local_len > 0:
            attack = max(1, int(0.15 * local_len))
            release = max(1, int(0.25 * local_len))
            sustain = max(0, local_len - attack - release)

            env = np.concatenate([
                np.linspace(0, 1, attack),
                np.ones(sustain),
                np.linspace(1, 0, release),
            ])

            env = env[:local_len]
            envelope[cursor:end] = env * rng.uniform(0.5, 1.0)

        cursor = end + pause_len

    source *= envelope

    # Randomly choose formants to simulate vowel changes
    if base_f0 < 160:
        formants = [
            (500 + rng.uniform(-80, 80), 8, 1.0),
            (1400 + rng.uniform(-150, 150), 10, 0.7),
            (2500 + rng.uniform(-200, 200), 12, 0.35),
        ]
    else:
        formants = [
            (700 + rng.uniform(-100, 100), 8, 1.0),
            (1700 + rng.uniform(-180, 180), 10, 0.7),
            (2800 + rng.uniform(-250, 250), 12, 0.35),
        ]

    voice = apply_formants(source, fs, formants)

    # Add small breath/noise component
    breath = rng.normal(0, 0.02, n)
    breath = bandpass(breath, fs, 300, 3500)

    voice = voice + 0.1 * breath
    voice = bandpass(voice, fs, 80, 4000)

    return normalize(voice, 0.8)


# -----------------------------
# Adaptive cancellation
# -----------------------------

def nlms_noise_cancel(primary, reference, fs, filter_ms=32.0, mu=0.08, eps=1e-8):
    """
    primary   = heart mic: heart + leaked voices/noise
    reference = ambient mic: voices/noise
    """
    filter_len = int(fs * filter_ms / 1000.0)
    filter_len = max(filter_len, 8)

    weights = np.zeros(filter_len)
    cleaned = np.zeros_like(primary)

    padded_ref = np.concatenate([np.zeros(filter_len - 1), reference])

    for n in range(len(primary)):
        x = padded_ref[n:n + filter_len][::-1]

        estimated_noise = np.dot(weights, x)
        error = primary[n] - estimated_noise

        power = np.dot(x, x) + eps
        weights += (mu / power) * error * x

        cleaned[n] = error

    return cleaned


# -----------------------------
# Create synthetic stereo test
# -----------------------------

def create_synthetic_test():
    fs = 16000
    duration = 12.0

    heart = generate_heartbeat(fs, duration, bpm=72)

    # Two separate surrounding voice sources
    voice_1 = generate_voice_like(fs, duration, base_f0=125, seed=10)
    voice_2 = generate_voice_like(fs, duration, base_f0=220, seed=20)

    # Simulate two people speaking around the device
    voice_2 = delay_signal(voice_2, int(0.18 * fs))

    ambient_voices = 0.65 * voice_1 + 0.45 * voice_2
    ambient_voices = normalize(ambient_voices, 0.8)

    # Simulate how ambient voice leaks into the heart/chest mic:
    # delayed, quieter, low-passed/body-filtered
    leaked_noise = delay_signal(ambient_voices, int(0.012 * fs))
    leaked_noise = bandpass(leaked_noise, fs, 40, 1200)
    leaked_noise = 0.35 * leaked_noise

    # Small sensor noise
    rng = np.random.default_rng(123)
    sensor_noise = rng.normal(0, 0.015, len(heart))
    sensor_noise = bandpass(sensor_noise, fs, 20, 1000)

    # Left channel: chest mic
    chest_mic = heart + leaked_noise + sensor_noise
    chest_mic = normalize(chest_mic, 0.9)

    # Right channel: ambient mic
    ambient_mic = ambient_voices
    ambient_mic = normalize(ambient_mic, 0.9)

    stereo = np.stack([chest_mic, ambient_mic], axis=1)

    sf.write("synthetic_heart_clean_reference.wav", heart, fs)
    sf.write("synthetic_ambient_voices.wav", ambient_mic, fs)
    sf.write("synthetic_stereo_input.wav", stereo, fs)

    print("Generated:")
    print("synthetic_heart_clean_reference.wav")
    print("synthetic_ambient_voices.wav")
    print("synthetic_stereo_input.wav")

    return fs, heart, chest_mic, ambient_mic


def test_cleaning():
    fs, heart_reference, chest_mic, ambient_mic = create_synthetic_test()

    # Pre-filter both channels into heart-relevant range
    chest_filtered = bandpass(chest_mic, fs, 20, 600)
    ambient_filtered = bandpass(ambient_mic, fs, 20, 600)

    cleaned = nlms_noise_cancel(
        primary=chest_filtered,
        reference=ambient_filtered,
        fs=fs,
        filter_ms=32.0,
        mu=0.08,
    )

    cleaned = bandpass(cleaned, fs, 20, 600)
    cleaned = normalize(cleaned, 0.9)

    sf.write("synthetic_cleaned_output.wav", cleaned, fs)

    print("Generated:")
    print("synthetic_cleaned_output.wav")


if __name__ == "__main__":
    test_cleaning()
