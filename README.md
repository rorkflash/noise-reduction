# Heart Sound Noise Cancellation with Dual Microphones

A Python-based DSP project for reducing environmental noise from heart sound recordings using two microphones:

* **Chest / heart microphone**: captures heart sounds plus leaked environmental noise.
* **Ambient microphone**: captures surrounding voices and room noise.

The main algorithm uses **adaptive noise cancellation** with an **NLMS filter**. This is more effective than simple subtraction because environmental noise reaches both microphones with different delay, volume, and frequency shape.

## Project Goal

Clean noisy heart recordings when a medical or experimental listening device has two input channels:

```text
Left channel  = heart/chest mic: heart + leaked voices/noise
Right channel = ambient mic: surrounding voices/noise reference
```

The system learns how ambient noise leaks into the heart microphone and subtracts the estimated noise while trying to preserve the heart signal.

## Important Medical Note

This project is for **research, prototyping, and DSP experimentation**.

It is **not a validated medical diagnostic tool**. Always keep the original raw recording because noise reduction can accidentally remove weak murmurs or other clinically important sounds.

## Core Pipeline

```text
Raw stereo input
↓
DC offset removal
↓
Optional 50/60 Hz hum removal
↓
Heart-band filtering
↓
NLMS adaptive noise cancellation
↓
Safe normalization
↓
Cleaned heart output
```

## Recommended Output Files

```text
raw_stereo_recording.wav
cleaned_heart_output.wav
```

::: 
