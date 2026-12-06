# DSP Lab · Multi-Domain Signal Processing

An interactive classroom GUI for the six parts of the DSP project: mathematical signals and DTFT, convolution and systems, audio analysis, audio notch filtering, 2D image filtering, and image denoising.

## Run the GUI

Use Python 3.10 or newer. From the project root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

The app opens in your browser. Select a student module from the sidebar. Upload a WAV file or image there to use the same input across the related audio or image modules. Without uploads, the app uses generated demonstration audio and `data/cameraman.tif`.

## What each module demonstrates

1. **Signal & DTFT:** two sinusoidal components, Gaussian noise, and a direct DTFT summation.
2. **Convolution & systems:** moving-average filtering, linear-convolution equivalence, and a first-order difference equation.
3. **Audio analysis:** injected 50/60 Hz interference and frequency-domain identification.
4. **Audio filtering:** second-order IIR notch design, pole stability, spectrum comparison, playback, and WAV export.
5. **Image filtering:** 2D Fourier spectrum with ideal circular low-pass and high-pass filters.
6. **Image denoising:** periodic noise, a symmetric notch mask, inverse FFT restoration, MSE/PSNR, and radius comparison.

The existing notebooks and standalone scripts remain available in `notebooks/` and `src/` as the project reference implementations.
