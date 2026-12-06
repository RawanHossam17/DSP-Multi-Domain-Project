"""Interactive classroom GUI for the six-part DSP project."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from scipy.io import wavfile
from scipy.signal import freqz, iirnotch, lfilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.image_filtering import convert_to_grayscale, load_image, process_image
from src.student6_image_denoising import (
    compare_restoration_methods,
    evaluate_notch_radii,
    process_image_noise_removal,
)


st.set_page_config(
    page_title="DSP Lab | Multi-Domain Project",
    page_icon="〰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Project overview",
    "01 · Signal & DTFT",
    "02 · Convolution & systems",
    "03 · Audio analysis",
    "04 · Audio filtering",
    "05 · Image filtering",
    "06 · Image denoising",
]


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
        :root { --ink:#e8f1f4; --muted:#93a7b0; --panel:#101d25; --line:#233841;
                --cyan:#50e3dc; --lime:#c7f36b; --violet:#b9a5ff; }
        html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
        .stApp { background: radial-gradient(ellipse at 70% -5%, #17434a 0, transparent 34%), #071117; color:var(--ink); }
        [data-testid="stHeader"] { background:transparent; }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1920,#091319); border-right:1px solid #1d343b; }
        [data-testid="stSidebar"] * { color:var(--ink); }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:10px; }
        .block-container { padding-top:2.2rem; padding-bottom:3rem; max-width:1500px; }
        h1,h2,h3 { letter-spacing:-.035em; }
        h1 { font-weight:800; }
        .eyebrow { font-family:'DM Mono',monospace; color:var(--cyan); font-size:.76rem; letter-spacing:.17em; text-transform:uppercase; }
        .hero { padding:30px 34px; border-radius:24px; border:1px solid #234149;
          background:linear-gradient(120deg,rgba(16,38,44,.98),rgba(14,27,35,.92));
          box-shadow:0 20px 70px rgba(0,0,0,.22); position:relative; overflow:hidden; }
        .hero:after { content:'FFT  →  FILTER  →  INVERSE FFT'; position:absolute; right:28px; bottom:25px;
          color:rgba(80,227,220,.55); font:500 .7rem 'DM Mono',monospace; letter-spacing:.1em; }
        .hero h1 { font-size:clamp(2.1rem,4vw,3.35rem); margin:.2rem 0 .55rem; }
        .hero p { color:#a8bac1; max-width:760px; font-size:1.02rem; line-height:1.7; margin:0; }
        .chip { display:inline-block; border:1px solid #31565c; color:#b9eeeb; padding:5px 10px;
          border-radius:999px; font:500 .7rem 'DM Mono',monospace; margin:0 5px 8px 0; }
        .section-kicker { color:var(--lime); font:500 .75rem 'DM Mono',monospace; letter-spacing:.12em; text-transform:uppercase; }
        .concept { border-left:3px solid var(--cyan); background:#0d1c23; padding:14px 17px; border-radius:0 12px 12px 0;
          color:#bfd0d5; line-height:1.65; margin:.5rem 0 1rem; }
        .concept strong { color:#e9f6f4; }
        .student-card { border:1px solid #233a42; background:linear-gradient(145deg,#10212a,#0b171d);
          border-radius:17px; padding:20px 21px; min-height:158px; }
        .student-card .num { color:var(--cyan); font:500 .75rem 'DM Mono',monospace; }
        .student-card h3 { margin:.55rem 0 .35rem; font-size:1.04rem; }
        .student-card p { color:#9aadb5; font-size:.88rem; line-height:1.55; margin:0; }
        div[data-testid="stMetric"] { border:1px solid #213840; background:#0d1a21; padding:14px 16px; border-radius:15px; }
        div[data-testid="stMetricLabel"] { color:#9db1b9; }
        div[data-testid="stMetricValue"] { color:#e7f7f5; }
        .stButton>button, .stDownloadButton>button { border-radius:11px; border:1px solid #53d9d2;
          background:linear-gradient(110deg,#42c9c4,#b9e96b); color:#071719; font-weight:800; }
        .stButton>button:hover, .stDownloadButton>button:hover { border-color:#d4fb8b; color:#071719; }
        [data-testid="stExpander"] { border:1px solid #233a42; border-radius:14px; background:#0c191f; }
        [data-testid="stFileUploader"] { border:1px dashed #35545c; border-radius:13px; }
        .small-note { color:#8399a2; font-size:.82rem; }
        hr { border-color:#1f353c; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def base_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=18, r=18, t=45, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, sans-serif", color="#d9e7eb", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(133,164,173,.13)", zerolinecolor="#39525a")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(133,164,173,.13)", zerolinecolor="#39525a")
    return fig


def line_figure(series: list[tuple[str, np.ndarray, np.ndarray, str]], title: str, x_title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    for name, x, y, color in series:
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=2)))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title)
    return base_figure(fig)


def image_figure(images: list[tuple[str, np.ndarray]], height: int = 330) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=len(images), subplot_titles=[name for name, _ in images],
                        horizontal_spacing=0.045)
    for col, (_, image) in enumerate(images, start=1):
        fig.add_trace(go.Heatmap(z=np.asarray(image), colorscale="gray", showscale=False), row=1, col=col)
        fig.update_xaxes(showticklabels=False, visible=False, row=1, col=col)
        fig.update_yaxes(showticklabels=False, visible=False, autorange="reversed", row=1, col=col)
    fig.update_layout(height=height, margin=dict(l=6, r=6, t=42, b=5),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#d9e7eb", family="Manrope,sans-serif"))
    return fig


def section_header(number: str, title: str, summary: str, tags: list[str]) -> None:
    st.markdown(f'<div class="eyebrow">DSP LAB / STUDENT {number}</div><h1>{title}</h1>', unsafe_allow_html=True)
    st.markdown(f'<div class="concept">{summary}</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<span class="chip">{tag}</span>' for tag in tags), unsafe_allow_html=True)


def build_demo_audio(fs: int = 8000, seconds: float = 2.5) -> np.ndarray:
    t = np.arange(int(fs * seconds)) / fs
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 1.1 * t) ** 2
    return (0.42 * envelope * (np.sin(2 * np.pi * 220 * t) + 0.35 * np.sin(2 * np.pi * 440 * t))).astype(np.float64)


def read_audio(upload) -> tuple[int, np.ndarray]:
    if upload is None:
        return 8000, build_demo_audio()
    fs, audio = wavfile.read(io.BytesIO(upload.getvalue()))
    if audio.ndim == 2:
        audio = audio.astype(np.float64).mean(axis=1)
    elif np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        audio = audio.astype(np.float64) / max(abs(info.min), info.max)
    else:
        audio = audio.astype(np.float64)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
    return int(fs), np.asarray(audio, dtype=np.float64)


def audio_bytes(fs: int, audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    wavfile.write(buffer, fs, np.asarray(audio, dtype=np.float32))
    return buffer.getvalue()


def get_gray_image(upload) -> np.ndarray:
    if upload is None:
        color = load_image(ROOT / "data" / "cameraman.tif")
    else:
        color = np.asarray(Image.open(upload).convert("RGB"))[:, :, ::-1].copy()
    return convert_to_grayscale(color)


def page_overview() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Interactive demonstration · six student modules</div>
          <h1>Signals become stories.</h1>
          <p>Explore how signals are generated, analyzed, filtered, and evaluated across mathematics, audio, and images. Change a parameter and see its effect immediately.</p>
          <div style="margin-top:18px"><span class="chip">TIME DOMAIN</span><span class="chip">FREQUENCY DOMAIN</span><span class="chip">RESTORATION</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    cards = [
        ("01", "Mathematical signal & DTFT", "Build a two-tone signal with noise and calculate its spectrum from the DTFT definition."),
        ("02", "Convolution & systems", "Compare time and frequency convolution, then explore a recursive difference equation."),
        ("03", "Audio analysis", "Add a 50/60 Hz hum and locate it in the audio spectrum."),
        ("04", "Audio filtering", "Design a second-order notch filter and compare the signal before and after."),
        ("05", "2D Fourier & image filters", "See how circular low-pass and high-pass masks change an image."),
        ("06", "Image denoising & evaluation", "Remove periodic image noise and judge the result with MSE and PSNR."),
    ]
    cols = st.columns(3)
    for index, (number, title, description) in enumerate(cards):
        with cols[index % 3]:
            st.markdown(f'<div class="student-card"><div class="num">MODULE {number}</div><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)
        if index in (2,):
            st.write("")
    st.write("")
    a, b, c = st.columns(3)
    a.metric("Domains", "03", "signals · audio · images")
    b.metric("Project parts", "06", "one guided workspace")
    c.metric("Core workflow", "Analyze → filter", "measure the result")
    st.info("Choose a module from the left. Upload a WAV or image in the sidebar; otherwise the app uses a built-in image and generated demo audio.", icon="↖️")


def page_student1() -> None:
    section_header("1", "Mathematical signal & DTFT", "Two sinusoids make the clean signal; Gaussian noise makes the spectrum more realistic. The DTFT below is computed directly from its defining summation.", ["x[n] = Σ sinusoids + noise", "manual DTFT", "magnitude + phase"])
    left, right = st.columns([1, 2])
    with left:
        samples = st.slider("Number of samples", 32, 128, 64, 8)
        sigma = st.slider("Noise standard deviation", 0.0, 0.8, 0.2, 0.05)
        omega1 = st.select_slider("Tone 1 frequency", options=[np.pi/8, np.pi/6, np.pi/4, np.pi/3], value=np.pi/4, format_func=lambda v: f"{v/np.pi:.3g}π")
        omega2 = st.select_slider("Tone 2 frequency", options=[np.pi/4, np.pi/3, np.pi/2, 2*np.pi/3], value=np.pi/2, format_func=lambda v: f"{v/np.pi:.3g}π")
        seed = st.number_input("Noise seed", min_value=0, max_value=9999, value=7)
    n = np.arange(samples)
    clean = np.sin(omega1 * n) + 0.5 * np.sin(omega2 * n)
    noisy = clean + np.random.default_rng(seed).normal(0, sigma, samples)
    frequencies = np.linspace(-np.pi, np.pi, 513)
    spectrum = np.zeros(frequencies.size, dtype=np.complex128)
    for index, omega in enumerate(frequencies):
        spectrum[index] = sum(noisy[k] * np.exp(-1j * omega * k) for k in range(samples))
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    phase[magnitude < 1e-10 * max(float(magnitude.max()), 1.0)] = np.nan
    with right:
        fig = line_figure([
            ("Clean", n, clean, "#50e3dc"),
            ("Noisy", n, noisy, "#c7f36b"),
        ], "Signal in the time domain", "Sample index n", "Amplitude")
        fig.update_traces(selector=dict(name="Clean"), line=dict(width=2, dash="dot"))
        st.plotly_chart(fig, use_container_width=True)
    l, r = st.columns(2)
    with l:
        st.plotly_chart(line_figure([("|X(eʲω)|", frequencies, magnitude, "#50e3dc")], "Manual DTFT magnitude", "Angular frequency ω (rad/sample)", "Magnitude"), use_container_width=True)
    with r:
        st.plotly_chart(line_figure([("∠X(eʲω)", frequencies, phase, "#b9a5ff")], "DTFT phase", "Angular frequency ω (rad/sample)", "Phase (radians)"), use_container_width=True)
    with st.expander("Presenter notes · what to explain"):
        st.markdown("The DTFT evaluates the signal at a continuous range of angular frequencies. Each sample contributes a rotating complex phasor; summing them reveals which frequencies are present. Peaks in the magnitude plot correspond to the two sinusoidal components. The phase plot shows their relative angle.")


def page_student2() -> None:
    section_header("2", "Convolution & difference equations", "A moving average smooths rapid variation. Linear convolution in time must match frequency-domain multiplication when both signals are zero-padded to N = Lx + Lh − 1.", ["linear convolution", "zero-padding", "recursive system"])
    m = st.slider("Moving-average length M", 2, 15, 5)
    a = st.slider("Feedback coefficient a", 0.0, 0.98, 0.8, 0.01)
    samples = 64
    n = np.arange(samples)
    clean = np.sin(np.pi * n / 4) + 0.5 * np.sin(np.pi * n / 2)
    noisy = clean + np.random.default_rng(7).normal(0, 0.2, samples)
    h = np.ones(m) / m
    moving_average = np.convolve(noisy, h, mode="same")
    time_conv = np.convolve(noisy, h, mode="full")
    fft_length = len(noisy) + len(h) - 1
    frequency_conv = np.fft.ifft(np.fft.fft(noisy, n=fft_length) * np.fft.fft(h, n=fft_length)).real
    recursive = np.zeros_like(noisy)
    for i in range(len(noisy)):
        recursive[i] = noisy[i] + (a * recursive[i - 1] if i else 0)
    impulse = np.zeros(30)
    impulse[0] = 1
    impulse_response = np.zeros_like(impulse)
    for i in range(len(impulse)):
        impulse_response[i] = impulse[i] + (a * impulse_response[i - 1] if i else 0)
    c1, c2 = st.columns(2)
    with c1:
        fig = line_figure([("Noisy input", n, noisy, "#8ca3ad"), ("Clean", n, clean, "#b9a5ff"), ("Moving average", n, moving_average, "#50e3dc")], "Moving average filter", "Sample n", "Amplitude")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        idx = np.arange(len(time_conv))
        fig = line_figure([("Time convolution", idx, time_conv, "#50e3dc"), ("FFT multiplication", idx, frequency_conv, "#c7f36b")], "Convolution theorem check", "Sample n", "Amplitude")
        st.plotly_chart(fig, use_container_width=True)
    st.metric("Maximum difference between both methods", f"{np.max(np.abs(time_conv-frequency_conv)):.2e}", "should be near numerical precision")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(line_figure([("Input", n, noisy, "#8ca3ad"), (f"y[n] = x[n] + {a:.2f}y[n−1]", n, recursive, "#c7f36b")], "First-order recursive system", "Sample n", "Amplitude"), use_container_width=True)
    with c4:
        st.plotly_chart(line_figure([("Impulse response", np.arange(30), impulse_response, "#b9a5ff")], "System response to an impulse", "Sample n", "h[n]"), use_container_width=True)
    with st.expander("Presenter notes · what to explain"):
        st.markdown("Convolution combines an input with a system's impulse response. The moving average spreads each sample over M positions. An FFT naturally computes circular convolution, so padding to Lx + Lh − 1 prevents wraparound and gives linear convolution. The feedback equation reuses the previous output; here |a| < 1, so its impulse response decays.")


def page_student3(audio_upload) -> None:
    section_header("3", "Audio analysis", "Add a known sinusoidal hum to audio, inspect the waveform and spectrum, and identify the interference frequency by comparing the clean and noisy spectra.", ["WAV input", "50 / 60 Hz hum", "frequency analysis"])
    fs, audio = read_audio(audio_upload)
    if not audio.size:
        st.error("The selected audio file is empty.")
        return
    max_hz = max(1, min(60, fs // 2 - 1))
    default_hz = min(50, max_hz)
    c1, c2, c3 = st.columns(3)
    with c1:
        f0 = st.selectbox("Interference frequency", sorted(set([min(50, max_hz), min(60, max_hz)])))
    with c2:
        amplitude = st.slider("Hum amplitude", 0.01, 0.5, 0.18, 0.01)
    with c3:
        st.metric("Sample rate", f"{fs:,} Hz", f"{len(audio)/fs:.2f} seconds")
    t = np.arange(len(audio)) / fs
    noisy = audio + amplitude * np.sin(2 * np.pi * f0 * t)
    frequencies = np.fft.rfftfreq(len(audio), 1 / fs)
    clean_mag = np.abs(np.fft.rfft(audio)) / len(audio)
    noisy_mag = np.abs(np.fft.rfft(noisy)) / len(noisy)
    positive = frequencies <= min(1000, fs / 2)
    added = np.maximum(noisy_mag - clean_mag, 0)
    detected = float(frequencies[np.argmax(added)])
    m1, m2, m3 = st.columns(3)
    m1.metric("Injected frequency", f"{f0} Hz")
    m2.metric("Detected spectral peak", f"{detected:.1f} Hz")
    m3.metric("Input", "Demo audio" if audio_upload is None else audio_upload.name)
    l, r = st.columns(2)
    with l:
        visible = min(len(audio), max(2, int(fs * 0.12)))
        st.plotly_chart(line_figure([("Clean", t[:visible], audio[:visible], "#50e3dc"), ("With hum", t[:visible], noisy[:visible], "#c7f36b")], "Waveform · first 0.12 seconds", "Time (s)", "Normalized amplitude"), use_container_width=True)
    with r:
        st.plotly_chart(line_figure([("Clean", frequencies[positive], clean_mag[positive], "#50e3dc"), ("With hum", frequencies[positive], noisy_mag[positive], "#c7f36b")], "Magnitude spectrum", "Frequency (Hz)", "Magnitude"), use_container_width=True)
    st.plotly_chart(line_figure([("Injected sinusoid", t[:min(len(t), 1500)], (noisy-audio)[:min(len(t), 1500)], "#b9a5ff")], "The added periodic interference", "Time (s)", "Amplitude"), use_container_width=True)
    ac, bc = st.columns(2)
    ac.audio(audio_bytes(fs, audio), format="audio/wav")
    bc.audio(audio_bytes(fs, noisy), format="audio/wav")
    with st.expander("Presenter notes · what to explain"):
        st.markdown("Sampling frequency tells us how many samples represent one second. The Nyquist limit is half the sample rate, so frequencies above it cannot be represented correctly. A steady sinusoid appears as a narrow peak in the frequency spectrum. Upload your own WAV in the sidebar or use the generated demonstration signal.")


def page_student4(audio_upload) -> None:
    section_header("4", "Audio filtering", "A second-order IIR notch filter places a deep attenuation at the hum frequency while keeping nearby audio components. Compare the filtered spectrum and listen to the output.", ["2nd-order IIR", "notch coefficients", "stability + listening"])
    fs, audio = read_audio(audio_upload)
    if not audio.size:
        st.error("The selected audio file is empty.")
        return
    max_hz = max(1, min(60, fs // 2 - 1))
    c1, c2 = st.columns(2)
    with c1:
        f0 = st.number_input("Notch frequency (Hz)", min_value=1, max_value=max_hz, value=min(50, max_hz))
    with c2:
        q = st.slider("Quality factor Q", 5.0, 60.0, 25.0, 1.0, help="Higher Q gives a narrower notch.")
    b, a = iirnotch(float(f0), float(q), fs)
    noisy = audio + 0.18 * np.sin(2 * np.pi * float(f0) * np.arange(len(audio)) / fs)
    filtered = lfilter(b, a, noisy)
    freq, response = freqz(b, a, worN=8192, fs=fs)
    zeros, poles = np.roots(b), np.roots(a)
    st.code(f"b = [{b[0]:.5f}, {b[1]:.5f}, {b[2]:.5f}]\na = [{a[0]:.5f}, {a[1]:.5f}, {a[2]:.5f}]\nStable: {bool(np.all(np.abs(poles) < 1))}", language="text")
    before_snr = 10 * np.log10(np.sum(audio**2) / max(np.sum((noisy - audio)**2), 1e-15))
    after_snr = 10 * np.log10(np.sum(audio**2) / max(np.sum((filtered - audio)**2), 1e-15))
    reduction = 20 * np.log10(max(np.sqrt(np.mean((noisy-audio)**2)), 1e-12) / max(np.sqrt(np.mean((filtered-audio)**2)), 1e-12))
    m1, m2, m3 = st.columns(3)
    m1.metric("SNR before", f"{before_snr:.1f} dB")
    m2.metric("SNR after", f"{after_snr:.1f} dB", f"{after_snr-before_snr:+.1f} dB")
    m3.metric("Pole stability", "Stable" if np.all(np.abs(poles) < 1) else "Unstable", f"largest |pole| = {np.max(np.abs(poles)):.4f}")
    l, r = st.columns(2)
    with l:
        response_fig = line_figure([("Notch response", freq, 20*np.log10(np.abs(response)+1e-10), "#50e3dc")], "Notch filter frequency response", "Frequency (Hz)", "Gain (dB)")
        response_fig.add_vline(x=float(f0), line_dash="dot", line_color="#c7f36b", annotation_text=f"{f0} Hz")
        response_fig.update_xaxes(range=[max(0, float(f0)-100), min(fs/2, float(f0)+100)])
        st.plotly_chart(response_fig, use_container_width=True)
    with r:
        bins = np.fft.rfftfreq(len(audio), 1/fs)
        show = bins <= min(1000, fs/2)
        st.plotly_chart(line_figure([
            ("Original", bins[show], np.abs(np.fft.rfft(audio))[show]/len(audio), "#b9a5ff"),
            ("Noisy", bins[show], np.abs(np.fft.rfft(noisy))[show]/len(audio), "#c7f36b"),
            ("Filtered", bins[show], np.abs(np.fft.rfft(filtered))[show]/len(audio), "#50e3dc"),
        ], "Spectrum before and after filtering", "Frequency (Hz)", "Magnitude"), use_container_width=True)
    st.plotly_chart(line_figure([("Noisy", np.arange(min(len(audio), fs//8))/fs, noisy[:min(len(audio), fs//8)], "#c7f36b"), ("Filtered", np.arange(min(len(audio), fs//8))/fs, filtered[:min(len(audio), fs//8)], "#50e3dc")], "Short time-domain comparison", "Time (s)", "Amplitude"), use_container_width=True)
    ac, bc = st.columns(2)
    ac.audio(audio_bytes(fs, noisy), format="audio/wav")
    bc.audio(audio_bytes(fs, filtered), format="audio/wav")
    st.download_button("Download filtered WAV", audio_bytes(fs, filtered), file_name="dsp_notch_filtered.wav", mime="audio/wav")
    with st.expander("Presenter notes · what to explain"):
        st.markdown("A notch filter has a pair of zeros at the target frequency. Its poles sit nearby inside the unit circle and control notch width. The coefficient output and pole check make the filter structure visible. Q controls the trade-off: a high Q removes a narrower band and preserves more neighboring frequencies.")


def page_student5(image_upload) -> None:
    section_header("5", "2D Fourier & image filtering", "An image also contains spatial frequencies. The shifted 2D Fourier transform puts low frequencies in the center; circular masks select which frequencies return to the image.", ["fft2 + fftshift", "ideal circular masks", "low-pass / high-pass"])
    image = get_gray_image(image_upload)
    cutoff = st.slider("Circular cutoff radius", 5, max(10, min(image.shape)//2), min(30, max(5, min(image.shape)//2)), 1)
    results = process_image(image, cutoff=cutoff)
    low_mask, high_mask = results["low_pass_mask"], results["high_pass_mask"]
    st.plotly_chart(image_figure([
        ("Original grayscale", image),
        ("Log magnitude spectrum", results["magnitude_spectrum"]),
        ("Low-pass mask", low_mask * 255),
        ("High-pass mask", high_mask * 255),
    ], height=340), use_container_width=True)
    st.plotly_chart(image_figure([
        ("Original", image),
        (f"Low-pass · cutoff {cutoff}", results["low_pass_image"]),
        ("High-pass detail", results["high_pass_display"]),
    ], height=350), use_container_width=True)
    with st.expander("Presenter notes · what to explain"):
        st.markdown("The center of the shifted spectrum contains slow spatial changes, such as broad illumination. Farther points represent finer edges and details. A low-pass filter keeps the central disc, smoothing the image. A high-pass filter removes that disc, leaving edge and fine-detail information.")


def page_student6(image_upload) -> None:
    section_header("6", "Image denoising & evaluation", "A sinusoidal pattern is spread across the image but concentrated at two symmetric points in its spectrum. A notch mask removes those peaks, then MSE and PSNR score the restoration.", ["periodic noise", "symmetric notch mask", "MSE + PSNR"])
    image = get_gray_image(image_upload)
    rows, cols = image.shape
    controls = st.columns(4)
    with controls[0]:
        amplitude = st.slider("Noise amplitude", 5, 80, 30, 1)
    with controls[1]:
        fx = st.number_input("Horizontal cycles", 1, max(2, cols//2 - 1), min(45, max(1, cols//2 - 1)))
    with controls[2]:
        fy = st.number_input("Vertical cycles", 1, max(2, rows//2 - 1), min(30, max(1, rows//2 - 1)))
    with controls[3]:
        radius = st.slider("Notch radius", 1, 15, 5)
    result = process_image_noise_removal(image, amplitude=float(amplitude), noise_fx=int(fx), noise_fy=int(fy), notch_radius=float(radius))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Noisy MSE", f"{result['mse_noisy']:.2f}")
    m2.metric("Restored MSE", f"{result['mse_restored']:.2f}", f"{result['mse_noisy']-result['mse_restored']:.2f} lower")
    m3.metric("Noisy PSNR", f"{result['psnr_noisy']:.2f} dB")
    m4.metric("Restored PSNR", f"{result['psnr_restored']:.2f} dB", f"{result['psnr_restored']-result['psnr_noisy']:+.2f} dB")
    st.plotly_chart(image_figure([
        ("Original", result["original_image"]),
        ("Added sinusoid", result["noise_pattern"]),
        ("Noisy image", result["noisy_image"]),
        ("Restored", result["restored_image"]),
    ], height=340), use_container_width=True)
    st.plotly_chart(image_figure([
        ("Noisy spectrum", result["noisy_spectrum"]),
        ("Notch mask", result["notch_mask"] * 255),
        ("After notch", result["filtered_spectrum"]),
    ], height=330), use_container_width=True)
    methods = compare_restoration_methods(image, result["noisy_image"], result["restored_image"], noise_fx=int(fx), noise_fy=int(fy), notch_radius=float(radius))
    with st.expander("Compare against low-pass filtering"):
        rows_table = [{"Method": name, "MSE": f"{data['mse']:.2f}", "PSNR (dB)": f"{data['psnr']:.2f}"} for name, data in methods.items()]
        st.dataframe(rows_table, use_container_width=True, hide_index=True)
        st.caption("The notch targets only the noise peaks. A low-pass filter also discards genuine image edges and details.")
    with st.expander("Explore the notch radius trade-off"):
        sweep = evaluate_notch_radii(image, result["noisy_image"], int(fx), int(fy))
        points = sweep["measurements"]
        chart = go.Figure(go.Scatter(x=[p["radius"] for p in points], y=[p["psnr"] for p in points], mode="lines+markers", line=dict(color="#50e3dc")))
        chart.add_vline(x=sweep["best_radius"], line_dash="dot", line_color="#c7f36b", annotation_text=f"best radius: {sweep['best_radius']}")
        chart.update_layout(title="Restoration quality vs. notch radius", xaxis_title="Notch radius", yaxis_title="PSNR (dB)")
        st.plotly_chart(base_figure(chart, 300), use_container_width=True)
    with st.expander("Presenter notes · what to explain"):
        st.markdown("The periodic noise creates two symmetric peaks at (+fx, +fy) and (−fx, −fy) around the shifted spectrum center. The notch mask blocks small discs at those locations. MSE measures average squared pixel error; PSNR expresses the same error on a decibel scale, so lower MSE and higher PSNR indicate a closer restoration. A larger notch can remove real image detail too.")


def main() -> None:
    inject_theme()
    with st.sidebar:
        st.markdown('<div class="eyebrow">MULTI-DOMAIN DSP</div>', unsafe_allow_html=True)
        st.title("DSP Lab")
        st.caption("A guided project workspace")
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.markdown("---")
        st.markdown('<div class="section-kicker">Demo inputs</div>', unsafe_allow_html=True)
        audio_upload = st.file_uploader("Audio file · WAV", type=["wav"], key="project_audio")
        image_upload = st.file_uploader("Image file", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"], key="project_image")
        st.markdown("---")
        st.markdown('<span class="small-note">Built for live explanation<br>and hands-on DSP demos.</span>', unsafe_allow_html=True)
    if page == PAGES[0]:
        page_overview()
    elif page == PAGES[1]:
        page_student1()
    elif page == PAGES[2]:
        page_student2()
    elif page == PAGES[3]:
        page_student3(audio_upload)
    elif page == PAGES[4]:
        page_student4(audio_upload)
    elif page == PAGES[5]:
        page_student5(image_upload)
    else:
        page_student6(image_upload)
    st.markdown("---")
    st.markdown('<div class="small-note">DSP LAB · Multi-Domain Signal Processing · Interactive classroom edition</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
