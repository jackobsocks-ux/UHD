"""
UHD Facade API

Modules:
- ChannelManager: thread-safe channel usage guard (prevents TX/RX on same chan)
- IQSampler: IQ capture as numpy arrays
- GPIOController: UHD GPIO bank control
- SignalGenerator: TX from arrays or built-in tone/waveforms
- SpectrumAnalyzer: wideband sweep with stitched spectra (RBW/VBW), using IQ FFTs
- UHDDevice: master facade that exposes submodules under one object

Author: (you)
"""

from __future__ import annotations
import time
import threading
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Tuple, Dict, List

import numpy as np

try:
    from scipy.signal import get_window, gaussian, convolve
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

try:
    import uhd  # pyUHD bindings
except ImportError as e:
    raise ImportError(
        "Missing 'uhd' Python bindings. Install Ettus UHD and pyUHD."
    ) from e


# ---------------------------
# Channel/Concurrency manager
# ---------------------------

@dataclass
class _ChanState:
    lock: threading.RLock = field(default_factory=threading.RLock)
    op: Optional[str] = None  # None, 'rx', or 'tx'


class ChannelManager:
    """
    Prevents illegal simultaneous operations on the same channel.
    - Allows GPIO concurrent with anything.
    - Disallows TX and RX simultaneously on the same channel.
    - Allows simultaneous TX/RX on different channels.
    Usage:
        with chan_mgr.acquire_rx(0):
            ...
        with chan_mgr.acquire_tx(0):
            ...
    """
    def __init__(self):
        self._states: Dict[int, _ChanState] = {}
        self._global_lock = threading.Lock()

    def _get_state(self, chan: int) -> _ChanState:
        with self._global_lock:
            if chan not in self._states:
                self._states[chan] = _ChanState()
            return self._states[chan]

    @contextmanager
    def acquire_rx(self, chan: int, block: bool = True, timeout: Optional[float] = None):
        state = self._get_state(chan)
        acquired = state.lock.acquire(blocking=block, timeout=timeout) if block else state.lock.acquire(blocking=False)
        if not acquired:
            raise RuntimeError(f"Channel {chan} busy.")
        try:
            if state.op in ("tx",):
                raise RuntimeError(f"Cannot start RX on channel {chan} while TX is active.")
            state.op = "rx"
            yield
        finally:
            state.op = None
            state.lock.release()

    @contextmanager
    def acquire_tx(self, chan: int, block: bool = True, timeout: Optional[float] = None):
        state = self._get_state(chan)
        acquired = state.lock.acquire(blocking=block, timeout=timeout) if block else state.lock.acquire(blocking=False)
        if not acquired:
            raise RuntimeError(f"Channel {chan} busy.")
        try:
            if state.op in ("rx",):
                raise RuntimeError(f"Cannot start TX on channel {chan} while RX is active.")
            state.op = "tx"
            yield
        finally:
            state.op = None
            state.lock.release()


# -------------
# IQ Sampler
# -------------

class IQSampler:
    """
    Simple, blocking IQ sampler that returns numpy complex64 arrays.
    """
    def __init__(self, usrp: uhd.usrp.MultiUSRP, chan_mgr: ChannelManager):
        self.usrp = usrp
        self.chan_mgr = chan_mgr

    def sample(
        self,
        freq: float,
        rate: float,
        duration: float,
        gain: float = 0.0,
        channel: int = 0,
        antena: Optional[str] = None,
        bandwidth: Optional[float] = None,
        ref_time: Optional[uhd.types.TimeSpec] = None,
        start_timeout: float = 3.0,
    ) -> np.ndarray:
        """
        Capture IQ samples.
        Returns: np.ndarray of shape (N,), dtype complex64
        """
        with self.chan_mgr.acquire_rx(channel):
            self.usrp.set_rx_rate(rate, channel)
            self.usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(freq), channel)
            self.usrp.set_rx_gain(gain, channel)
            if antena:
                self.usrp.set_rx_antenna(antena, channel)
            if bandwidth:
                self.usrp.set_rx_bandwidth(bandwidth, channel)

            nsamps = int(math.ceil(duration * rate))
            # Setup streamer
            st_args = uhd.usrp.StreamArgs("fc32", "sc16")  # host type, wire type
            st_args.channels = [channel]
            rx_streamer = self.usrp.get_rx_stream(st_args)

            buff = np.zeros((rx_streamer.get_max_num_samps(),), dtype=np.complex64)
            md = uhd.types.RXMetadata()

            # Issue stream command
            stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
            stream_cmd.num_samps = nsamps
            stream_cmd.stream_now = (ref_time is None)
            if ref_time is not None:
                stream_cmd.time_spec = ref_time
            rx_streamer.issue_stream_cmd(stream_cmd)

            out = np.empty((nsamps,), dtype=np.complex64)
            got = 0
            t0 = time.time()
            while got < nsamps:
                n = rx_streamer.recv([buff], md, timeout=start_timeout)
                if md.error_code != uhd.types.RXMetadataErrorCode.none:
                    raise RuntimeError(f"RX error: {md.strerror()}")
                if n > 0:
                    take = min(n, nsamps - got)
                    out[got:got+take] = buff[:take]
                    got += take
                # rudimentary timeout for initial start
                if (time.time() - t0) > start_timeout and got == 0:
                    raise TimeoutError("RX start timed out.")
            return out


# -------------
# GPIO Control
# -------------

class GPIOController:
    """
    Thin wrapper around UHD GPIO banks.
    Banks are typically strings like "FP0", "FP1", "BANKA" depending on your device.
    """
    def __init__(self, usrp: uhd.usrp.MultiUSRP):
        self.usrp = usrp

    def set_direction(self, bank: str, mask: int, direction_out: bool = True):
        """Set GPIO direction bits in 'mask' to out/in."""
        dir_str = "OUT" if direction_out else "IN"
        self.usrp.set_gpio_attr(bank, "DDR", mask, mask)  # set bits in mask
        # Note: Some UHD variants use 'DDR' (1=output), others also expose helpers.

    def write(self, bank: str, value: int, mask: Optional[int] = None):
        """
        Write GPIO value; if mask given, only masked bits are written.
        """
        if mask is None:
            mask = 0xFFFFFFFF
        self.usrp.set_gpio_attr(bank, "OUT", value, mask)

    def read(self, bank: str) -> int:
        """Read GPIO bank (returns integer bitfield)."""
        return self.usrp.get_gpio_attr(bank, "READBACK")


# -----------------
# Signal Generator
# -----------------

class SignalGenerator:
    """
    Transmit IQ data or generated waveforms.
    """
    def __init__(self, usrp: uhd.usrp.MultiUSRP, chan_mgr: ChannelManager):
        self.usrp = usrp
        self.chan_mgr = chan_mgr

    def transmit(
        self,
        iq: np.ndarray,
        freq: float,
        rate: float,
        gain: float = 0.0,
        channel: int = 0,
        antena: Optional[str] = None,
        bandwidth: Optional[float] = None,
        repeat: bool = False,
        start_immediately: bool = True,
        start_time: Optional[uhd.types.TimeSpec] = None,
    ):
        """
        Transmit IQ samples (complex64 or complex128). Blocking until complete unless repeat=True.
        If repeat=True, loops the buffer until stop() is called via returned stopper.
        Returns a callable 'stopper' if repeat=True, else None.
        """
        iq = np.asarray(iq).astype(np.complex64, copy=False)

        with self.chan_mgr.acquire_tx(channel):
            self.usrp.set_tx_rate(rate, channel)
            self.usrp.set_tx_freq(uhd.libpyuhd.types.tune_request(freq), channel)
            self.usrp.set_tx_gain(gain, channel)
            if antena:
                self.usrp.set_tx_antenna(antena, channel)
            if bandwidth:
                self.usrp.set_tx_bandwidth(bandwidth, channel)

            st_args = uhd.usrp.StreamArgs("fc32", "sc16")
            st_args.channels = [channel]
            tx_streamer = self.usrp.get_tx_stream(st_args)

            md = uhd.types.TXMetadata()
            md.has_time_spec = (not start_immediately) and (start_time is not None)
            if md.has_time_spec:
                md.time_spec = start_time

            max_samps = tx_streamer.get_max_num_samps()
            stop_evt = threading.Event()

            def _send_once():
                sent = 0
                while sent < len(iq):
                    chunk = iq[sent:sent+max_samps]
                    n = tx_streamer.send([chunk], md)
                    if n <= 0:
                        raise RuntimeError("TX send failed or returned 0.")
                    md.has_time_spec = False  # only first packet can schedule time
                    sent += n
                # End-of-burst
                md.end_of_burst = True
                tx_streamer.send([], md)
                md.end_of_burst = False

            if not repeat:
                _send_once()
                return None

            # Repeating continuous TX in a background thread
            def _loop():
                while not stop_evt.is_set():
                    _send_once()

            th = threading.Thread(target=_loop, daemon=True)
            th.start()

            def stopper():
                stop_evt.set()
                th.join(timeout=2.0)
                # Send a final EOB in case hardware buffers are mid-chunk
                md.end_of_burst = True
                try:
                    tx_streamer.send([], md)
                except Exception:
                    pass

            return stopper

    @staticmethod
    def tone(f_tone: float, duration: float, rate: float, phase: float = 0.0, amp: float = 0.5) -> np.ndarray:
        """Generate a complex exponential tone."""
        n = int(round(duration * rate))
        t = np.arange(n) / rate
        return (amp * np.exp(1j * (2 * np.pi * f_tone * t + phase))).astype(np.complex64)

    @staticmethod
    def chirp(f0: float, f1: float, duration: float, rate: float, amp: float = 0.5) -> np.ndarray:
        """Generate a linear chirp (complex)."""
        n = int(round(duration * rate))
        t = np.arange(n) / rate
        k = (f1 - f0) / duration
        phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
        return (amp * np.exp(1j * phase)).astype(np.complex64)


# -------------------------
# Spectrum Analyzer (SA)
# -------------------------

class SpectrumAnalyzer:
    """
    Wideband sweep spectrum analyzer using IQ FFTs.
    - Stitches narrower sweeps to cover [start_freq, stop_freq].
    - RBW enforced by FFT length (ENBW aware).
    - VBW applied as power smoothing (Gaussian or EMA).
    """
    def __init__(self, usrp: uhd.usrp.MultiUSRP, chan_mgr: ChannelManager):
        self.usrp = usrp
        self.chan_mgr = chan_mgr

    @staticmethod
    def _hann_enbw() -> float:
        # Hann window ENBW ≈ 1.5 bins (exact: 1.5)
        return 1.5

    @staticmethod
    def _choose_fft_len(rate: float, rbw: float, max_len: int = 1<<20) -> int:
        """
        Pick an FFT length N so that RBW ≈ ENBW * Fs / N.
        For Hann: ENBW = 1.5 bins.
        """
        enbw = SpectrumAnalyzer._hann_enbw()
        n = int(math.ceil(enbw * rate / rbw))
        # round up to next power of two (bounded)
        n_pow2 = 1 << (n - 1).bit_length()
        return min(n_pow2, max_len)

    @staticmethod
    def _to_dbm(pwr_linear: np.ndarray, ref_impedance: float = 50.0) -> np.ndarray:
        # Convert complex power density to dBm assuming 50Ω; here pwr_linear is magnitude^2 (not calibrated to W).
        # In SDR, absolute dBm depends on calibration; many users prefer dBFS. We'll provide dBFS and leave dBm as-is if calibrated.
        with np.errstate(divide='ignore'):
            return 10.0 * np.log10(pwr_linear + 1e-20)

    @staticmethod
    def _vbw_smooth(power: np.ndarray, vbw_hz: Optional[float], rbw_hz: float) -> np.ndarray:
        """
        Apply VBW smoothing. If SciPy exists, use Gaussian smoothing with std ~ vbw/(2.355*rbw).
        Otherwise use simple EMA over frequency bins to approximate.
        """
        if vbw_hz is None or vbw_hz <= 0:
            return power

        vbw_bins = max(vbw_hz / rbw_hz, 1.0)
        if _HAVE_SCIPY:
            std_bins = vbw_bins / 2.355  # FWHM->sigma for Gaussian
            win_len = int(max(3, round(std_bins * 8))) | 1  # odd length
            g = gaussian(win_len, std_bins)
            g = g / g.sum()
            return convolve(power, g, mode='same')
        else:
            # fallback: two-pass EMA to mimic Gaussian-ish smoothing
            alpha = 1.0 / vbw_bins
            y = np.copy(power)
            # forward
            for i in range(1, len(y)):
                y[i] = alpha * y[i] + (1 - alpha) * y[i-1]
            # backward
            for i in range(len(y)-2, -1, -1):
                y[i] = alpha * y[i] + (1 - alpha) * y[i+1]
            return y

    def sweep(
        self,
        start_freq: float,
        stop_freq: float,
        rate: float,
        rbw: float,
        vbw: Optional[float] = None,
        gain: float = 0.0,
        channel: int = 0,
        antena: Optional[str] = None,
        bandwidth: Optional[float] = None,
        overlap: float = 0.2,
        dwell_time: Optional[float] = None,
        window: str = "hann",
        return_db: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform a stitched sweep.
        Args:
            start_freq, stop_freq: sweep band (Hz)
            rate: sample rate per step (Hz); defines instantaneous span
            rbw: resolution bandwidth target (Hz)
            vbw: video bandwidth smoothing (Hz, optional)
            overlap: fractional overlap between steps (0.. <1)
            dwell_time: optional min capture time per step; if None, use FFT length / rate
            window: FFT window, default 'hann'
        Returns:
            freqs (Hz), power (dB or linear depending on return_db)
        """
        if not (0.0 <= overlap < 1.0):
            raise ValueError("overlap must be in [0, 1).")

        N = self._choose_fft_len(rate, rbw)
        true_rbw = self._hann_enbw() * rate / N

        # determine per-step center frequencies
        step_hz = rate * (1.0 - overlap)
        if step_hz <= 0:
            raise ValueError("overlap too large for given rate.")
        span = stop_freq - start_freq
        n_steps = int(math.ceil(max(1.0, span / step_hz)))
        centers = np.linspace(start_freq + rate/2, stop_freq - rate/2, n_steps)

        if dwell_time is None:
            # capture enough for 1 FFT (possibly add averaging by capturing multiple windows)
            dwell_time = float(N) / rate

        # Precompute window
        if _HAVE_SCIPY:
            win = get_window(window, N, fftbins=True).astype(np.float32)
        else:
            # Built-in Hann fallback
            if window.lower() == "hann":
                n = np.arange(N, dtype=np.float32)
                win = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (N - 1.0)))
            else:
                raise RuntimeError("Only 'hann' window supported without SciPy installed.")

        # Storage for stitched result
        stitched_freqs: List[np.ndarray] = []
        stitched_pows: List[np.ndarray] = []

        with self.chan_mgr.acquire_rx(channel):
            self.usrp.set_rx_rate(rate, channel)
            self.usrp.set_rx_gain(gain, channel)
            if antena:
                self.usrp.set_rx_antenna(antena, channel)
            if bandwidth:
                self.usrp.set_rx_bandwidth(bandwidth, channel)

            st_args = uhd.usrp.StreamArgs("fc32", "sc16")
            st_args.channels = [channel]
            rx_streamer = self.usrp.get_rx_stream(st_args)
            buff = np.zeros((rx_streamer.get_max_num_samps(),), dtype=np.complex64)
            md = uhd.types.RXMetadata()

            for cf in centers:
                self.usrp.set_rx_freq(uhd.libpyuhd.types.tune_request(float(cf)), channel)
                # allow retune settle (device dependent)
                time.sleep(0.01)

                nsamps = int(max(N, math.ceil(dwell_time * rate)))
                stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
                stream_cmd.num_samps = nsamps
                stream_cmd.stream_now = True
                rx_streamer.issue_stream_cmd(stream_cmd)

                x = np.empty((nsamps,), dtype=np.complex64)
                got = 0
                while got < nsamps:
                    n = rx_streamer.recv([buff], md, timeout=2.0)
                    if md.error_code != uhd.types.RXMetadataErrorCode.none:
                        raise RuntimeError(f"RX error during sweep: {md.strerror()}")
                    if n > 0:
                        take = min(n, nsamps - got)
                        x[got:got+take] = buff[:take]
                        got += take

                # Use the most recent N samples for FFT (equivalent to 1 snapshot)
                if len(x) > N:
                    x = x[-N:]
                # window & FFT
                X = np.fft.fftshift(np.fft.fft(x * win, n=N))
                P = (np.abs(X) ** 2) / (np.sum(win**2))  # window power normalization

                # Frequency axis for this step (centered at cf)
                freqs = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / rate)) + cf

                # Optional VBW smoothing in frequency
                P = self._vbw_smooth(P, vbw, true_rbw)

                stitched_freqs.append(freqs)
                stitched_pows.append(P)

        # Stitch: concatenate and sort, then (optionally) average duplicate freq bins due to overlap
        F = np.concatenate(stitched_freqs)
        P = np.concatenate(stitched_pows)

        idx = np.argsort(F)
        F = F[idx]
        P = P[idx]

        # Merge near-duplicates within ~ half an RBW bin (simple binning)
        bin_tol = 0.5 * true_rbw
        out_freqs = [F[0]]
        out_pows = [P[0]]
        acc = [P[0]]
        for i in range(1, len(F)):
            if abs(F[i] - out_freqs[-1]) <= bin_tol:
                acc.append(P[i])
            else:
                out_pows[-1] = float(np.mean(acc))
                acc = [P[i]]
                out_freqs.append(F[i])
                out_pows.append(P[i])
        if acc:
            out_pows[-1] = float(np.mean(acc))

        out_freqs = np.asarray(out_freqs)
        out_pows = np.asarray(out_pows)

        if return_db:
            out_pows = self._to_dbm(out_pows)  # effectively dBFS without absolute cal

        return out_freqs, out_pows


# -------------
# Master Facade
# -------------

class UHDDevice:
    """
    One-stop facade. Example:
        dev = UHDDevice("type=x300,addr=192.168.10.2")
        iq = dev.iq_sampler.sample(freq=100e6, rate=5e6, duration=0.1)
        stopper = dev.signal_generator.transmit(iq, freq=100e6, rate=5e6, repeat=True)
        dev.gpio.write("FP0", value=0x1, mask=0x1)
        f, p = dev.spectrum_analyzer.sweep(70e6, 6e9, rate=10e6, rbw=100e3, vbw=30e3)
    """
    def __init__(self, args: str = ""):
        self.usrp = uhd.usrp.MultiUSRP(args)
        self._chan_mgr = ChannelManager()

        self.iq_sampler = IQSampler(self.usrp, self._chan_mgr)
        self.gpio = GPIOController(self.usrp)
        self.signal_generator = SignalGenerator(self.usrp, self._chan_mgr)
        self.spectrum_analyzer = SpectrumAnalyzer(self.usrp, self._chan_mgr)

    # Convenience pass-throughs (optional sugar)
    def set_clock_source(self, source: str = "internal"):
        self.usrp.set_clock_source(source)

    def set_time_now(self, when: Optional[float] = None):
        ts = uhd.types.TimeSpec(0 if when is None else when)
        self.usrp.set_time_now(ts)

    def get_mboard_sensor(self, name: str, which: int = 0):
        return self.usrp.get_mboard_sensor(name, which)

    def get_rx_lo_locked(self, channel: int = 0) -> bool:
        try:
            return bool(self.usrp.get_rx_sensor("lo_locked", channel).to_bool())
        except Exception:
            return True  # not all devices expose this


# -----------------
# Example usage
# -----------------
if __name__ == "__main__":
    # Replace args with your UHD device string
    dev = UHDDevice(args="")  # e.g., "addr=192.168.10.2"
    # Simple quick checks (comment/uncomment as needed)
    # IQ capture
    # iq = dev.iq_sampler.sample(freq=100e6, rate=1e6, duration=0.05, gain=10.0, channel=0)

    # TX a tone for 1 second (blocking)
    # tone = dev.signal_generator.tone(f_tone=50e3, duration=1.0, rate=1e6, amp=0.3)
    # dev.signal_generator.transmit(tone, freq=100e6, rate=1e6, gain=0.0, channel=0)

    # Sweep 90–110 MHz with 1 MHz rate, RBW ~ 10 kHz, VBW ~ 10 kHz
    # freqs, pwr_db = dev.spectrum_analyzer.sweep(
    #     start_freq=90e6, stop_freq=110e6, rate=1e6, rbw=10e3, vbw=10e3, gain=20.0, channel=0
    # )
    # print(freqs.shape, pwr_db.shape)
