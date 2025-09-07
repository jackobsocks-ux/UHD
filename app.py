"""
PyQt6 GUI for UHDDevice facade.
Requires:
    pip install PyQt6 pyqtgraph numpy
    UHD + pyUHD installed
"""

import sys
import numpy as np
from PyQt6 import QtWidgets, QtCore
import pyqtgraph as pg

from UHDDevice import UHDDevice


# -----------------------------
# Worker threads
# -----------------------------

class Worker(QtCore.QThread):
    """Generic worker thread with result callback."""
    result = QtCore.pyqtSignal(object)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            out = self.fn(*self.args, **self.kwargs)
            self.result.emit(out)
        except Exception as e:
            self.result.emit(e)


# -----------------------------
# Main GUI
# -----------------------------

class UHDGui(QtWidgets.QMainWindow):
    def __init__(self, dev_args=""):
        super().__init__()
        self.setWindowTitle("UHDDevice GUI")
        self.resize(1200, 800)

        self.dev = UHDDevice(dev_args)

        # Tabs
        tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(tabs)

        # IQ Sampling Tab
        self.iq_tab = QtWidgets.QWidget()
        tabs.addTab(self.iq_tab, "IQ Sampler")
        self._init_iq_tab()

        # Signal Generator Tab
        self.tx_tab = QtWidgets.QWidget()
        tabs.addTab(self.tx_tab, "Signal Generator")
        self._init_tx_tab()

        # GPIO Tab
        self.gpio_tab = QtWidgets.QWidget()
        tabs.addTab(self.gpio_tab, "GPIO")
        self._init_gpio_tab()

        # Spectrum Analyzer Tab
        self.sa_tab = QtWidgets.QWidget()
        tabs.addTab(self.sa_tab, "Spectrum Analyzer")
        self._init_sa_tab()

        self._tx_stopper = None

    # -----------------------------
    # IQ Tab
    # -----------------------------
    def _init_iq_tab(self):
        layout = QtWidgets.QVBoxLayout(self.iq_tab)

        ctrl = QtWidgets.QFormLayout()
        self.iq_freq = QtWidgets.QLineEdit("100e6")
        self.iq_rate = QtWidgets.QLineEdit("1e6")
        self.iq_dur = QtWidgets.QLineEdit("0.05")
        self.iq_gain = QtWidgets.QLineEdit("10")
        ctrl.addRow("Freq [Hz]", self.iq_freq)
        ctrl.addRow("Rate [Hz]", self.iq_rate)
        ctrl.addRow("Duration [s]", self.iq_dur)
        ctrl.addRow("Gain [dB]", self.iq_gain)
        layout.addLayout(ctrl)

        btn = QtWidgets.QPushButton("Capture")
        layout.addWidget(btn)

        self.iq_plot = pg.PlotWidget(title="IQ Time Trace")
        self.fft_plot = pg.PlotWidget(title="FFT Spectrum")
        layout.addWidget(self.iq_plot)
        layout.addWidget(self.fft_plot)

        btn.clicked.connect(self._do_iq_capture)

    def _do_iq_capture(self):
        freq = float(eval(self.iq_freq.text()))
        rate = float(eval(self.iq_rate.text()))
        dur = float(eval(self.iq_dur.text()))
        gain = float(eval(self.iq_gain.text()))

        worker = Worker(self.dev.iq_sampler.sample, freq, rate, dur, gain, 0)
        worker.result.connect(self._plot_iq)
        worker.start()

    def _plot_iq(self, result):
        if isinstance(result, Exception):
            QtWidgets.QMessageBox.critical(self, "Error", str(result))
            return
        iq = result
        self.iq_plot.clear()
        self.fft_plot.clear()
        self.iq_plot.plot(iq.real[:1000], pen="r")
        self.iq_plot.plot(iq.imag[:1000], pen="b")

        fft = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq))) + 1e-12)
        faxis = np.fft.fftshift(np.fft.fftfreq(len(iq), 1 / float(eval(self.iq_rate.text()))))
        self.fft_plot.plot(faxis, fft, pen="g")

    # -----------------------------
    # TX Tab
    # -----------------------------
    def _init_tx_tab(self):
        layout = QtWidgets.QVBoxLayout(self.tx_tab)

        ctrl = QtWidgets.QFormLayout()
        self.tx_freq = QtWidgets.QLineEdit("100e6")
        self.tx_rate = QtWidgets.QLineEdit("1e6")
        self.tx_gain = QtWidgets.QLineEdit("0")
        self.tx_tone_freq = QtWidgets.QLineEdit("50e3")
        self.tx_amp = QtWidgets.QLineEdit("0.3")
        self.tx_dur = QtWidgets.QLineEdit("1.0")
        ctrl.addRow("Carrier Freq [Hz]", self.tx_freq)
        ctrl.addRow("Sample Rate [Hz]", self.tx_rate)
        ctrl.addRow("Gain [dB]", self.tx_gain)
        ctrl.addRow("Tone Freq [Hz]", self.tx_tone_freq)
        ctrl.addRow("Amplitude", self.tx_amp)
        ctrl.addRow("Duration [s]", self.tx_dur)
        layout.addLayout(ctrl)

        hbox = QtWidgets.QHBoxLayout()
        self.tx_start_btn = QtWidgets.QPushButton("Start Tone")
        self.tx_stop_btn = QtWidgets.QPushButton("Stop")
        hbox.addWidget(self.tx_start_btn)
        hbox.addWidget(self.tx_stop_btn)
        layout.addLayout(hbox)

        self.tx_start_btn.clicked.connect(self._start_tx)
        self.tx_stop_btn.clicked.connect(self._stop_tx)

    def _start_tx(self):
        freq = float(eval(self.tx_freq.text()))
        rate = float(eval(self.tx_rate.text()))
        gain = float(eval(self.tx_gain.text()))
        tone_f = float(eval(self.tx_tone_freq.text()))
        amp = float(eval(self.tx_amp.text()))
        dur = float(eval(self.tx_dur.text()))

        iq = self.dev.signal_generator.tone(tone_f, dur, rate, amp)
        self._tx_stopper = self.dev.signal_generator.transmit(iq, freq, rate, gain, channel=0, repeat=True)

    def _stop_tx(self):
        if self._tx_stopper:
            self._tx_stopper()
            self._tx_stopper = None

    # -----------------------------
    # GPIO Tab
    # -----------------------------
    def _init_gpio_tab(self):
        layout = QtWidgets.QVBoxLayout(self.gpio_tab)

        ctrl = QtWidgets.QHBoxLayout()
        self.gpio_bank = QtWidgets.QLineEdit("FP0")
        self.gpio_val = QtWidgets.QLineEdit("0x1")
        btn_set = QtWidgets.QPushButton("Write")
        btn_read = QtWidgets.QPushButton("Read")
        ctrl.addWidget(QtWidgets.QLabel("Bank"))
        ctrl.addWidget(self.gpio_bank)
        ctrl.addWidget(QtWidgets.QLabel("Value"))
        ctrl.addWidget(self.gpio_val)
        ctrl.addWidget(btn_set)
        ctrl.addWidget(btn_read)
        layout.addLayout(ctrl)

        self.gpio_output = QtWidgets.QLabel("GPIO readback: ")
        layout.addWidget(self.gpio_output)

        btn_set.clicked.connect(self._gpio_write)
        btn_read.clicked.connect(self._gpio_read)

    def _gpio_write(self):
        bank = self.gpio_bank.text()
        val = int(eval(self.gpio_val.text()))
        try:
            self.dev.gpio.write(bank, val)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", str(e))

    def _gpio_read(self):
        bank = self.gpio_bank.text()
        try:
            val = self.dev.gpio.read(bank)
            self.gpio_output.setText(f"GPIO readback: {val:#x}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", str(e))

    # -----------------------------
    # Spectrum Analyzer Tab
    # -----------------------------
    def _init_sa_tab(self):
        layout = QtWidgets.QVBoxLayout(self.sa_tab)

        ctrl = QtWidgets.QFormLayout()
        self.sa_start = QtWidgets.QLineEdit("90e6")
        self.sa_stop = QtWidgets.QLineEdit("110e6")
        self.sa_rate = QtWidgets.QLineEdit("1e6")
        self.sa_rbw = QtWidgets.QLineEdit("10e3")
        self.sa_vbw = QtWidgets.QLineEdit("10e3")
        self.sa_gain = QtWidgets.QLineEdit("20")
        ctrl.addRow("Start Freq [Hz]", self.sa_start)
        ctrl.addRow("Stop Freq [Hz]", self.sa_stop)
        ctrl.addRow("Sample Rate [Hz]", self.sa_rate)
        ctrl.addRow("RBW [Hz]", self.sa_rbw)
        ctrl.addRow("VBW [Hz]", self.sa_vbw)
        ctrl.addRow("Gain [dB]", self.sa_gain)
        layout.addLayout(ctrl)

        btn = QtWidgets.QPushButton("Run Sweep")
        layout.addWidget(btn)
        btn.clicked.connect(self._do_sweep)

        self.sa_plot = pg.PlotWidget(title="Spectrum Analyzer")
        layout.addWidget(self.sa_plot)

    def _do_sweep(self):
        start = float(eval(self.sa_start.text()))
        stop = float(eval(self.sa_stop.text()))
        rate = float(eval(self.sa_rate.text()))
        rbw = float(eval(self.sa_rbw.text()))
        vbw = float(eval(self.sa_vbw.text()))
        gain = float(eval(self.sa_gain.text()))

        worker = Worker(
            self.dev.spectrum_analyzer.sweep,
            start, stop, rate, rbw, vbw, gain, 0
        )
        worker.result.connect(self._plot_sweep)
        worker.start()

    def _plot_sweep(self, result):
        if isinstance(result, Exception):
            QtWidgets.QMessageBox.critical(self, "Error", str(result))
            return
        freqs, pwr = result
        self.sa_plot.clear()
        self.sa_plot.plot(freqs, pwr, pen="y")


# -----------------------------
# Entrypoint
# -----------------------------

def main():
    app = QtWidgets.QApplication(sys.argv)
    gui = UHDGui("")
    gui.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
