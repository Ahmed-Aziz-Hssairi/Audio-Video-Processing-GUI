import os
import sys
import uuid
import numpy as np
import cv2
import matplotlib.pyplot as plt

from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QThread, pyqtSignal

from scipy.io import wavfile
from scipy.fft import fft, ifft


qtcreator_file = "design4.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


# ================= THREAD VIDEO =================
class VideoCompressionThread(QThread):
    finished = pyqtSignal(str)

    def __init__(self, input_path, output_path, fps, w, h, fourcc):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.fps = fps
        self.w = w
        self.h = h
        self.fourcc = fourcc

    def run(self):
        cap = cv2.VideoCapture(self.input_path)

        if not cap.isOpened():
            self.finished.emit("❌ Impossible d'ouvrir la vidéo")
            return

        out = cv2.VideoWriter(
            self.output_path,
            self.fourcc,
            self.fps,
            (self.w, self.h)
        )

        if not out.isOpened():
            cap.release()
            self.finished.emit("❌ Erreur VideoWriter (codec non supporté)")
            return

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (self.w, self.h))
            out.write(frame)
            frame_count += 1

        cap.release()
        out.release()

        size_old = os.path.getsize(self.input_path) / (1024 * 1024)
        size_new = os.path.getsize(self.output_path) / (1024 * 1024)

        self.finished.emit(
            f"Compression terminée ✅\n\n"
            f"Ancienne taille : {size_old:.2f} MB\n"
            f"Nouvelle taille : {size_new:.2f} MB\n"
            f"FPS : {self.fps:.2f}\n"
            f"Résolution : {self.w} x {self.h}\n"
            f"Trames : {frame_count}"
        )


# ================= MAIN =================
class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)

        self.audio_signal = None
        self.audio_fe = None
        self.video_path = None
        self.thread = None

        # labels scaling
        self.label_signal_temporel.setScaledContents(True)
        self.label_signal_echantillonne.setScaledContents(True)
        self.label_spectre.setScaledContents(True)
        self.label_video_preview.setScaledContents(True)

        # connections
        self.btn_load_wav.clicked.connect(self.handle_load_audio)
        self.btn_validate_resample.clicked.connect(self.handle_resampling)
        self.btn_compress_audio.clicked.connect(self.handle_audio_compression)

        self.btn_load_video.clicked.connect(self.handle_load_video)
        self.btn_compress_video.clicked.connect(self.handle_video_compression)

    # ================= UTILS =================
    def save_plot(self, fig):
        filename = f"temp_{uuid.uuid4().hex}.png"
        fig.savefig(filename)
        plt.close(fig)

        pixmap = QPixmap(filename)

        try:
            os.remove(filename)
        except:
            pass

        return pixmap

    def plot_signal(self, data, color="blue", title=""):
        plt.ioff()
        fig, ax = plt.subplots(figsize=(6, 2))

        ax.plot(data, color=color, linewidth=0.8)
        ax.grid(True)

        if title:
            ax.set_title(title)

        fig.tight_layout()
        return self.save_plot(fig)

    def plot_compare(self, original, resampled, factor):
        plt.ioff()
        fig, ax = plt.subplots(figsize=(6, 2))

        original = original[:10000]
        ax.plot(original, color="blue", linewidth=0.8, label="Original")

        n = min(len(resampled), 10000 // factor)
        indices = np.arange(n) * factor

        ax.plot(
            indices,
            resampled[:n],
            color="red",
            linewidth=0.8,
            label=f"Fe/{factor}"
        )

        ax.legend()
        ax.grid(True)
        fig.tight_layout()

        return self.save_plot(fig)

    # ================= AUDIO =================
    def handle_load_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir Audio",
            "",
            "Audio (*.wav *.aiff *.mp3)"
        )

        if not path:
            return

        try:
            fe, sig = wavfile.read(path)
        except Exception as e:
            QMessageBox.warning(self, "Erreur", str(e))
            return

        self.audio_signal = sig
        self.audio_fe = fe

        if sig.ndim == 1:
            n, c = len(sig), 1
        else:
            n, c = sig.shape

        duree = n / fe

        self.audio_features.setText(
            f"Type : {'Mono' if c == 1 else 'Stéréo'}\n"
            f"Fréquence : {fe} Hz\n"
            f"Échantillons : {n}\n"
            f"Durée : {duree:.2f} s"
        )

        sig1 = sig[:, 0] if sig.ndim > 1 else sig

        self.label_signal_temporel.setPixmap(
            self.plot_signal(sig1[:10000], "blue")
        )

    def handle_resampling(self):
        if self.audio_signal is None:
            QMessageBox.warning(self, "Erreur", "Chargez un audio d'abord")
            return

        sig = (
            self.audio_signal[:, 0]
            if self.audio_signal.ndim > 1
            else self.audio_signal
        )

        if self.radio_fe2.isChecked():
            factor = 2
        elif self.radio_fe4.isChecked():
            factor = 4
        else:
            factor = 8

        resampled = sig[::factor]

        self.label_signal_echantillonne.setPixmap(
            self.plot_compare(sig, resampled, factor)
        )

    def handle_audio_compression(self):
        if self.audio_signal is None:
            QMessageBox.warning(self, "Erreur", "Chargez un audio d'abord")
            return

        sig = (
            self.audio_signal[:, 0]
            if self.audio_signal.ndim > 1
            else self.audio_signal
        )

        # FFT
        z = fft(sig)
        N = len(z)

        # Modules
        modules = np.abs(z)
        modules_sorted = np.sort(modules)

        # Threshold
        r = 128
        idx = int(N * (1 - 1 / r))
        threshold = modules_sorted[idx]

        # Compression
        z_compressed = z.copy()
        z_compressed[np.abs(z) < threshold] = 0

        # Reconstruction
        compressed_signal = ifft(z_compressed).real

        # Display compressed spectrum
        self.label_spectre.setPixmap(
            self.plot_signal(
                np.abs(z_compressed[:10000]),
                "blue",
                "Spectre compressé"
            )
        )

    # ================= VIDEO =================
    def handle_load_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choisir Vidéo",
            "",
            "Video (*.avi *.mp4 *.mov)"
        )

        if not path:
            return

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            QMessageBox.warning(self, "Erreur", "Impossible d'ouvrir la vidéo")
            return

        self.video_path = path

        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.video_features.setText(
            f"Résolution : {w} x {h}\n"
            f"FPS : {fps:.2f}\n"
            f"Trames : {n}"
        )

        ret, frame = cap.read()
        if ret:
            self.display_frame(frame)

        cap.release()

    def display_frame(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w, ch = frame.shape
        img = QImage(
            frame.data,
            w,
            h,
            ch * w,
            QImage.Format_RGB888
        )

        self.label_video_preview.setPixmap(QPixmap.fromImage(img))

    def handle_video_compression(self):
        if not self.video_path:
            QMessageBox.warning(self, "Erreur", "Chargez une vidéo d'abord")
            return

        if self.thread and self.thread.isRunning():
            QMessageBox.warning(
                self,
                "Erreur",
                "Compression déjà en cours"
            )
            return

        def safe_int(value, name):
            value = value.strip()

            if value == "":
                raise ValueError(f"{name} vide")

            val = int(value)

            if val <= 0:
                raise ValueError(f"{name} doit être > 0")

            return val

        try:
            fps = float(self.input_fps.toPlainText().strip())
            w = safe_int(self.input_width.toPlainText(), "Width")
            h = safe_int(self.input_height.toPlainText(), "Height")

            if fps <= 0:
                raise ValueError("FPS doit être > 0")

        except Exception as e:
            QMessageBox.warning(self, "Erreur", str(e))
            return

        codec_item = self.list_codec.currentItem()

        if codec_item is None:
            QMessageBox.warning(self, "Erreur", "Choisissez un codec")
            return

        codec = codec_item.text()

        if codec not in ["XVID", "mp4v", "MJPG"]:
            codec = "XVID"

        fourcc = cv2.VideoWriter_fourcc(*codec)

        output_file = "compressed.mp4" if codec == "mp4v" else "compressed.avi"

        self.thread = VideoCompressionThread(
            self.video_path,
            output_file,
            fps,
            w,
            h,
            fourcc
        )

        self.thread.finished.connect(self.on_done)
        self.thread.start()

    def on_done(self, result):
        self.video_results.setText(result)


# ================= RUN =================
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())