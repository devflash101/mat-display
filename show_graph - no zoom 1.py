import sys
import numpy as np
from scipy.io import loadmat

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog
)
from PySide6.QtGui import QColor


from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D



def moving_average(x, window):
    if window <= 1:
        return x, np.arange(len(x))
    y = np.convolve(x, np.ones(window) / window, mode="valid")
    idx = np.arange(len(x) - len(y), len(x))
    return y, idx


class RLMonitor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RL Training Progress")
        self.resize(1000, 600)

        self._load_data()
        self._build_ui()
        self._plot()

    # ------------------ Load MAT ------------------
    # def _load_data(self):
    #     file, _ = QFileDialog.getOpenFileName(
    #         None, "Select training_info MAT file",
    #         "", "MAT files (*.mat)"
    #     )
    #     if not file:
    #         sys.exit(0)

    #     mat = loadmat(file, squeeze_me=True, struct_as_record=False)
    #     ti = mat["training_info"]

    #     self.episode = np.asarray(ti.EpisodeIndex)
    #     self.reward = np.asarray(ti.EpisodeReward)
    #     self.q0 = np.asarray(ti.EpisodeQ0)
    #     self.eval_stat = np.asarray(ti.EvaluationStatistic)

    def _load_data(self):
        file = "training_info.mat"

        mat = loadmat(file, squeeze_me=True, struct_as_record=False)
        ti = mat["training_info"]

        self.episode = np.asarray(ti.EpisodeIndex)
        self.reward = np.asarray(ti.EpisodeReward)
        self.q0 = np.asarray(ti.EpisodeQ0)
        self.eval_stat = np.asarray(ti.EvaluationStatistic)


    def _build_legend_canvas(self):
        fig = Figure(figsize=(2.5, 2))
        canvas = FigureCanvasQTAgg(fig)
        ax = fig.add_subplot(111)
        ax.axis("off")

        handles = [
            Line2D([0], [0], color=(0.6, 0.8, 1.0), lw=1),
            Line2D([0], [0], color=(0.0, 0.2, 0.7), lw=2.5),
            Line2D([0], [0], color=(1.0, 0.8, 0.2), lw=1.5),
            Line2D([0], [0], marker='*', color='red', linestyle='None', markersize=9)
        ]

        labels = [
            "Episode Reward",
            "Average Reward",
            "Episode Q0",
            "Evaluation Statistic (*)"
        ]

        ax.legend(
            handles,
            labels,
            loc="upper left",
            frameon=False
        )

        fig.tight_layout()
        return canvas


    # ------------------ UI ------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)

        # ---- Plot area ----
        self.fig = Figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        layout.addWidget(self.canvas, stretch=1)

        # ---- Sidebar widget (fixed width) ----
        sidebar_widget = QWidget()
        sidebar_widget.setFixedWidth(260)   # 👈 adjust if needed

        sidebar_layout = QVBoxLayout(sidebar_widget)
        layout.addWidget(sidebar_widget)


        # sidebar.addWidget(QLabel("<b>Display</b>"))

        # legend_canvas = self._build_legend_canvas()
        # sidebar.addWidget(legend_canvas)

        # sidebar.addSpacing(15)

        # sidebar.addWidget(QLabel("Moving Average Window"))

        # self.window_edit = QLineEdit("50")
        # sidebar.addWidget(self.window_edit)

        # self.update_btn = QPushButton("Update")
        # self.update_btn.clicked.connect(self._plot)
        # sidebar.addWidget(self.update_btn)

        # sidebar.addStretch()

        sidebar_layout.addWidget(QLabel("<b>Display</b>"))

        legend_canvas = self._build_legend_canvas()
        sidebar_layout.addWidget(legend_canvas)

        sidebar_layout.addSpacing(15)

        sidebar_layout.addWidget(QLabel("Moving Average Window"))

        self.window_edit = QLineEdit("50")
        self.window_edit.setMaximumWidth(120)
        sidebar_layout.addWidget(self.window_edit)

        self.update_btn = QPushButton("Update")
        self.update_btn.clicked.connect(self._plot)
        sidebar_layout.addWidget(self.update_btn)

        sidebar_layout.addStretch()



    # ------------------ Plot ------------------
    def _plot(self):
        try:
            window = int(self.window_edit.text())
        except ValueError:
            window = 50
            self.window_edit.setText("50")

        self.fig.clear()
        ax = self.fig.add_subplot(111)

        # Episode Reward (light blue)
        ax.plot(
            self.episode,
            self.reward,
            color=(0.6, 0.8, 1.0),
            alpha=0.6,
            linewidth=1,
            label="Episode Reward"
        )

        # Average Reward (dark blue)
        avg, idx = moving_average(self.reward, window)
        ax.plot(
            self.episode[idx],
            avg,
            color=(0.0, 0.2, 0.7),
            linewidth=2.5,
            label=f"Average Reward ({window})"
        )

        # Episode Q0 (yellow)
        ax.plot(
            self.episode,
            self.q0,
            color=(1.0, 0.8, 0.2),
            linewidth=1.5,
            label="Episode Q0"
        )

        # Evaluation Statistic (red asterisks) — MATLAB accurate
        mask = ~np.isnan(self.eval_stat)

        ax.plot(
            self.episode[mask],
            self.reward[mask],
            linestyle="None",
            marker="*",
            color="red",
            markersize=9,
            label="Evaluation Statistic"
        )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Value")
        ax.set_title("RL Training Progress")
        ax.grid(True)
        # ax.legend()

        self.canvas.draw()


# ------------------ Main ------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = RLMonitor()
    win.show()
    sys.exit(app.exec())
