import sys
import numpy as np
from scipy.io import loadmat


from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog
)
from PySide6.QtGui import QColor
from matplotlib.widgets import RectangleSelector
from PySide6.QtWidgets import QCheckBox


from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def moving_average(x, window):
    x = np.asarray(x)
    y = np.zeros_like(x, dtype=float)

    # For first window-1 points, compute cumulative average
    for i in range(min(window-1, len(x))):
        y[i] = np.mean(x[:i+1])

    if len(x) >= window:
        # Normal moving average for the rest
        conv = np.convolve(x, np.ones(window)/window, mode='valid')
        y[window-1:] = conv

    idx = np.arange(len(x))
    return y, idx


class RLMonitor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RL Training Progress")
        self.resize(1000, 600)

        self._load_data()

        # index, reward = self._load_best_info()
        # if index is not None and reward is not None:
        #     self.best_info_label.setText(f"Episode: {index}\nEvaluation Reward: {reward:.3f}")
        # else:
        #     self.best_info_label.setText("No best info available")

        self._build_ui()  # build layout first
        self._update_best_info_label()


        # --- Figure & canvas ---
        self.fig = Figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.ax = self.fig.add_subplot(111)

        # Add the canvas to the left (plot) in the layout
        self.plot_layout.addWidget(self.canvas, stretch=1)

        # RectangleSelector for vertical zoom
        self.rs = RectangleSelector(
            self.ax,
            onselect=self._on_select,
            useblit=True,
            button=[1],
            minspanx=5,
            minspany=5,
            spancoords='pixels',
            interactive=True
        )

        self._plot()


    def _load_best_info(self):
        try:
            mat = loadmat("best_info.mat", squeeze_me=True, struct_as_record=False)
            bi = mat["best_info"]

            index = int(bi.index)
            reward = float(bi.evaluation_reward)

            return index, reward

        except Exception as e:
            print("Failed to load best_info.mat:", e)
            return None, None

    def _on_click(self, event):
        """Restore original Y-limits on right-click (button 3)"""
        if event.button == 3:  # Right mouse button
            if hasattr(self, "original_ylim"):
                self.ax.set_ylim(self.original_ylim)
                self.canvas.draw()

    def _on_select(self, eclick, erelease):
        """Zoom only vertically to selected rectangle"""
        y1, y2 = eclick.ydata, erelease.ydata
        if y1 is None or y2 is None:
            return
        self.ax.set_ylim(min(y1, y2), max(y1, y2))
        self.canvas.draw()
        
        # Disable selector after zoom
        # self.rs.set_active(False)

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



    def _build_legend_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Episode Reward (just label, no toggle)
        row = QHBoxLayout()
        color_label = QLabel()
        color_label.setStyleSheet("background-color: rgb(153, 204, 255); width:20px;")
        row.addWidget(color_label)
        row.addWidget(QLabel("Episode Reward"))
        layout.addLayout(row)

        # Average Reward (just label, no toggle)
        row = QHBoxLayout()
        color_label = QLabel()
        color_label.setStyleSheet("background-color: rgb(0, 51, 179); width:20px;")
        row.addWidget(color_label)
        row.addWidget(QLabel("Average Reward"))
        layout.addLayout(row)

        # Episode Q0 (with checkbox)
        row = QHBoxLayout()
        color_label = QLabel()
        color_label.setStyleSheet("background-color: rgb(255, 204, 51); width:20px;")
        row.addWidget(color_label)
        self.q0_checkbox = QCheckBox("Episode Q0")
        self.q0_checkbox.setChecked(True)
        self.q0_checkbox.stateChanged.connect(self._plot)
        row.addWidget(self.q0_checkbox)
        layout.addLayout(row)

        # Evaluation Statistic (with checkbox)
        row = QHBoxLayout()
        color_label = QLabel()
        color_label.setStyleSheet("background-color: red; width:20px;")
        row.addWidget(color_label)
        self.eval_checkbox = QCheckBox("Evaluation Statistic (*)")
        self.eval_checkbox.setChecked(True)
        self.eval_checkbox.stateChanged.connect(self._plot)
        row.addWidget(self.eval_checkbox)
        layout.addLayout(row)

        layout.addStretch()
        return widget


    def _update_best_info_label(self):
        index, reward = self._load_best_info()

        if index is None:
            self.best_info_label.setText("No best episode found.")
        else:
            self.best_info_label.setText(
                f"<b>Episode:</b> {index}<br>"
                f"<b>Evaluation Reward:</b> {reward:.4f}"
            )



    # ------------------ UI ------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # Left side placeholder for plot
        self.plot_widget = QWidget()
        self.plot_layout = QVBoxLayout(self.plot_widget)
        layout.addWidget(self.plot_widget, stretch=1)

        # Sidebar
        sidebar_widget = QWidget()
        sidebar_widget.setFixedWidth(260)
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setSpacing(10)          # global spacing
        sidebar_layout.setContentsMargins(10, 10, 10, 10)

        layout.addWidget(sidebar_widget)

        # ---- Display section ----
        sidebar_layout.addWidget(QLabel("<b>Display</b>"))
        legend_canvas = self._build_legend_canvas()
        sidebar_layout.addWidget(legend_canvas)

        sidebar_layout.addSpacing(15)

        sidebar_layout.addWidget(QLabel("Moving Average Window"))
        self.window_edit = QLineEdit("50")
        self.window_edit.setMaximumWidth(120)
        self.window_edit.returnPressed.connect(self._plot)
        sidebar_layout.addWidget(self.window_edit)

        self.update_btn = QPushButton("Update")
        self.update_btn.setMaximumWidth(120)
        self.update_btn.clicked.connect(self._plot)
        sidebar_layout.addWidget(self.update_btn)

        # ---- Toggles section ----
        sidebar_layout.addSpacing(15)

        self.q0_checkbox = QCheckBox("Show Episode Q0")
        self.q0_checkbox.setChecked(True)
        self.q0_checkbox.stateChanged.connect(self._plot)
        sidebar_layout.addWidget(self.q0_checkbox)

        self.eval_checkbox = QCheckBox("Show Evaluation Statistic")
        self.eval_checkbox.setChecked(True)
        self.eval_checkbox.stateChanged.connect(self._plot)
        sidebar_layout.addWidget(self.eval_checkbox)

        # ---- Flexible spacer pushes best info to bottom ----
        sidebar_layout.addStretch()

        # ---- Best info section (bottom card) ----
        best_box = QWidget()
        best_layout = QVBoxLayout(best_box)
        best_layout.setContentsMargins(8, 8, 8, 8)

        best_title = QLabel("<b>Best Episode Info</b>")
        self.best_info_label = QLabel("—")
        self.best_info_label.setWordWrap(True)

        best_layout.addWidget(best_title)
        best_layout.addWidget(self.best_info_label)

        best_box.setStyleSheet("""
            QWidget {
                border: 1px solid #DDD;
                border-radius: 6px;
                background-color: #FAFAFA;
            }
        """)

        sidebar_layout.addWidget(best_box)



    # ------------------ Plot ------------------
    def _plot(self):
        try:
            window = int(self.window_edit.text())
        except ValueError:
            window = 50
            self.window_edit.setText("50")

        self.ax.clear()

        # Episode Reward
        self.ax.plot(
            self.episode,
            self.reward,
            color=(0.6, 0.8, 1.0),
            alpha=0.6,
            linewidth=1,
            label="Episode Reward"
        )

        # Average Reward
        avg, idx = moving_average(self.reward, window)
        self.ax.plot(
            self.episode[idx],
            avg,
            color=(0.0, 0.2, 0.7),
            linewidth=2.5,
            label=f"Average Reward ({window})"
        )

        # Episode Q0
        if self.q0_checkbox.isChecked():
            self.ax.plot(
                self.episode,
                self.q0,
                color=(1.0, 0.8, 0.2),
                linewidth=1.5,
                label="Episode Q0"
            )

        # Evaluation Statistic
        if self.eval_checkbox.isChecked():
            mask = ~np.isnan(self.eval_stat)
            self.ax.plot(
                self.episode[mask],
                self.reward[mask],
                linestyle="None",
                marker="*",
                color="red",
                markersize=9,
                label="Evaluation Statistic"
            )

        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Value")
        self.ax.set_title("RL Training Progress")
        self.ax.grid(True)
        self.canvas.draw()

        self.original_ylim = self.ax.get_ylim()
        self._update_best_info_label()




# ------------------ Main ------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = RLMonitor()
    win.show()
    sys.exit(app.exec())
