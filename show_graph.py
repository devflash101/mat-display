import sys
import numpy as np
from scipy.io import loadmat
import glob
import re
import os


from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QGroupBox
)
from PySide6.QtGui import QColor, QPalette
from PySide6.QtCore import Qt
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
        self.resize(1200, 700)
        
        # Modern styling
        self.setStyleSheet("""
            QMainWindow {
                background-color: palette(window);
            }
            QLineEdit {
                padding: 6px;
                border: 1px solid palette(mid);
                border-radius: 4px;
                background-color: palette(base);
            }
            QLineEdit:focus {
                border: 2px solid #4A90E2;
            }
            QPushButton {
                padding: 8px 16px;
                border: 2px solid #4A90E2;
                border-radius: 4px;
                background-color: palette(base);
                color: #4A90E2;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #E8F4FF;
                color: #2868A8;
                border-color: #357ABD;
            }
            QPushButton:pressed {
                background-color: #D0E8FF;
                color: #1A4D7A;
                border-color: #2868A8;
            }
            QCheckBox {
                spacing: 8px;
            }
            QCheckBox {
                font-size: 13px;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border-radius: 4px;
                border: 2px solid #CCCCCC;
                background-color: white;
            }
            QCheckBox::indicator:checked {
                border: 2px solid #4A90E2;
                background-color: white;
            }
            QCheckBox::indicator:hover {
                border-color: #4A90E2;
                background-color: #F0F8FF;
            }
            QCheckBox::indicator:checked:hover {
                background-color: #E8F4FF;
                border-color: #357ABD;
            }
        """)

        self._load_data()


        self._build_ui()  # build layout first
        self._update_best_info_label()


        # --- Figure & canvas ---
        # self.fig = Figure()
        self.fig = Figure(constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.ax = self.fig.add_subplot(111)
        
        # Tooltip label
        self.tooltip = QLabel(self.canvas)
        self.tooltip.setStyleSheet("""
            QLabel {
                background-color: white;
                border: 1px solid black;
                border-radius: 4px;
                padding: 5px;
            }
        """)
        self.tooltip.hide()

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

    def _on_hover(self, event):
        if event.inaxes != self.ax or not hasattr(self, 'hover_episode'):
            self.tooltip.hide()
            return
        
        if event.xdata is None or event.ydata is None:
            self.tooltip.hide()
            return
        
        # Find closest point
        distances = np.sqrt((self.hover_episode - event.xdata)**2 + 
                           (self.hover_reward - event.ydata)**2)
        idx = np.argmin(distances)
        
        # Show tooltip if close enough
        if distances[idx] < np.ptp(self.hover_episode) * 0.02:
            x, y = self.hover_episode[idx], self.hover_reward[idx]
            text = f"Episode: {int(x)}\nReward: {y:.4f}"
            self.tooltip.setText(text)
            self.tooltip.adjustSize()
            
            # Position tooltip relative to mouse
            pos_x = event.x + 10
            pos_y = self.canvas.height() - event.y + 10
            
            # Adjust if too close to right edge
            if pos_x + self.tooltip.width() > self.canvas.width():
                pos_x = event.x - self.tooltip.width() - 10
            
            # Adjust if too close to bottom
            if pos_y + self.tooltip.height() > self.canvas.height():
                pos_y = self.canvas.height() - event.y - self.tooltip.height() - 10
            
            self.tooltip.move(int(pos_x), int(pos_y))
            self.tooltip.show()
        else:
            self.tooltip.hide()

    def _on_select(self, eclick, erelease):
        """Zoom only vertically to selected rectangle"""
        y1, y2 = eclick.ydata, erelease.ydata
        if y1 is None or y2 is None:
            return
        self.ax.set_ylim(min(y1, y2), max(y1, y2))
        self.rs.set_visible(False)
        self.canvas.draw()
        

    # ------------------ Load MAT ------------------


    # def _load_data(self):
    #     file = "training_info.mat"

    #     mat = loadmat(file, squeeze_me=True, struct_as_record=False)
    #     ti = mat["training_info"]

    #     self.episode = np.asarray(ti.EpisodeIndex)
    #     self.reward = np.asarray(ti.EpisodeReward)
    #     self.q0 = np.asarray(ti.EpisodeQ0)
    #     self.eval_stat = np.asarray(ti.EvaluationStatistic)

    def _load_data(self):
        files = glob.glob("training_info_*.mat")

        if not files:
            raise FileNotFoundError("No training_info_*.mat files found")

        # Sort by number in filename (1000, 2000, ...)
        def extract_number(fname):
            m = re.search(r"training_info_(\d+)\.mat", fname)
            return int(m.group(1)) if m else 0

        files = sorted(files, key=extract_number)

        episode_all = []
        reward_all = []
        q0_all = []
        eval_all = []

        for f in files:
            mat = loadmat(f, squeeze_me=True, struct_as_record=False)
            ti = mat["training_info"]

            episode_all.append(np.asarray(ti.EpisodeIndex))
            reward_all.append(np.asarray(ti.EpisodeReward))
            q0_all.append(np.asarray(ti.EpisodeQ0))
            eval_all.append(np.asarray(ti.EvaluationStatistic))

        # Concatenate everything
        self.episode = np.concatenate(episode_all)
        self.reward = np.concatenate(reward_all)
        self.q0 = np.concatenate(q0_all)
        self.eval_stat = np.concatenate(eval_all)

        # Remove duplicate episodes (keep first occurrence)
        _, unique_idx = np.unique(self.episode, return_index=True)

        self.episode = self.episode[unique_idx]
        self.reward = self.reward[unique_idx]
        self.q0 = self.q0[unique_idx]
        self.eval_stat = self.eval_stat[unique_idx]


    def _update_check_visual(self, checkbox, label):
        if checkbox.isChecked():
            label.setText("✓")
            label.setStyleSheet("""
                QLabel {
                    border: 2px solid #4A90E2;
                    border-radius: 4px;
                    background-color: white;
                    color: #4A90E2;
                    font-size: 16px;
                    font-weight: bold;
                }
            """)
        else:
            label.setText("")
            label.setStyleSheet("""
                QLabel {
                    border: 2px solid #CCCCCC;
                    border-radius: 4px;
                    background-color: white;
                }
            """)
        self._plot()

    def _refresh(self):
        """Reload all MAT files and update the plot."""
        try:
            self._load_data()  # reload all training_info_*.mat files
            self._plot()        # redraw plot
        except Exception as e:
            print("Failed to refresh data:", e)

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
        sidebar_widget.setFixedWidth(320)
        sidebar_widget.setStyleSheet("""
            QWidget {
                background-color: palette(window);
            }
        """)
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setSpacing(12)
        sidebar_layout.setContentsMargins(15, 15, 15, 15)

        layout.addWidget(sidebar_widget)

        # ---- Display section ----
        display_label = QLabel("<b style='font-size: 14px;'>Display</b>")
        sidebar_layout.addWidget(display_label)
        
        legend_canvas = self._build_legend_canvas()
        legend_frame = QWidget()
        legend_frame.setStyleSheet("""
            QWidget {
                background-color: palette(base);
                border-radius: 8px;
                padding: 8px;
            }
        """)
        legend_layout = QVBoxLayout(legend_frame)
        legend_layout.setContentsMargins(0, 0, 0, 0)
        legend_layout.addWidget(legend_canvas)
        sidebar_layout.addWidget(legend_frame)

        sidebar_layout.addSpacing(10)

        # ---- Utils section ----
        utils_group = QGroupBox("Utils")
        utils_layout = QVBoxLayout()
        utils_layout.setSpacing(8)
        
        utils_layout.addWidget(QLabel("Moving Average Window"))
        self.window_edit = QLineEdit("50")
        self.window_edit.returnPressed.connect(self._plot)
        utils_layout.addWidget(self.window_edit)

        utils_layout.addWidget(QLabel("Last N Episodes (0 = all)"))
        self.last_n_edit = QLineEdit("0")
        self.last_n_edit.returnPressed.connect(self._plot)
        utils_layout.addWidget(self.last_n_edit)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self._refresh)
        utils_layout.addWidget(self.refresh_btn)

        # Custom checkbox with visible checkmark
        q0_container = QWidget()
        q0_layout = QHBoxLayout(q0_container)
        q0_layout.setContentsMargins(0, 0, 0, 0)
        q0_layout.setSpacing(0)
        
        self.q0_check_label = QLabel("✓")
        self.q0_check_label.setFixedSize(20, 20)
        self.q0_check_label.setAlignment(Qt.AlignCenter)
        self.q0_check_label.setStyleSheet("""
            QLabel {
                border: 2px solid #4A90E2;
                border-radius: 4px;
                background-color: white;
                color: #4A90E2;
                font-size: 16px;
                font-weight: bold;
            }
        """)
        self.q0_check_label.mousePressEvent = lambda e: self.q0_checkbox.setChecked(not self.q0_checkbox.isChecked())
        
        self.q0_checkbox = QCheckBox("Show Episode Q0")
        self.q0_checkbox.setChecked(True)
        self.q0_checkbox.setStyleSheet("QCheckBox::indicator { width: 0px; height: 0px; }")
        self.q0_checkbox.stateChanged.connect(lambda: self._update_check_visual(self.q0_checkbox, self.q0_check_label))
        
        q0_layout.addWidget(self.q0_check_label)
        q0_layout.addSpacing(8)
        q0_layout.addWidget(self.q0_checkbox)
        q0_layout.addStretch()
        utils_layout.addWidget(q0_container)

        # Eval checkbox
        eval_container = QWidget()
        eval_layout = QHBoxLayout(eval_container)
        eval_layout.setContentsMargins(0, 0, 0, 0)
        eval_layout.setSpacing(0)
        
        self.eval_check_label = QLabel("✓")
        self.eval_check_label.setFixedSize(20, 20)
        self.eval_check_label.setAlignment(Qt.AlignCenter)
        self.eval_check_label.setStyleSheet("""
            QLabel {
                border: 2px solid #4A90E2;
                border-radius: 4px;
                background-color: white;
                color: #4A90E2;
                font-size: 16px;
                font-weight: bold;
            }
        """)
        self.eval_check_label.mousePressEvent = lambda e: self.eval_checkbox.setChecked(not self.eval_checkbox.isChecked())
        
        self.eval_checkbox = QCheckBox("Show Evaluation Statistic")
        self.eval_checkbox.setChecked(True)
        self.eval_checkbox.setStyleSheet("QCheckBox::indicator { width: 0px; height: 0px; }")
        self.eval_checkbox.stateChanged.connect(lambda: self._update_check_visual(self.eval_checkbox, self.eval_check_label))
        
        eval_layout.addWidget(self.eval_check_label)
        eval_layout.addSpacing(8)
        eval_layout.addWidget(self.eval_checkbox)
        eval_layout.addStretch()
        utils_layout.addWidget(eval_container)
        
        utils_group.setLayout(utils_layout)
        utils_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 13px;
                border: 2px solid palette(mid);
                border-radius: 8px;
                margin-top: 12px;
                padding: 15px;
                background-color: palette(base);
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 8px;
                color: #4A90E2;
            }
        """)
        sidebar_layout.addWidget(utils_group)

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
                border: 2px solid palette(mid);
                border-radius: 8px;
                background-color: palette(base);
                padding: 5px;
            }
        """)
        best_title.setStyleSheet("font-size: 13px; color: #4A90E2;")

        sidebar_layout.addWidget(best_box)



    # ------------------ Plot ------------------
    def _plot(self):
        try:
            window = int(self.window_edit.text())
        except ValueError:
            window = 50
            self.window_edit.setText("50")

        try:
            last_n = int(self.last_n_edit.text())
        except ValueError:
            last_n = 0
            self.last_n_edit.setText("0")

        # Slice data to last N episodes
        if last_n > 0:
            episode = self.episode[-last_n:]
            reward = self.reward[-last_n:]
            q0 = self.q0[-last_n:]
            eval_stat = self.eval_stat[-last_n:]
        else:
            episode = self.episode
            reward = self.reward
            q0 = self.q0
            eval_stat = self.eval_stat

        self.ax.clear()

        # Episode Reward
        self.ax.plot(
            episode,
            reward,
            color=(0.6, 0.8, 1.0),
            alpha=0.6,
            linewidth=1,
            marker='o',
            markersize=3,
            label="Episode Reward"
        )

        # Average Reward
        avg, idx = moving_average(reward, window)
        self.ax.plot(
            episode[idx],
            avg,
            color=(0.0, 0.2, 0.7),
            linewidth=2.5,
            label=f"Average Reward ({window})"
        )

        # Episode Q0
        if self.q0_checkbox.isChecked():
            self.ax.plot(
                episode,
                q0,
                color=(1.0, 0.8, 0.2),
                linewidth=1.5,
                label="Episode Q0"
            )

        # Evaluation Statistic
        if self.eval_checkbox.isChecked():
            mask = ~np.isnan(eval_stat)
            self.ax.plot(
                episode[mask],
                eval_stat[mask],
                linestyle="None",
                marker="*",
                color="red",
                markersize=9,
                label="Evaluation Statistic"
            )

        self.ax.set_xlabel("Episode", fontsize=11, fontweight='bold')
        self.ax.set_ylabel("Episode Reward", fontsize=11, fontweight='bold')
        self.ax.set_title("RL Training Progress", fontsize=13, fontweight='bold', pad=15)
        self.ax.grid(True, alpha=0.3, linestyle='--')
        
        # Store data for hover
        self.hover_episode = episode
        self.hover_reward = reward
        
        self.canvas.draw()

        self.original_ylim = self.ax.get_ylim()
        self._update_best_info_label()




# ------------------ Main ------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = RLMonitor()
    win.show()
    sys.exit(app.exec())



# pyinstaller --onefile --windowed --name RLMonitor show_graph.py