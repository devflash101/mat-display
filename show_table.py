from scipy.io import loadmat
import pandas as pd

mat = loadmat("training_info.mat", squeeze_me=True, struct_as_record=False)

training_info = mat["training_info"]

data = {
    "EpisodeIndex": training_info.EpisodeIndex,
    "EpisodeReward": training_info.EpisodeReward,
    "Steps": training_info.Steps,
    "EpisodeQ0": training_info.EpisodeQ0,
    "EvaluationStatistic": training_info.EvaluationStatistic
}

df = pd.DataFrame(data)
print(df.head())
# print('aa')

import sys
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QTableView
)
from PySide6.QtCore import QAbstractTableModel, Qt


class PandasModel(QAbstractTableModel):
    def __init__(self, df):
        super().__init__()
        self._df = df

    def rowCount(self, parent=None):
        return len(self._df.index)

    def columnCount(self, parent=None):
        return len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return str(self._df.iat[index.row(), index.column()])
        return None

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                return self._df.columns[section]
            return str(section)


class MainWindow(QMainWindow):
    def __init__(self, df):
        super().__init__()
        self.setWindowTitle("MATLAB RL Training Info")
        self.resize(900, 600)

        view = QTableView()
        view.setModel(PandasModel(df))
        view.setSortingEnabled(True)
        view.resizeColumnsToContents()

        self.setCentralWidget(view)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow(df)
    window.show()
    sys.exit(app.exec())
