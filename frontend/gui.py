import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))

import pandas as pd
import numpy as np
import requests
import datetime
from datetime                          import timedelta
from PyQt6                             import QtWidgets, QtCore, QtGui
from PyQt6.QtCore                      import Qt, QDate, QThread, pyqtSignal
from PyQt6.QtWidgets                   import (QTableWidget, QTableWidgetItem, QLineEdit, 
                                               QComboBox, QScrollArea, QSizePolicy, QMessageBox, 
                                               QDialog, QVBoxLayout, QLabel, QProgressBar)

from backend.data_loader               import load_dataset
from backend.feature_engineering       import engineer_features, DAY_MAPPING, EVENT_MAPPING, WEATHER_MAPPING
from backend.base_preprocessor         import create_base_dataset
from backend.model_manager             import ModelManager


class NoClipComboBox(QtWidgets.QComboBox):
    def showPopup(self):
        popup = self.view().window()
        popup.setWindowFlags(QtCore.Qt.WindowType.Popup)
        return super().showPopup()
class ForecastWorker(QThread):
    # model name, current index
    progress = pyqtSignal(str, int)
    # final results: df_pred, best_mape, best_name
    finished = pyqtSignal(object, float, str)

    def __init__(self, manager, df_base, df_future):
        super().__init__()
        self.manager = manager
        self.df_base = df_base
        self.df_future = df_future
    
    def run(self):
        best_mape = float('inf')
        best_name = None
        best_df = None
        total = len(self.manager.models)
        for idx, (name, model) in enumerate(self.manager.models.items(), start=1):
            df_pred, mape = model.evaluate(self.df_base, self.df_future)
            #emit progress
            self.progress.emit(name, idx)
            if mape < best_mape:
                best_mape = mape
                best_name = name
                best_df = df_pred
        # all done
        self.finished.emit(best_df, best_mape, best_name)

class LoadingDialog(QDialog):
    def __init__(self, total_models: int, parent = None):
        super().__init__(parent)
        self.setWindowTitle("Running Forecasts...")
        self.setModal(True)
        layout = QVBoxLayout(self)
        self.label = QLabel("Starting...")
        layout.addWidget(self.label)
        self.bar = QProgressBar()
        self.bar.setRange(0, total_models)
        layout.addWidget(self.bar)
    
    def update_progress(self, model_name: str, idx: int):
        self.label.setText(f"{model_name} replied.")
        self.bar.setValue(idx)

class SalesForecasterMain(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sales Forecaster")
        self.showFullScreen()

        self.df= None # to hold the loaded DataFrame
        self.manager = None # will hold trained ModelManager

        self.booking_fields = [] # Will hold the QLineEdit for each day's bookings

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        grid = QtWidgets.QGridLayout(central)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)

        # --- Box 1: Split into 2 rows ---
        self.frame1 = QtWidgets.QFrame()
        self.frame1.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.frame1.setFrameShadow(QtWidgets.QFrame.Shadow.Raised)

        f1_layout= QtWidgets.QVBoxLayout(self.frame1)
        f1_layout.setContentsMargins(0, 0, 0, 0)
        f1_layout.setSpacing(10)

        # Top: logo
        logo_lbl = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        pix = QtGui.QPixmap("files/logo.svg")
        logo_lbl.setPixmap(pix.scaledToHeight(150, QtCore.Qt.TransformationMode.SmoothTransformation))
        logo_lbl.setStyleSheet("margin-top: 20px;")
        f1_layout.addWidget(logo_lbl, 
                            stretch=0,
                            alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)

        # Bottom: load-data button
        load_btn = QtWidgets.QPushButton("Load Data")
        f1_layout.addSpacing(150)
        load_btn.setFixedSize(180,50)
        load_btn.setStyleSheet("""
            background-color: #329A43;
            color: white;
            border-radius: 10px;
            font-size: 20px;
         """)
        load_btn.clicked.connect(self.on_load_dataset)
        f1_layout.addWidget(load_btn, stretch=0, 
                            alignment=QtCore.Qt.AlignmentFlag.AlignCenter)

        # Status label (initially "no data selected")
        self.file_status_lbl = QtWidgets.QLabel(
            "No data selected yet",
            alignment=QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.file_status_lbl.setStyleSheet("color:gray;")
        f1_layout.addWidget(
            self.file_status_lbl,
            stretch=0,
            alignment=QtCore.Qt.AlignmentFlag.AlignCenter
        )

        # ----Box 2 placeholder ---
        self.frame2 = QtWidgets.QFrame(); self._make_placeholder(self.frame2, "Box 2")
        
        # ----Box 2: Data Viewer ----
        self.frame2 = QtWidgets.QFrame()
        self.frame2.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.frame2.setFrameShadow(QtWidgets.QFrame.Shadow.Raised)

        f2_layout = QtWidgets.QVBoxLayout(self.frame2)
        f2_layout.setContentsMargins(0, 0, 0, 0)
        f2_layout.setSpacing(5)

        #status label
        self.data_status_lbl = QtWidgets.QLabel(
            "No data selected",
            alignment = QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.data_status_lbl.setStyleSheet("color: gray;")
        f2_layout.addWidget(self.data_status_lbl, stretch=0)

        # table widget (hidden until data loads)
        self.data_table = QTableWidget()
        f2_layout.addWidget(self.data_table, stretch=1)
        self.data_table.hide()

        # ----Box 3 Weather API ---
        self.frame3 = QtWidgets.QFrame()
        self.frame3.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.frame3.setFrameShadow(QtWidgets.QFrame.Shadow.Raised)

        f3_layout = QtWidgets.QVBoxLayout(self.frame3)
        f3_layout.setContentsMargins(0, 0, 0, 0)
        f3_layout.setSpacing(5)

        #1) status label (shown on error/loading)
        self.weather_lbl = QtWidgets.QLabel(
            "Fetching Weekly Weather...",
            alignment = QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.weather_lbl.setStyleSheet("color: gray;")
        f3_layout.addWidget(self.weather_lbl, stretch = 0)

        #2) 7 -day table (hidden until loaded)
        self.weather_table = QTableWidget()
        self.weather_table.hide()
        f3_layout.addWidget(self.weather_table, stretch=1)

        # Fetch the 7-day forecast
        self.fetch_weekly_weather()


        # ----Box 4: Forecast Parameter Entry ---
        self.frame4 = QtWidgets.QFrame()
        self.frame4.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.frame4.setFrameShadow(QtWidgets.QFrame.Shadow.Raised)

        f4_layout = QtWidgets.QVBoxLayout(self.frame4)
        f4_layout.setContentsMargins(5, 5, 5, 5)
        f4_layout.setSpacing(10)

        # 1) Instructions + date-range pickers
        instr_layout = QtWidgets.QHBoxLayout()
        instr_label = QtWidgets.QLabel("Select Forecast Period (1 to 7 days):")
        instr_layout.addWidget(instr_label)

        self.start_date_edit = QtWidgets.QDateEdit(calendarPopup = True)
        self.start_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_date_edit.setDate(QtCore.QDate.currentDate())
        instr_layout.addWidget(self.start_date_edit)

        instr_layout.addWidget(QtWidgets.QLabel(" to "))

        self.end_date_edit = QtWidgets.QDateEdit(calendarPopup=True)
        self.end_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.end_date_edit.setDate(QtCore.QDate.currentDate())
        instr_layout.addWidget(self.end_date_edit)

        instr_layout.addStretch()
        f4_layout.addLayout(instr_layout)

        # 2) Scrolling area for per-day columns
        self.forecast_scroll = QScrollArea()
        self.forecast_scroll.setWidgetResizable(True)
        self.forecast_container = QtWidgets.QWidget()
        self.forecast_layout = QtWidgets.QHBoxLayout(self.forecast_container)
        self.forecast_layout.setContentsMargins(0, 0, 0, 0)
        self.forecast_layout.setSpacing(10)
        self.forecast_scroll.setWidget(self.forecast_container)
        f4_layout.addWidget(self.forecast_scroll, stretch=1)

        # 3) Forecast Button 
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        self.forecast_btn = QtWidgets.QPushButton("Forecast")
        self.forecast_btn.setFixedSize(180,50)
        self.forecast_btn.setStyleSheet("""
            background-color: #329A43;
            color: white;
            border-radius: 10px;
            font-size: 20px;
         """)
        btn_layout.addWidget(self.forecast_btn)
        f4_layout.addLayout(btn_layout)
        self.manager = ModelManager()
        self.forecast_btn.clicked.connect(self.on_forecast)

        # Date-changes to rebuild the day columns
        self.start_date_edit.dateChanged.connect(self.update_forecast_fields)
        self.end_date_edit.dateChanged.connect(self.update_forecast_fields)

        # Place them in a 2x3 grid
        grid.addWidget(self.frame1, 0, 0)
        grid.addWidget(self.frame2, 0, 1)
        grid.addWidget(self.frame3, 0, 2)
        grid.addWidget(self.frame4, 1, 0, 1, 3)

        # Equal half-height rows
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        
        # Relative widths 1:3:2
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(2, 2)

      
    def _make_placeholder(self, frame, text):
        """Helper to add a centered grey label into a frame"""
        frame.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        frame.setFrameShadow(QtWidgets.QFrame.Shadow.Raised)
        lbl = QtWidgets.QLabel(text, alignment=QtCore.Qt.AlignmentFlag.AlignHCenter)
        lbl.setStyleSheet("color:gray;")
        lay = QtWidgets.QVBoxLayout(frame)
        lay.setContentsMargins( 0, 0, 0, 0)
        lay.addWidget(lbl, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
    
    def update_forecast_fields(self):
        """
        Rebuild the per-day input columns based on the selected start/end dates.
        Enforces 1-7 days, shows an error message if >7, and keeps each column 
        at a fixed width with integer-only booking fields
        """
        # 1) Clear existing widgets and reset booking_fields
        self.booking_fields = []
        for i in reversed(range(self.forecast_layout.count())):
            item = self.forecast_layout.takeAt(i)
            w = item.widget()
            if w: 
                w.deleteLater()
        
        # 2) Compute the span
        start = self.start_date_edit.date().toPyDate()
        end = self.end_date_edit.date().toPyDate()
        if start > end:
            return
        
        days = (end - start).days + 1

        # 3) Enforce 1-7 days
        if days > 7:
            err = QtWidgets.QLabel(
                "The forecasting period cannot be more than 7 days",
                alignment=QtCore.Qt.AlignmentFlag.AlignCenter
            )
            err.setStyleSheet("color: red;")
            self.forecast_layout.addWidget(err)
            return
        if days < 1:
            return
        
        # 4) Build each day's column 
        curr = start 
        for _ in range(days):
            col_frame = QtWidgets.QFrame()
            col_frame.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)

            # Make each column a fixed width of 200px
            col_frame.setFixedWidth(200)
            col_frame.setSizePolicy(
                QSizePolicy.Policy.Fixed,
                QSizePolicy.Policy.Preferred
            )

            col_layout = QtWidgets.QVBoxLayout(col_frame)
            col_layout.setContentsMargins(5, 5, 5, 5)
            col_layout.setSpacing(5)

            # Day header
            day_lbl = QtWidgets.QLabel(curr.strftime("%A, %Y-%m-%d"))
            day_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            col_layout.addWidget(day_lbl)

            # 1) Bookings
            col_layout.addWidget(QtWidgets.QLabel("Bookings"))
            le = QLineEdit()
            #Only allow integers in [0, 1000]
            le.setValidator(QtGui.QIntValidator(0, 1000, self))
            col_layout.addWidget(le)
            self.booking_fields.append(le)

            # 2) Weather
            col_layout.addWidget(QtWidgets.QLabel("Weather"))
            cb_w = NoClipComboBox()
            cb_w.addItems(["Great", "Good", "Ok", "Bad", "Horrible"])
            cb_w.setCurrentText("Ok")
            col_layout.addWidget(cb_w)

            # 3) Special Event
            col_layout.addWidget(QtWidgets.QLabel("Special Event"))
            cb_e = NoClipComboBox()
            cb_e.addItems(["Good for Business", "None", "Bad for Business"])
            cb_e.setCurrentText("None")
            col_layout.addWidget(cb_e)

            col_layout.addStretch()
            self.forecast_layout.addWidget(col_frame)

            curr += timedelta(days=1)

    def fetch_weekly_weather(self):
        """Fetch a 7-day forecast and populate the table, or show error"""

        try:
            lat, lon = 51.5074, -0.1278 # London
            url =(
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                "&daily=temperature_2m_max,temperature_2m_min,weathercode"
                "&timezone=Europe/London"
            )
            resp = requests.get(url, timeout = 5)
            resp.raise_for_status()
            data = resp.json().get("daily", {})
            dates = data.get("time", [])
            tmin = data.get("temperature_2m_min", [])
            tmax = data.get("temperature_2m_max", [])
            codes = data.get("weathercode", [])

            # Setup Table
            cols = ["Date", "Min (Celcius)", "Max (Celcius)", "Code"]
            n = len(dates)
            self.weather_table.clear()
            self.weather_table.setColumnCount(len(cols))
            self.weather_table.setRowCount(n)
            self.weather_table.setHorizontalHeaderLabels(cols)

            for i in range(n):
                self.weather_table.setItem(i, 0, QTableWidgetItem(str(dates[i])))
                self.weather_table.setItem(i, 1, QTableWidgetItem(f"{tmin[i]:.1f}"))
                self.weather_table.setItem(i, 2, QTableWidgetItem(f"{tmax[i]:.1f}"))
                self.weather_table.setItem(i, 3, QTableWidgetItem(str(codes[i])))
            
            #Show table, hide label
            self.weather_lbl.hide()
            self.weather_table.show()
        
        except Exception:
            # On any failure, show error label
            self.weather_table.hide()
            self.weather_lbl.setText("Weather API currently unavailable")
            self.weather_lbl.setStyleSheet("color: gray;")
            self.weather_lbl.show()
    
    def update_data_view(self):
        #Populate Box 2 with the dataset
        if self.df is None:
            self.data_status_lbl.setText("No data selected")
            self.data_status_lbl.setStyleSheet("color: gray;")
            self.data_table.hide()
            return
        # show all rows
        df = self.df
        cols = df.columns.tolist()
        self.data_table.clear()
        self.data_table.setColumnCount(len(cols))
        self.data_table.setRowCount(len(df))
        self.data_table.setHorizontalHeaderLabels(cols)

        for i, row in enumerate(df.itertuples(index=False)):
            for j, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                self.data_table.setItem(i, j, item)
        
        self.data_status_lbl.setText(f"Showing {len(df)} rows")
        self.data_table.show()
    
    def on_load_dataset(self):
        """Callback for load Dataset Button"""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            'Select Data File',
            "",
            "Data Files (*.xlsx *.xls *.csv)"
        )
        if not path:
            return
        try:
            # 1) Load & validate dataset
            df = load_dataset(path)
            self.df = df
            # remember this for forecasting
            self.loaded_path = path

            #-------Terminal Preview -----------
            # Print basic info + first 5 rows
            print(f"\n Loaded dataset: {path}")
            print(f"    Rows: {len(df)}, Columns: {len(df.columns)}")
            print(df.head().to_string(index=False))
            print("---------------------------------------------------\n")

            # 2) Refresh data view
            self.update_data_view()
            # 3) Update status label
            filename = os.path.basename(path)
            self.file_status_lbl.setText(f"file selected: {filename}")
            self.file_status_lbl.setStyleSheet("color: white;")

            # 4) Create base preprocessed dataset
            df_base = create_base_dataset(path)
            
            #-------Terminal Preview -----------
            # Print basic info + first 5 rows
            print(f"\n Base preprocessed dataset")
            print(f"    Rows: {len(df_base)}, Columns: {len(df_base.columns)}")
            print(df_base.head().to_string(index=False))
            print("---------------------------------------------------\n")
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Load Error",
                str(e)
            )

    def _collect_future_inputs(self) -> pd.DataFrame:
        """
        Reads the GUI's start/end dates + per-day bookings, temp_code, event_code
        and returns a DataFrame with exactly:
        ['date','bookings','day_code','temp_code','event_code']
        """

        # 1) Build date range
        start = self.start_date_edit.date().toPyDate()
        end = self.end_date_edit.date().toPyDate()
        days = (end - start).days + 1
        dates = [start + timedelta(days=i) for i in range(days)]
        df = pd.DataFrame({'date': dates})

        # 2) Bookings 
        df['bookings'] = [int(le.text().strip()) for le in self.booking_fields]

        # 3) Pull raw labels
        weather_labels = []
        event_labels = []

        for i in range(self.forecast_layout.count()):
            frame = self.forecast_layout.itemAt(i).widget()
            if isinstance(frame, QtWidgets.QFrame):
                combos = frame.findChildren(QComboBox)
                weather_labels.append(combos[0].currentText())
                event_labels.append(combos[1].currentText())
        
        if not (len(weather_labels) == len(event_labels) == days):
            raise ValueError(
                f"Expected {days} days of input, got"
                f"{len(weather_labels)} weather and {len(event_labels)} events."
            )
        
        # 4) Map labels -> codes
        df['temp_code'] = [WEATHER_MAPPING[w] for w in weather_labels]
        df['event_code'] = [EVENT_MAPPING[e] for e in event_labels]

        # 5) Day Code
        df['day_code'] = [DAY_MAPPING[d.strftime("%A")] for d in dates]

        # 6) Return in the order your model expects
        return df[['date','bookings','day_code','temp_code','event_code']]

    def on_forecast(self):
        """
        1. Sanity checks:
            - A dataset has been loaded
            - Every booking field is filled (0 ok, blank not)
        2. Call model_manager.forecast_best to get best forecast + mape
        3. Display results in a dialog box with a table and mape label
        """

        # 0) Compute the chosen horizon
        start = self.start_date_edit.date().toPyDate()
        end   = self.end_date_edit.date().toPyDate()
        days  = (end - start).days + 1

        # 1) Dataset loaded?
        if not hasattr(self, 'df') or self.df is None or self.df.empty:
            QMessageBox.critical(
                self,
                "No Data",
                "Please load a dataset first.",
                QMessageBox.StandardButton.Ok
            )
            return

        # 2) Valid period?
        if days <= 0 or days > 7 or len(self.booking_fields) != days:
            QMessageBox.critical(
                self,
                "No Period",
                "Select forecasting period first.",
                QMessageBox.StandardButton.Ok
            )
            return

        # 3) All booking fields filled?
        #    (We check .text() before any int() casts!)
        for idx, le in enumerate(self.booking_fields, start=1):
            if le.text().strip() == "":
                QMessageBox.critical(
                    self,
                    "Missing Input",
                    f"Please enter a booking value (0–1000) for day {idx}.",
                    QMessageBox.StandardButton.Ok
                )
                return

        # 4) Now safe to collect the future‐inputs
        try:
            df_future = self._collect_future_inputs()
            # -------Print user-input parameters for white-box testing
            print("\n[ENCODED FORECAST PARAMETERS]")
            print(df_future.to_string(index=False))
            print("--------------------------------------------------")
        except Exception as e:
            QMessageBox.critical(
                self,
                "Invalid Inputs",
                str(e),
                QMessageBox.StandardButton.Ok
            )
            return

        # 5) All good—run the models
        df_base = create_base_dataset(self.loaded_path)

        # 5a) Show loading dialog immediately
        total = len(self.manager.models)
        self._loading = LoadingDialog(total, self)
        self._loading.show()   # pop it up *before* any heavy work

        # 5b) Start the worker; it will call forecast_best internally
        self._worker = ForecastWorker(self.manager, df_base, df_future)
        self._worker.progress.connect(self._loading.update_progress)
        self._worker.finished.connect(self._loading.accept)           # close loading
        self._worker.finished.connect(self._on_forecast_finished)     # then show results
        self._worker.start()
        
        # 6) Show results
    def _on_forecast_finished(self, df_pred, best_mape, best_name):    
        dlg = QDialog(self)
        dlg.setWindowTitle("Forecast Results")
        layout = QVBoxLayout(dlg)

        confidence = 100.0 - best_mape
        conf_lbl = QLabel(f"Best model: {best_name} Confidence Level: {confidence:.2f}%")
        layout.addWidget(conf_lbl)

        table = QTableWidget()
        cols  = df_pred.columns.tolist()
        table.setColumnCount(len(cols))
        table.setRowCount(len(df_pred))
        table.setHorizontalHeaderLabels(cols)
        for i, row in enumerate(df_pred.itertuples(index=False)):
            for j, val in enumerate(row):
                table.setItem(i, j, QTableWidgetItem(str(val)))
        layout.addWidget(table)

        dlg.resize(800, 600)
        dlg.exec()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = SalesForecasterMain()
    window.show()
    sys.exit(app.exec())