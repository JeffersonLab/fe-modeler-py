import pickle
import sys
import traceback
from datetime import datetime
from typing import Optional, Dict

import matplotlib
from PySide6.QtCore import (QDateTime, Slot, Signal, QObject, QRunnable, QThreadPool, QSaveFile, QIODevice, QTextStream,
                            Qt)
from PySide6.QtWidgets import QMainWindow, QVBoxLayout, QWidget, QLabel, QGridLayout, QComboBox, \
    QDateTimeEdit, QPlainTextEdit, QDoubleSpinBox, QPushButton, QHBoxLayout, QTabWidget, QDialog, QFileDialog, QFrame, \
    QSpinBox
import pyqtgraph as pg
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from pyqtgraph import mkPen

from app_model import State
from util import convert_ced_to_epics_name, get_all_zones_epicsnames, convert_epics_to_ced_name


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("FE Minimizer")
        self.setMinimumWidth(1500)

        # Make the message window
        self.message_widget = LogWidget()

        # Make the input panel
        self.input_widget = InputWidget()
        self.input_widget.notify.connect(self.message_widget.appendPlainText)
        self.input_panel = QFrame()
        # noinspection PyUnresolvedReferences
        self.input_panel.setFrameStyle(QFrame.StyledPanel)
        layout = QHBoxLayout()
        layout.addWidget(self.input_widget)
        self.input_panel.setLayout(layout)

        # Make the optimization control panel
        self.controls_widget = RunWidget()
        self.controls_widget.notify.connect(self.message_widget.appendPlainText)
        self.controls_panel = QFrame()
        # noinspection PyUnresolvedReferences
        self.controls_panel.setFrameStyle(QFrame.StyledPanel)
        layout = QHBoxLayout()
        layout.addWidget(self.controls_widget)
        self.controls_panel.setLayout(layout)
        self.input_widget.start.connect(lambda: self.controls_widget.setEnabled(False))
        self.input_widget.finish.connect(lambda: self.controls_widget.setEnabled(True))
        self.input_widget.finish.connect(self.controls_widget.reset_iterations)

        # Make the objective panel and wire it up to the high-level app controls
        self.objective_widget = ObjectivePanel()
        self.objective_panel = QFrame()
        # noinspection PyUnresolvedReferences
        self.objective_panel.setFrameStyle(QFrame.StyledPanel)
        layout = QHBoxLayout()
        layout.addWidget(self.objective_widget)
        self.objective_panel.setLayout(layout)
        self.objective_widget.notify.connect(self.message_widget.appendPlainText)
        self.controls_widget.runDone.connect(self.objective_widget.update_plots)

        # Make the various SolutionDetailPanels and wire them up to the objective function panel
        self.neutron_widget = SolutionDetailPanel(kind="neutron", label_text="Abs N.\n(rem/h)")
        self.gamma_widget = SolutionDetailPanel(kind="gamma", label_text="Abs G.\n(rem/h)")
        self.abs_widget = SolutionDetailPanel(kind="gradient", label_text="MV/m\n(abs)")
        self.abs_widget.notify.connect(self.message_widget.appendPlainText)
        self.delta_widget = SolutionDetailPanel(kind="gradient", label_text="MV/m\n(del)", relative=True)
        self.delta_widget.notify.connect(self.message_widget.appendPlainText)
        self.objective_widget.solutionClicked.connect(self.neutron_widget.update_plots)
        self.objective_widget.solutionClicked.connect(self.gamma_widget.update_plots)
        self.objective_widget.solutionClicked.connect(self.abs_widget.update_plots)
        self.objective_widget.solutionClicked.connect(self.delta_widget.update_plots)

        # Put all the widgets for a specific solution into a single panel
        self.solution_panel = QFrame()
        # noinspection PyUnresolvedReferences
        self.solution_panel.setFrameStyle(QFrame.StyledPanel)
        layout = QGridLayout()
        layout.addWidget(self.neutron_widget, 0, 0, 1, 3)
        layout.addWidget(self.gamma_widget, 1, 0, 1, 3)
        layout.addWidget(self.abs_widget, 2, 0, 1, 3)
        layout.addWidget(self.delta_widget, 3, 0, 1, 3)
        self.solution_panel.setLayout(layout)

        # Set up the app layout.  First row are high level controls / notification
        self.layout = QGridLayout()
        self.layout.addWidget(self.input_panel, 0, 0)
        self.layout.addWidget(self.controls_panel, 0, 1)
        self.layout.addWidget(self.message_widget, 0, 2)

        # Add analysis related panels to the app layout
        self.layout.addWidget(self.objective_panel, 1, 0, 1, 3)
        self.layout.addWidget(self.solution_panel, 2, 0, 4, 3)

        # Final touches
        self.setLayout(self.layout)
        self.widget = QWidget()
        self.widget.setLayout(self.layout)
        self.setCentralWidget(self.widget)
        self.setEnabled(False)


class FEWidget(QWidget):
    """A class that defines commonly used functionality for 'top-level' panels in this GUI."""
    notify = Signal(str)

    def __init__(self):
        super().__init__()

    @Slot()
    def send_notification(self, msg: str):
        self.notify.emit(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-5]}   {msg}")


class SolutionDetailPanel(FEWidget):
    """A widget for displaying the absolute gradients in the linac for a particular candidate solution"""

    def __init__(self, label_text: str, kind: str, relative: bool = False):
        super().__init__()

        self.layout = QHBoxLayout()
        self.layout.setContentsMargins(4, 2, 4, 2)
        self.relative = relative
        self.init_color = 'y'
        # self.init_color = (0xEB, 0x96, 0x05)
        label = QLabel(label_text)
        label.setFixedWidth(50)
        self.layout.addWidget(label)
        self.kind = kind
        if kind not in ('gradient', 'neutron', 'gamma'):
            raise ValueError(f"Unsupported kind value '{kind}'")

        self.g_layout = pg.GraphicsLayoutWidget()
        self.layout.addWidget(self.g_layout)
        self.setLayout(self.layout)

    @Slot(int)
    def update_plots(self, solution: int):
        if self.kind == "gradient":
            self.update_gradient_plot(solution)
        elif self.kind == "neutron":
            self.update_radiation_plot(solution)
        elif self.kind == "gamma":
            self.update_radiation_plot(solution)

    def update_radiation_plot(self, solution: int):
        solution_info = State().get_solution_info()
        all_labels = solution_info['output_names']
        uq_pen = mkPen(color=(200, 200, 200), width=1, style=Qt.DotLine)
        if self.kind == 'neutron':
            suffix = "_nDsRt"
            color = (128, 128, 128)
            label_text = "Neutron Dose (rem/h)"
            if self.relative:
                label_text = "Neutron Change (rem/h)"

        elif self.kind == 'gamma':
            suffix = "_gDsRt"
            color = (0x70, 0x82, 0x38)
            label_text = "Gamma Dose (rem/h)"
            if self.relative:
                label_text = "Gamma Change (rem/h)"

        else:
            raise ValueError("Unsupported 'kind' parameter")

        # Common to both gamma and neutron
        columns = [i for i in range(len(all_labels)) if suffix in all_labels[i]]
        x_labels = [all_labels[i] for i in columns]
        x = np.array([solution_info['solution_outputs'][solution, i] for i in columns])
        uq = np.array([solution_info['solution_uqs'][solution, i] for i in columns])
        x_init = np.array([solution_info['output_init'][i] for i in columns])
        xmin = min(np.min(x), np.min(x_init))
        xmin = xmin - xmin * 0.05
        xmax = max(np.max(x), np.max(x_init))
        xmax = xmax + xmax * 0.05
        if self.relative:
            x = x - x_init
            xmin = np.min(x)
            xmax = np.max(x)

        # We want to present the data as though it were categorical.  Seems in pyqtgraph you have to manually do the
        # mapping between the numerical coordinates and the string names.
        x_tick_numbers = np.array([i+1 for i in range(len(x_labels))])
        x_tick_strings = [label[3:7] for label in x_labels]
        x_ticks = [dict(zip(x_tick_numbers, x_tick_strings)).items()]
        string_axis = pg.AxisItem(orientation='bottom')
        string_axis.setTicks(x_ticks)

        p = self.g_layout.ci.getItem(0, 0)
        if p is None:
            p = self.g_layout.addPlot(row=0, col=0, axisItems={'bottom': string_axis})
        else:
            # Clear all the plotItems on the layout since we're about to redraw them.  This approach reduced
            # on screen jitter vs dropping the entire layout and recreating.
            p.clear()

        # Relative plots doesn't need the bar for where the initial starting point was since that is at zero.
        if self.relative:
            b = pg.BarGraphItem(x=x_tick_numbers, height=x, width=0.8, brush=color)
            p.addItem(b)

        else:
            b = pg.BarGraphItem(x=x_tick_numbers, height=x, width=0.8, brush=color, pen=color)
            b1 = pg.BarGraphItem(x=x_tick_numbers, y0=x_init, height=0.001, width=0.8, brush=self.init_color,
                                 pen=self.init_color, alpha=0.5)
            p.addItem(b)
            p.addItem(b1)

            # Add error bars to represent the model's uncertainty
            eb = pg.ErrorBarItem(x=x_tick_numbers, y=x, top=uq, bottom=uq, pen=uq_pen, beam=0.4)
            p.addItem(eb)

        p.setLabel("left", text=label_text)
        p.setXRange(0.5, len(x) + 0.5)
        p.setYRange(xmin, xmax)
        p.showGrid(y=True)

    def update_gradient_plot(self, solution: int):
        solution_info = State().get_solution_info()
        x = solution_info['solution_set'][solution, :]
        x_labels = solution_info['input_names']
        x_init = solution_info['input_init']
        xmin = 0
        xmax = 25
        label_text = "Gradient (MV/m)"
        if self.relative:
            label_text = "Gradient Change (MV/m)"
            x = x - x_init
            xmin = np.min(solution_info['xl'] - x_init)
            xmax = np.max(solution_info['xu'] - x_init)

        # Figure out which zones are going to be displayed
        # TODO: Make this figure out which linac number to use
        # zones = [convert_epics_to_ced_name(z, is_zone=True) for z in sorted(get_all_zones_epicsnames(1))]
        zones = [convert_epics_to_ced_name(z, is_zone=True) for z in sorted(get_all_zones_epicsnames(2))]

        bars_per_chart = 8
        x_ticks = np.arange(1, bars_per_chart + 1)
        for i in range(len(zones)):
            p = self.g_layout.ci.getItem(0, i)
            if p is None:
                p = self.g_layout.addPlot(row=0, col=i)
            else:
                # Clear all the plotItems on the layout since we're about to redraw them.  This approach reduced
                # on screen jitter vs dropping the entire layout and recreating.
                p.clear()

            # Figure out which cavities are present in the model.  If absent, use np.nan since that will result in a
            # Blank placeholder.
            ydata = [np.nan] * bars_per_chart
            y_init = [np.nan] * bars_per_chart
            for idx, lab in enumerate(x_labels):
                if lab.startswith(zones[i]):
                    cavity_number = int(lab[5:])
                    ydata[cavity_number - 1] = x[idx]
                    y_init[cavity_number - 1] = x_init[idx]

            if self.relative:
                b = pg.BarGraphItem(x=x_ticks, height=ydata, width=0.8, brush='r', hoverable=True)
                p.addItem(b)

            else:
                b = pg.BarGraphItem(x=x_ticks, height=ydata, width=0.8, brush='r', hoverable=True)
                b1 = pg.BarGraphItem(x=x_ticks, y0=y_init, height=0.001, width=0.8, brush=self.init_color,
                                     pen=self.init_color, alpha=0.5, hoverable=True)
                p.addItem(b)
                p.addItem(b1)

            if i != 0:
                # Hide the vertical numbers since the plots will share the same y-axis
                p.showAxes(selection=(True, False, False, True), showValues=(False, False, False, True))
            else:
                if self.relative:
                    p.setLabel("left", text=label_text)
                else:
                    p.setLabel("left", text=label_text)

            p.setXRange(1, 8)
            p.setYRange(xmin, xmax)
            p.showGrid(y=True)
            p.setTitle(f"{zones[i]}")

            # We don't want users to mess with these.  Only set of axis number are displayed across all the plots.
            # If users go messing about, then the axis numbers won't match the plot, and the user can't get the plot
            # back to the proper range.
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()


class ObjectivePanel(FEWidget):
    # A solution was clicked on one of the objective plots.  Signal includes the index of the solution.
    solutionClicked = Signal(int)

    def __init__(self):

        super().__init__()
        self.obj_layout = QHBoxLayout()
        self.obj_layout.setContentsMargins(4, 2, 4, 2)
        label = QLabel("Obj.\nFunc.")
        label.setFixedWidth(50)
        self.obj_layout.addWidget(label)
        self.g_layout = pg.GraphicsLayoutWidget()
        self.obj_layout.addWidget(self.g_layout)
        self.setMinimumHeight(200)
        self.setLayout(self.obj_layout)
        self.selected_solution: Optional[int] = None
        self.colors = {'hl': [(255, 255, 0, 128), (255, 165, 0, 255)], 'def': [(0, 0, 255, 128), (0, 128, 0, 255)],
                       'init': [(255, 0, 0, 128), (255, 0, 0, 255)]}

    @Slot()
    def update_plots(self):
        """Update all the objective function plots."""

        solution_info = State().get_solution_info()
        F = solution_info['fitness_set']
        F_init = solution_info['fitness_init']
        obj_names = solution_info['objective_names']
        if F is None:
            self.send_notification("Error plotting fitness.  candidate_fitness is None")
            return

        num_objs = F.shape[1]
        plot_idx = 0
        last = None
        for i in range(num_objs):
            for j in range(num_objs):
                if j > i:
                    p = self.g_layout.ci.getItem(0, plot_idx)
                    if p is None:
                        p = self.g_layout.addPlot(row=0, col=plot_idx)
                    else:
                        # Clear all the plotItems on the layout since we're about to redraw them.  This approach reduced
                        # on screen jitter vs dropping the entire layout and recreating.
                        p.clear()

                    p.setLabel("bottom", text=obj_names[i])
                    p.setLabel("left", text=obj_names[j])
                    scatter = pg.ScatterPlotItem(hoverable=True)
                    # Pen is outline, brush is fill.  At least that's the simple view.
                    scatter.addPoints(F[:, i], F[:, j], brush=self.colors['def'][0], pen=self.colors['def'][1],
                                      symbol='o')
                    scatter.sigClicked.connect(self.solution_clicked)
                    p.addItem(scatter)

                    scatter1 = pg.ScatterPlotItem(hoverable=True)
                    scatter1.addPoints(np.array([F_init[i]]), np.array([F_init[j]]), brush=self.colors['init'][0],
                                       pen=self.colors['init'][1], symbol='star')
                    p.addItem(scatter1)

                    p.showGrid(x=True, y=True)
                    plot_idx += 1
                    last = scatter

        if last is not None:
            last.sigClicked.emit(last, last.points(), None)

    # noinspection PyUnusedLocal
    @Slot()
    def solution_clicked(self, plot, points, ev):
        """Update the application for the selected solution.

        Note: Not all arguments are used, but the signature needs to match a 3rd party signal.
        """

        # If multiple points were clicked (e.g., zoomed out overlap), just take the first one.
        if len(points) > 0:
            point = points[0]
            solution = point.index()

            # This returns a list of PlotItems
            for pi in self.g_layout.ci.items:
                # The first scatter plot is the one will all candidate solutions.  The second plot should have only the
                # initial point
                scatter = pi.listDataItems()[0]
                self.change_selected_point(point.index(), scatter)

            # Update the selected solution index and notify other widgets
            self.selected_solution = point.index()
            State().set_selected_solution(self.selected_solution)
            self.solutionClicked.emit(self.selected_solution)

    def change_selected_point(self, index: int, plot: pg.ScatterPlotItem):
        """Change which point appears selected on a single plot.  Don't change the self.selected_solution."""
        point = plot.points()[index]
        if self.selected_solution is not None:
            old = plot.points()[self.selected_solution]
            old.setBrush(self.colors['def'][0])
            old.setPen(self.colors['def'][1])
            old.setSize(point.size())
        point.setSize(15)
        point.setBrush(self.colors['hl'][0])
        point.setPen(self.colors['hl'][1])


class LogWidget(QPlainTextEdit):
    """A widget for displaying messages from the application."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.appendPlainText(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-5]}   Initializing application")


class RunWidget(FEWidget):
    """A widget that encapsulates the logic for running an optimization job."""

    runDone = Signal()

    def __init__(self):
        super().__init__()
        self.iters_per_run = 50
        self.layout = QGridLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self.run_optimization)
        self.status_label = QLabel()

        self.plot_button = QPushButton()
        self.plot_button.setText("Characterize")
        self.plot_button.clicked.connect(self.show_characterization_plot)

        self.pv_button = QPushButton()
        self.pv_button.setText("Show PVs")
        self.pv_button.setEnabled(False)
        self.pv_button.clicked.connect(self.show_caput_file)

        self.optimizer_menu = QComboBox()
        self.optimizer_menu.addItems(['nsga2', 'greedy'])

        self.iters_input = QSpinBox()
        self.iters_input.setMinimum(1)
        self.iters_input.setMaximum(1_000_000)
        self.iters_input.setSingleStep(1)
        self.iters_input.setValue(self.iters_per_run)
        self.iters_input.valueChanged.connect(self.update_iterations)

        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self.save_solutions)
        self.disable_save()

        optimizer_label = QLabel("Optimizer")
        optimizer_label.setAlignment(Qt.AlignRight)
        iter_label = QLabel("Iterations")
        iter_label.setAlignment(Qt.AlignRight)

        self.layout.setContentsMargins(1, 1, 1, 1)
        self.layout.addWidget(optimizer_label, 0, 0)
        self.layout.addWidget(self.optimizer_menu, 0, 1)
        self.layout.addWidget(iter_label, 1, 0)
        self.layout.addWidget(self.iters_input, 1, 1)
        self.layout.addWidget(HLine(), 2, 0, 1, 2)
        self.layout.addWidget(self.run_btn, 3, 0)
        self.layout.addWidget(self.plot_button, 3, 1)
        self.layout.addWidget(self.save_button, 4, 0)
        self.layout.addWidget(self.pv_button, 4, 1)

        self.setLayout(self.layout)
        self.n_iters = 750
        self.total_iterations = 0

        # Keep a reference to the sometimes show characterization plot window so that it can persis
        self.plot_window = None

        self.runDone.connect(self.enable_save)

    @Slot()
    def update_iterations(self, val):
        self.iters_per_run = val

    @Slot()
    def disable_save(self):
        """Make it so the widget cannot save the solutions.  Disables the button."""
        self.save_button.setEnabled(False)

    @Slot()
    def enable_save(self):
        """Make it so the widget can save the solutions.  Enables the button."""
        self.save_button.setEnabled(True)

    @Slot()
    def save_solutions(self):
        try:
            file_name, selected_filter = QFileDialog.getSaveFileName(self, caption="Save Solution Information",
                                                                     dir=State().get_save_dir(),
                                                                     filter="PKL Files (*.pkl)")
            if file_name is None or (len(file_name) == 0):
                return

            with open(file_name, 'wb') as f:
                content = {"solution_info": State().get_solution_info(),
                           "config": State().output_config()}
                pickle.dump(content, f)
        except Exception as e:
            self.send_notification(f"Error opening save file: {e}")

    @Slot()
    def reset_iterations(self):
        self.total_iterations = 0

    @Slot()
    def run_finished(self):
        self.run_btn.setEnabled(True)
        self.plot_button.setEnabled(True)

    @Slot()
    def run_result(self):
        count = State().get_algorithm_iteration_count()
        self.send_notification(f"Optimization completed to iteration {count} without error")
        self.pv_button.setEnabled(True)
        self.runDone.emit()

    @Slot()
    def run_error(self, err_obj):
        self.send_notification(f"Optimization failed. {err_obj[0]}: {err_obj[1]}\n{err_obj[2]}")

    @Slot()
    def run_optimization(self):
        optimizer = self.optimizer_menu.currentText()
        self.send_notification(f"Running {optimizer} optimization.")
        self.run_btn.setEnabled(False)
        self.plot_button.setEnabled(False)
        self.pv_button.setEnabled(False)

        worker = Worker(lambda: State().run_optimizer(name=optimizer, n_iters=self.iters_per_run))
        worker.signals.finished.connect(self.run_finished)
        worker.signals.error.connect(self.run_error)
        worker.signals.result.connect(self.run_result)
        worker.signals.result.connect(self.runDone)
        QThreadPool.globalInstance().start(worker)

    @Slot()
    def show_characterization_plot(self):
        if State().is_fe_problem_ready():
            try:
                self.plot_window = PlotWindow("Characterization Plots")
                self.plot_window.resize(1600, 900)
                self.plot_window.show()
                # This call takes awhile since it's creating ~400 subplots.  Could be a thread, but I don't think it's
                # worth the trouble at this point.
                fig_n, fig_g = State().get_characterization_plots()
                self.plot_window.add_plots(figs={'neutron': fig_n, 'gamma': fig_g})
            except Exception as ex:
                self.send_notification(f"Error getting characterization plots: {ex}")
        else:
            self.send_notification(f"Error getting characterization plots. FEProblem not initialized.")

    @Slot()
    def show_caput_file(self):
        if State().is_fe_problem_ready():
            try:
                solutions = State().get_solution_info()
                index = State().get_selected_solution()

                solution = solutions['solution_set'][index]
                cavity = solutions['input_names']
                prediction = solutions['solution_outputs'][index]
                ndx = solutions['output_names']

                # Sort the cavities by the largest change
                cavity_deltas = solution - solutions['input_init']
                ordered_cavities = []
                ordered_gradient = []
                ordered_deltas = []
                for i in np.argsort(cavity_deltas):
                    ordered_cavities.append(cavity[i])
                    ordered_gradient.append(solution[i])
                    ordered_deltas.append(cavity_deltas[i])

                min_delta = -0.5
                small_banner = False
                cavities = State().get_cavities()
                text = "## Bash commands for modeled PVs ##\n"
                for i in range(len(ordered_cavities)):
                    cav_name = ordered_cavities[i]
                    cav_gradient = ordered_gradient[i]
                    cav_delta = ordered_deltas[i]

                    if cav_delta >= min_delta:
                        if not small_banner:
                            small_banner = True
                            text += f"read -p 'Press enter to run all changes < {min_delta}'\n"

                    if cavities[cav_name].cavity_type in ("C100", "C75"):
                        cmd = f"caput {convert_ced_to_epics_name(cav_name)}GSET {cav_gradient}"
                    else:
                        cmd = f"recover -w {cav_name}:{cav_gradient}"
                    if cav_delta >= min_delta:
                        cmd += " &"

                    text += f"# {cav_name} delta = {cav_delta:4f}\n"
                    text += f"echo {cmd}\n"
                    text += f"{cmd}\n"

                    if cav_delta < min_delta:
                        text += "sleep 10\n"
                        text += "read -p 'Press enter to continue'\n"

                    text += "\n"

                text += "\n\n## CAPUT commands for modeled PVs ##\n"
                for i in range(len(solution)):
                    text += f"caput {convert_ced_to_epics_name(cavity[i])}GSET {solution[i]}\n"

                text += "\n\n## Predicted Radiation Levels ##\n"
                for i in range(len(prediction)):
                    text += f"{ndx[i]} {prediction[i]}\n"

                dlg = QDialog(self)
                dlg.setWindowTitle(f"CAPUTs for solution {index}")
                dlg.resize(400, 600)

                # Make a text box so that we can easily copy and paste out of it
                output = QPlainTextEdit()
                output.setReadOnly(True)
                output.appendPlainText(text)

                layout = QVBoxLayout()
                layout.addWidget(output)
                dlg.setLayout(layout)
                dlg.exec_()

            except Exception as ex:
                self.send_notification(f"Error retrieving solution info: {ex}")
                traceback.print_exc()


class InputWidget(FEWidget):
    """A class the encapsulates a widget for specifying high level input parameters."""
    start = Signal()
    finish = Signal()

    def __init__(self):
        super().__init__()

        self.input_layout = QGridLayout()

        # Set up the input fields.
        self.linac_selector = QComboBox()
        self.linac_selector.addItems(["SL", "NL"])

        self.date_selector = QDateTimeEdit(QDateTime.currentDateTime())
        self.date_selector.setDisplayFormat("yyyy-MM-dd HH:mm:ss")

        self.deployment_selector = QComboBox()
        self.deployment_selector.addItems(["ops", "history", "opsfb"])

        self.lower_selector = QDoubleSpinBox()
        self.lower_selector.setRange(-100, 100)
        self.lower_selector.setDecimals(1)
        self.lower_selector.setSingleStep(0.1)
        self.lower_selector.setValue(-3)

        self.upper_selector = QDoubleSpinBox()
        self.upper_selector.setRange(-100, 100)
        self.upper_selector.setDecimals(1)
        self.upper_selector.setSingleStep(0.1)
        self.upper_selector.setValue(0.5)

        self.button_panel = QWidget()
        self.button_layout = QHBoxLayout()
        self.apply_button = QPushButton()
        self.apply_button.setText("Gen Config")
        self.apply_button.clicked.connect(self.params_updated)
        self.button_layout.addWidget(self.apply_button)
        self.save_button = QPushButton()
        self.save_button.setText("Save Config")
        self.save_button.clicked.connect(self.save_config)
        self.button_layout.addWidget(self.save_button)
        self.load_button = QPushButton()
        self.load_button.setText("Load Config")
        self.load_button.clicked.connect(self.load_config)
        self.button_layout.addWidget(self.load_button)
        self.show_button = QPushButton()
        self.show_button.setText("Show Config")
        self.show_button.clicked.connect(self.show_config)
        self.button_layout.addWidget(self.show_button)
        self.button_panel.setLayout(self.button_layout)

        # Set up the layout
        self.input_layout.setContentsMargins(1, 1, 1, 1)
        self.input_layout.addWidget(QLabel("Linac"), 0, 0)
        self.input_layout.addWidget(self.linac_selector, 0, 1)
        self.input_layout.addWidget(QLabel("Config Date"), 1, 0)
        self.input_layout.addWidget(self.date_selector, 1, 1)
        self.input_layout.addWidget(QLabel("MYA Deployment"), 2, 0)
        self.input_layout.addWidget(self.deployment_selector, 2, 1)
        self.input_layout.addWidget(QLabel("Gradient Delta Upper Bound"), 0, 2)
        self.input_layout.addWidget(self.upper_selector, 0, 3)
        self.input_layout.addWidget(QLabel("Gradient Delta Lower Bound"), 1, 2)
        self.input_layout.addWidget(self.lower_selector, 1, 3)
        self.input_layout.addWidget(HLine(), 3, 0, 1, 4)
        self.input_layout.addWidget(self.button_panel, 4, 0, 1, 4)
        self.setLayout(self.input_layout)

        # Load the current values of the selector widgets into the model
        # self.params_updated()

    def post_error(self, error):
        """Log an error message if there was trouble processing input params"""
        exectype, value, format_exc = error
        self.send_notification(f"Error processing inputs.  {exectype}: {value}\n{format_exc}")
        self.apply_button.setEnabled(True)

    def update_fe_problem(self):
        """Update the application's FEProblem object based on the new inputs"""
        self.send_notification("Updating FEProblem definition")
        worker = Worker(State().initialize_fe_problem)
        worker.signals.error.connect(self.post_error)
        worker.signals.finished.connect(lambda: self.send_notification(f"FEProblem update done."))
        QThreadPool.globalInstance().start(worker)
        self.apply_button.setEnabled(True)

    @Slot()
    def update_done(self):
        self.send_notification(f"Done updating FEProblem")
        self.apply_button.setEnabled(True)
        self.finish.emit()

    @Slot()
    def params_updated(self):
        """Slot for when any widget updates a parameter value.

        This is lower performance, but simplifies the code.
        """
        self.start.emit()
        self.apply_button.setEnabled(False)
        self.send_notification("Updating input parameters.")
        try:
            State().set_query_parameters(linac=self.linac_selector.currentText(),
                                         mya_deployment=self.deployment_selector.currentText(),
                                         gset_lbound=self.lower_selector.value(),
                                         gset_ubound=self.upper_selector.value(),
                                         config_datetime=self.date_selector.dateTime().toPython())
        except Exception:
            self.send_notification("Error processing input fields")
            self.apply_button.setEnabled(True)
        else:
            self.send_notification("Done processing input fields")
            self.send_notification("Updating FEProblem definition")

            worker = Worker(State().initialize_fe_problem)
            worker.signals.finished.connect(self.update_done)
            worker.signals.error.connect(
                lambda x: self.send_notification(f"Error updating problem. {x[0]}: {x[1]}\n{x[2]}"))
            QThreadPool.globalInstance().start(worker)

    @Slot()
    def show_config(self):
        dlg = QDialog()
        dlg.setWindowTitle("Current Configuration")
        dlg.resize(300, 600)
        output = QPlainTextEdit()
        output.setReadOnly(True)
        output.appendPlainText(State().output_config())

        layout = QVBoxLayout()
        layout.addWidget(output)
        dlg.setLayout(layout)
        dlg.exec_()

    @Slot()
    def load_config(self):
        file_name, selected_filter = QFileDialog.getOpenFileName(self, caption="Choose a config file",
                                                                 dir=State().get_config_dir(),
                                                                 filter="JSON Files (*.json)")
        if file_name is None or (len(file_name) == 0):
            return
        else:
            State().initialize_fe_problem(file_name)
            self.send_notification(f"Reinitialized FE Problem using {file_name}")
            self.finish.emit()

    @Slot()
    def save_config(self):
        file_name, selected_filter = QFileDialog.getSaveFileName(self, caption="Save Problem Configuration",
                                                                 dir=State().get_config_dir(),
                                                                 filter="JSON Files (*.json)")
        if file_name is None or (len(file_name) == 0):
            return

        file = QSaveFile(file_name, self)
        if file.open(QIODevice.WriteOnly | QIODevice.Text):
            out = QTextStream(file)
            out << State().output_config()
            file.commit()
        else:
            self.send_notification("Error opening save file: " + file.error())


class PlotWindow(QTabWidget):
    """This window will display plots of interest without blocking the main application window.

    This will display one matplotlib Figure per tab.  The keys of figs will be tab names.
    """

    def __init__(self, title: str):
        super().__init__()
        self.setWindowTitle(title)

        matplotlib.use("Qt5Agg")

    def add_plots(self, figs: Dict[str, Figure]):
        for fig in figs.keys():
            self.addTab(FigureCanvasQTAgg(figs[fig]), fig)


class WorkerSignals(QObject):
    """Define signals used by worker threads.  Reminder: Can only be emitted by QObject, not QRunnable.

    Emitting these signals from the worker thread appears to have trouble if they connect to both lambda functions and
    other signals.  In this case signals that fire after the connected signal are not seen.  To fix this, make sure
    to use slots that are standard python functions/methods that are decorated with @Slot(...), built-in QObject slots,
    or Qt Signals.

    Supported Signals

    finished: None, when thread finished
    error: Tuple[exectype, value, traceback.format_exc()]
    result: Any, object data returned from job
    progress: int, reflect percentage complete as reported by the task function
    """

    finished = Signal()
    error = Signal(tuple)
    result = Signal(object)
    progress = Signal(int)


class Worker(QRunnable):
    """Worker thread.  Use QRunnable"""

    def __init__(self, fn: callable, *args, **kwargs):
        """Initialize the worker

        Args:
            args: passed to fn
            kwargs: passed to fn
        """
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

        # The task function must manage the progress signal
        # self.kwargs['progress_callback'] = self.signals.progress

    @Slot()
    def run(self):
        """Initialize and run the task function"""

        try:
            # Run the task
            result = self.fn(*self.args, **self.kwargs)
        except Exception:
            # Fail - print exceptions to the console and return exc info over signal
            traceback.print_exc()
            exctype, value = sys.exc_info()[:2]
            self.signals.error.emit((exctype, value, traceback.format_exc()))
        else:
            # Success - return the data, if any
            self.signals.result.emit(result)
        finally:
            # Finished - Let everyone know the job is all done either way.
            self.signals.finished.emit()


class HLine(QFrame):
    """Define a horizontal line widget."""
    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.HLine)
        self.setFrameShadow(QFrame.Sunken)
