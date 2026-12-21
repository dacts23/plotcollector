import gc
import os
import subprocess
import sys
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QT_API"] = "pyside6"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from plotcollector import plotcollector as pc


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def clean_pyplot():
    plt.close("all")
    yield
    plt.close("all")


def make_figure(
    title=None, xlabel=None, ylabel=None, description=None, group=None, facecolor=None
):
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot([0, 1], [0, 1])
    if facecolor is not None:
        figure.set_facecolor(facecolor)
    if title:
        axes.set_title(title)
    if xlabel:
        axes.set_xlabel(xlabel)
    if ylabel:
        axes.set_ylabel(ylabel)
    if description is not None:
        figure.d = description
    if group is not None:
        figure.g = group
    return figure


def make_collected_figures(*titles):
    for title in titles:
        make_figure(title)
    return pc._take_figures()


def collect_figures(*specs):
    for spec in specs:
        make_figure(**spec)
    return pc._take_figures()


def select(viewer, index):
    viewer._tree.setCurrentItem(viewer._plot_items[index])


def test_taking_figures_disposes_their_qt_pyplot_windows():
    script = """
import gc
import matplotlib.pyplot as plt
from PySide6 import QtWidgets
from plotcollector import plotcollector as pc

for _ in range(2):
    plt.figure().add_subplot().plot([0, 1], [0, 1])

app = QtWidgets.QApplication.instance()
pc._take_figures()
app.processEvents()
gc.collect()

windows = [w for w in app.topLevelWidgets() if type(w).__name__ == "MainWindow"]
assert not windows, windows
print("OK")
"""
    env = os.environ.copy()
    env["QT_API"] = "pyside6"
    env["MPLBACKEND"] = "QtAgg"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.path.dirname(os.path.dirname(__file__)),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_take_figures_removes_them_from_pyplot_without_clearing_content():
    figure = make_figure("Demo")

    taken = pc._take_figures()

    assert taken == [figure]
    assert plt.get_fignums() == []
    assert figure.axes[0].get_title() == "Demo"
    assert len(figure.axes[0].lines) == 1


def test_switching_back_reuses_the_same_page(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    assert len(viewer._pages) == 1
    select(viewer, 1)
    qapp.processEvents()
    second_page = viewer._pages[1]
    second_canvas = second_page.canvas
    second_toolbar = second_page.toolbar

    select(viewer, 0)
    select(viewer, 1)
    qapp.processEvents()

    assert viewer._pages[1] is second_page
    assert viewer._pages[1].canvas is second_canvas
    assert viewer._pages[1].toolbar is second_toolbar
    assert len(viewer.findChildren(FigureCanvasQTAgg)) == 2
    assert len(viewer.findChildren(NavigationToolbar2QT)) == 2
    assert viewer._pages[0].isVisible() is False
    assert viewer._pages[1].isVisible() is True


def test_resizing_does_not_resize_hidden_pages(qapp):
    viewer = pc._Viewer(make_collected_figures("", ""))
    viewer.show()
    qapp.processEvents()
    select(viewer, 1)
    select(viewer, 0)
    qapp.processEvents()
    hidden_page = viewer._pages[1]
    hidden_size = hidden_page.size()

    viewer.resize(1400, 900)
    qapp.processEvents()

    assert hidden_page.size() == hidden_size
    assert viewer._pages[0].size().width() > 0


def test_plot_list_is_on_the_right(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    list_x = viewer._tree.mapTo(viewer, QtCore.QPoint(0, 0)).x()
    plot_x = viewer._stack.mapTo(viewer, QtCore.QPoint(0, 0)).x()

    assert list_x > plot_x
    assert viewer._tree.indentation() == 8
    assert viewer._separator.line_width == 1


def test_plot_tree_uses_compact_selection_delegate(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))

    assert viewer._tree._style.objectName() == "fusion"
    assert isinstance(viewer._tree.itemDelegate(), pc._TreeItemDelegate)


def test_sidebar_can_be_resized_by_dragging_separator(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    handle = viewer._separator
    sidebar = viewer._tree.parentWidget()
    before = sidebar.width()

    assert handle.cursor().shape() == QtCore.Qt.CursorShape.SplitHCursor
    assert handle.width() > handle.line_width

    start = handle.rect().center()
    end = start - QtCore.QPoint(60, 0)
    QtTest.QTest.mousePress(
        handle, QtCore.Qt.MouseButton.LeftButton, pos=start
    )
    QtTest.QTest.mouseMove(handle, pos=end)
    QtTest.QTest.mouseRelease(
        handle, QtCore.Qt.MouseButton.LeftButton, pos=end
    )
    qapp.processEvents()

    assert sidebar.width() == before + 60


def test_figures_with_group_are_grouped_as_collapsible_items(qapp):
    figures = collect_figures(
        {"title": "A1", "group": "Alpha"},
        {"title": "B1", "group": "Beta"},
        {"title": "A2", "group": "Alpha"},
        {"title": "Loose"},
    )
    viewer = pc._Viewer(figures)
    tree = viewer._tree

    assert tree.topLevelItemCount() == 3
    alpha = tree.topLevelItem(0)
    beta = tree.topLevelItem(1)
    loose = tree.topLevelItem(2)
    assert alpha.text(0) == "Alpha"
    assert [alpha.child(index).text(0) for index in range(alpha.childCount())] == [
        "A1",
        "A2",
    ]
    assert not alpha.flags() & QtCore.Qt.ItemFlag.ItemIsSelectable
    assert beta.text(0) == "Beta"
    assert beta.childCount() == 1
    assert loose.text(0) == "Loose"
    assert viewer._plot_items[3] is loose

    alpha.setExpanded(False)
    assert alpha.isExpanded() is False
    alpha.setExpanded(True)
    assert alpha.isExpanded() is True


def test_auto_names_follow_description_axis_labels_title_fallback(qapp):
    figures = collect_figures(
        {
            "title": "T1",
            "xlabel": "Month",
            "ylabel": "Sales",
            "description": "Revenue",
            "group": "G",
        },
        {"title": "T2", "xlabel": "Month", "ylabel": "Sales"},
        {"title": "T3"},
        {},
    )
    viewer = pc._Viewer(figures)

    labels = [viewer._plot_items[index].text(0) for index in range(4)]

    assert labels == ["Revenue", "Sales vs Month", "T3", f"Figure {figures[3].number}"]
    assert [viewer._names.itemText(index) for index in range(viewer._names.count())] == [
        "Auto",
        "Description",
        "Y vs X",
        "Title",
    ]
    assert viewer._names.currentText() == "Auto"


def test_name_dropdown_changes_labels_without_rebuilding_pages_or_groups(qapp):
    figures = collect_figures(
        {
            "title": "T1",
            "xlabel": "X1",
            "ylabel": "Y1",
            "description": "D1",
            "group": "Group",
        },
        {"title": "T2", "xlabel": "X2", "ylabel": "Y2", "group": "Group"},
        {"title": "T3", "group": "Group"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    select(viewer, 1)
    qapp.processEvents()
    page = viewer._pages[1]
    group = viewer._tree.topLevelItem(0)
    group.setExpanded(False)

    viewer._names.setCurrentText("Title")
    qapp.processEvents()
    assert [viewer._plot_items[index].text(0) for index in range(3)] == [
        "T1",
        "T2",
        "T3",
    ]

    viewer._names.setCurrentText("Y vs X")
    qapp.processEvents()
    assert [viewer._plot_items[index].text(0) for index in range(3)] == [
        "Y1 vs X1",
        "Y2 vs X2",
        "T3",
    ]

    viewer._names.setCurrentText("Description")
    qapp.processEvents()
    assert [viewer._plot_items[index].text(0) for index in range(3)] == [
        "D1",
        "Y2 vs X2",
        "T3",
    ]

    viewer._names.setCurrentText("Auto")
    qapp.processEvents()
    assert viewer._pages[1] is page
    assert viewer._tree.topLevelItem(0) is group
    assert group.isExpanded() is False


def _contrast(first, second):
    def luminance(color):
        channels = [color.redF(), color.greenF(), color.blueF()]
        linear = [
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            for value in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_theme_follows_the_first_plot_background_only(qapp):
    figures = collect_figures(
        {"title": "First", "facecolor": "#f7f3e8"},
        {"title": "Second", "facecolor": "#101010"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    palette = viewer.palette()
    window = palette.color(QtGui.QPalette.ColorRole.Window).name()
    list_surface = palette.color(QtGui.QPalette.ColorRole.Base).name()
    control_surface = palette.color(QtGui.QPalette.ColorRole.Button).name()

    assert window == "#f7f3e8"
    assert list_surface != window
    assert control_surface != window
    assert control_surface != list_surface

    select(viewer, 1)
    qapp.processEvents()
    palette = viewer.palette()
    assert palette.color(QtGui.QPalette.ColorRole.Window).name() == window
    assert palette.color(QtGui.QPalette.ColorRole.Base).name() == list_surface
    assert palette.color(QtGui.QPalette.ColorRole.Button).name() == control_surface
    viewer.close()
    qapp.processEvents()


def test_theme_uses_readable_text_on_a_dark_first_plot(qapp):
    viewer = pc._Viewer(collect_figures({"facecolor": "#101820"}))
    palette = viewer.palette()
    window = palette.color(QtGui.QPalette.ColorRole.Window)
    text = palette.color(QtGui.QPalette.ColorRole.WindowText)
    highlight = palette.color(QtGui.QPalette.ColorRole.Highlight)
    selected = palette.color(QtGui.QPalette.ColorRole.HighlightedText)

    assert window.name() == "#101820"
    assert _contrast(window, text) >= 4.5
    assert _contrast(highlight, selected) >= 4.5


def test_closing_releases_visited_pages_and_figures(qapp):
    figures = make_collected_figures("", "")
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    page_ref = weakref.ref(viewer._pages[0])
    callbacks = viewer._pages[0].canvas.callbacks
    figure_refs = [weakref.ref(figure) for figure in figures]
    del figures

    viewer.close()
    qapp.processEvents()
    gc.collect()

    assert page_ref() is None
    assert all(ref() is None for ref in figure_refs)
    assert callbacks.callbacks == {}
    assert viewer._pages == {}
    assert viewer._plot_items == {}


def test_view_without_figures_returns_without_opening_a_window(qapp):
    windows_before = set(qapp.topLevelWidgets())

    pc.view()

    assert set(qapp.topLevelWidgets()) == windows_before


def test_view_runs_until_the_window_closes_and_returns(qapp):
    figure = make_figure("Shown")

    def close_viewer():
        for widget in qapp.topLevelWidgets():
            if isinstance(widget, pc._Viewer):
                widget.close()

    QtCore.QTimer.singleShot(0, close_viewer)
    pc.view()

    assert plt.get_fignums() == []
    assert figure.axes[0].get_title() == "Shown"
