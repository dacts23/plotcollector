import gc
import os
import subprocess
import sys
import warnings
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


def _contrast_ratio(first, second):
    def luminance(color):
        channels = [color.redF(), color.greenF(), color.blueF()]
        linear = [
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            for value in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_taking_figures_disposes_their_qt_pyplot_windows():
    script = """
import gc
import matplotlib.pyplot as plt
from PySide6 import QtCore, QtWidgets
from plotcollector import plotcollector as pc

for _ in range(2):
    plt.figure().add_subplot().plot([0, 1], [0, 1])

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
other = QtWidgets.QWidget()
other.deleteLater()
pc._take_figures()
assert other.objectName() == ""
app.processEvents()
QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
gc.collect()
try:
    other.objectName()
    other_deleted = False
except RuntimeError:
    other_deleted = True
assert other_deleted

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


def test_taken_figures_do_not_keep_dead_pyplot_widget_callbacks():
    script = """
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
from PySide6 import QtWidgets
from plotcollector import plotcollector as pc

figure = plt.figure()
figure.add_subplot().plot([0, 1], [0, 1])
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
errors = []
figure._canvas_callbacks.exception_handler = errors.append
figure._axobservers.exception_handler = errors.append
viewer = pc._Viewer(pc._take_figures())
viewer.show()
app.processEvents()
figure.canvas.callbacks.process(
    "motion_notify_event", MouseEvent("motion_notify_event", figure.canvas, 10, 10)
)
figure.add_subplot()
assert not errors, errors
viewer.close()
app.processEvents()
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


def test_dropdown_and_tree_show_a_visible_focus_indicator(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    for widget in (viewer._names, viewer._tree):
        viewer.setFocus()
        qapp.processEvents()
        unfocused = widget.grab().toImage()
        widget.setFocus()
        qapp.processEvents()
        focused = widget.grab().toImage()
        assert focused != unfocused


def test_disabled_toolbar_buttons_are_visually_dimmed(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    page = viewer._pages[0]
    buttons = {
        button.defaultAction().text(): button
        for button in page.toolbar.findChildren(QtWidgets.QToolButton)
        if button.defaultAction() is not None
    }
    back = buttons["Back"]
    pan = buttons["Pan"]

    assert not back.isEnabled()
    assert isinstance(back.graphicsEffect(), QtWidgets.QGraphicsOpacityEffect)
    assert back.graphicsEffect().opacity() < 1
    assert pan.graphicsEffect() is None

    back.defaultAction().setEnabled(True)
    qapp.processEvents()
    assert back.graphicsEffect() is None


def test_plot_canvas_shows_a_visible_focus_indicator(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas

    viewer._tree.setFocus()
    qapp.processEvents()
    unfocused = canvas.grab().toImage()
    canvas.setFocus()
    qapp.processEvents()
    focused = canvas.grab().toImage()

    assert focused != unfocused


def test_plot_toolbar_and_canvas_are_keyboard_accessible(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    page = viewer._pages[0]

    assert page.canvas.focusPolicy() != QtCore.Qt.FocusPolicy.NoFocus
    assert page.canvas.accessibleName()
    buttons = page.toolbar.findChildren(QtWidgets.QToolButton)
    assert buttons
    for button in buttons:
        assert button.focusPolicy() != QtCore.Qt.FocusPolicy.NoFocus
        assert button.accessibleName()


def test_fixed_theme_has_readable_text_and_control_contrast():
    colors = pc._theme_colors()
    for surface in ("base", "surface", "control", "hover", "highlight"):
        ratio = _contrast_ratio(colors["text"], colors[surface])
        assert ratio >= 4.5, (surface, round(ratio, 2))
    for token in ("border", "focus"):
        for surface in ("base", "surface", "control", "hover"):
            ratio = _contrast_ratio(colors[token], colors[surface])
            assert ratio >= 3.0, (token, surface, round(ratio, 2))


def test_list_rows_and_resize_handle_meet_minimum_target_sizes(qapp):
    figures = collect_figures(
        {"title": "First", "group": "Group"},
        {"title": "Second", "group": "Group"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()

    group = viewer._tree.topLevelItem(0)
    items = [group] + [group.child(index) for index in range(group.childCount())]
    for item in items:
        assert viewer._tree.visualItemRect(item).height() >= 24
    assert viewer._separator.width() >= 24
    assert viewer._separator.line_width == 1


def test_sidebar_resize_keeps_the_plot_area_usable(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    viewer._resize_sidebar(-2000)
    qapp.processEvents()
    assert viewer._stack.width() >= 460

    viewer.resize(300, 480)
    qapp.processEvents()
    assert viewer._stack.width() >= 460
    assert viewer.width() >= viewer._sidebar.width() + 460

    viewer._resize_sidebar(2000)
    qapp.processEvents()
    viewer.resize(300, 480)
    qapp.processEvents()
    assert viewer.width() == 180 + 460
    assert viewer._stack.width() >= 460


def test_sidebar_handle_is_keyboard_operable_and_named(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    handle = viewer._separator
    before = viewer._sidebar.width()

    assert handle.focusPolicy() != QtCore.Qt.FocusPolicy.NoFocus
    assert handle.accessibleName()
    assert "Left" in handle.accessibleDescription()

    handle.setFocus()
    QtTest.QTest.keyClick(handle, QtCore.Qt.Key.Key_Left)
    qapp.processEvents()
    assert viewer._sidebar.width() == before + 16

    QtTest.QTest.keyClick(handle, QtCore.Qt.Key.Key_Right)
    qapp.processEvents()
    assert viewer._sidebar.width() == before
    assert str(before) in handle.accessibleDescription()

    focused = handle.grab().toImage()
    middle = handle.height() // 2
    assert focused.pixelColor(handle.width() - 1, middle).name() == handle._focus_color.name()


def test_naming_dropdown_has_an_accessible_label(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    label = next(
        label
        for label in viewer.findChildren(QtWidgets.QLabel)
        if label.text() == "Plot names"
    )

    assert label.buddy() is viewer._names
    assert viewer._names.accessibleName() == "Plot names"


def test_plot_items_show_and_update_full_name_tooltips(qapp):
    long_title = "A very long plot title that will not fit in the narrow sidebar"
    figures = collect_figures({"title": long_title, "description": "Initial name"})
    viewer = pc._Viewer(figures)
    item = viewer._plot_items[0]

    assert item.toolTip(0) == "Initial name"

    viewer._names.setCurrentText("Title")
    qapp.processEvents()
    assert item.toolTip(0) == long_title
    assert item.text(0) == long_title


def test_scrollbar_uses_the_app_theme_colors(qapp):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        figures = collect_figures(
            *[{"title": f"Plot {index}"} for index in range(30)]
        )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    border = viewer._theme_colors["border"].name()

    assert tree.verticalScrollBar().isVisible()
    image = tree.grab().toImage()
    colors = {
        image.pixelColor(x, y).name()
        for y in range(10, tree.height() - 10)
        for x in range(tree.width() - 11, tree.width() - 3)
    }
    assert border in colors


def test_groups_can_be_toggled_with_the_keyboard(qapp):
    figures = collect_figures(
        {"title": "First", "group": "Group"},
        {"title": "Second", "group": "Group"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    group = tree.topLevelItem(0)
    group.setExpanded(True)
    tree.setFocus()
    tree.setCurrentItem(group)
    qapp.processEvents()

    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Left)
    qapp.processEvents()
    assert not group.isExpanded()

    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Right)
    qapp.processEvents()
    assert group.isExpanded()

    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Space)
    qapp.processEvents()
    assert not group.isExpanded()


def test_clicking_group_row_toggles_it(qapp):
    figures = collect_figures(
        {"title": "First", "group": "Group"},
        {"title": "Second", "group": "Group"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    group = tree.topLevelItem(0)
    center = tree.visualItemRect(group).center()
    initial = group.isExpanded()

    QtTest.QTest.mouseClick(
        tree.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=center
    )
    qapp.processEvents()
    assert group.isExpanded() is not initial

    QtTest.QTest.mouseClick(
        tree.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=center
    )
    qapp.processEvents()
    assert group.isExpanded() is initial

    before_double_click = group.isExpanded()
    QtTest.QTest.mouseClick(
        tree.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=center
    )
    QtTest.QTest.mouseDClick(
        tree.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=center
    )
    qapp.processEvents()
    assert group.isExpanded() is not before_double_click


def test_group_headers_are_bold_while_plot_names_are_not(qapp):
    figures = collect_figures({"title": "First", "group": "Group"})
    viewer = pc._Viewer(figures)
    group = viewer._tree.topLevelItem(0)
    plot = viewer._plot_items[0]

    assert group.font(0).bold()
    assert not plot.font(0).bold()


def test_group_headers_have_full_name_tooltips(qapp):
    group_name = "A very long group name that will be truncated in the list"
    viewer = pc._Viewer(collect_figures({"title": "First", "group": group_name}))
    group = viewer._tree.topLevelItem(0)

    assert group.toolTip(0) == group_name


def test_naming_dropdown_explains_modes_and_fallbacks(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    names = viewer._names
    tips = [
        names.itemData(index, QtCore.Qt.ItemDataRole.ToolTipRole)
        for index in range(names.count())
    ]

    assert names.toolTip()
    assert names.accessibleDescription()
    assert all(tips)
    assert "description" in tips[0].lower()
    assert "title" in tips[0].lower()
    assert "Auto" in tips[1]


def test_double_clicking_separator_resets_sidebar_width(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    viewer._resize_sidebar(-80)
    qapp.processEvents()
    assert viewer._sidebar.width() == 320
    handle = viewer._separator

    QtTest.QTest.mouseDClick(
        handle, QtCore.Qt.MouseButton.LeftButton, pos=handle.rect().center()
    )
    qapp.processEvents()

    assert viewer._sidebar.width() == 240
    assert "Double-click" in handle.accessibleDescription()


def test_sidebar_handle_emphasizes_on_hover(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    viewer._tree.setFocus()
    qapp.processEvents()
    handle = viewer._separator
    normal = handle.grab().toImage()

    QtWidgets.QApplication.sendEvent(handle, QtCore.QEvent(QtCore.QEvent.Type.Enter))
    qapp.processEvents()
    hovered = handle.grab().toImage()
    assert hovered != normal

    QtWidgets.QApplication.sendEvent(handle, QtCore.QEvent(QtCore.QEvent.Type.Leave))
    qapp.processEvents()
    assert handle.grab().toImage() == normal


def test_tree_selection_is_a_plain_full_width_bar_and_hover_is_styled(qapp):
    figures = collect_figures(
        {"title": "First", "group": "Group"},
        {"title": "Second", "group": "Group"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    tree.setFocus()
    qapp.processEvents()
    selected_rect = tree.visualItemRect(viewer._plot_items[0])
    selected_image = tree.viewport().grab().toImage()
    highlight = viewer._theme_colors["highlight"].name()
    hover = viewer._theme_colors["hover"].name()
    y = selected_rect.center().y()
    for x in (2, selected_rect.left() + 2, tree.viewport().width() - 3):
        assert selected_image.pixelColor(x, y).name() == highlight
    assert "QTreeWidget::item:hover" in viewer.styleSheet()
    assert f"background-color: {hover};" in viewer.styleSheet()


def test_separator_hairline_sits_at_the_plot_edge(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    handle = viewer._separator
    image = handle.grab().toImage()
    border = viewer._theme_colors["border"].name()

    assert handle.geometry().right() + 1 == viewer._sidebar.x()
    assert viewer._tree.x() == 8
    assert image.pixelColor(handle.width() - 1, image.height() // 2).name() == border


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
    assert alpha.text(0).endswith("Alpha")
    assert alpha.text(0)[0] in ("▸", "▾")
    assert [alpha.child(index).text(0) for index in range(alpha.childCount())] == [
        "A1",
        "A2",
    ]
    assert not alpha.flags() & QtCore.Qt.ItemFlag.ItemIsSelectable
    assert beta.text(0).endswith("Beta")
    assert beta.childCount() == 1
    assert loose.text(0) == "Loose"
    assert viewer._plot_items[3] is loose

    alpha.setExpanded(False)
    assert alpha.isExpanded() is False
    assert alpha.text(0).startswith("▸")
    alpha.setExpanded(True)
    assert alpha.isExpanded() is True
    assert alpha.text(0).startswith("▾")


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


def test_theme_is_constant_and_not_flat_white(qapp):
    dark = pc._Viewer(collect_figures({"facecolor": "#101820"}))
    light = pc._Viewer(collect_figures({"facecolor": "#ffffff"}))
    roles = (
        QtGui.QPalette.ColorRole.Window,
        QtGui.QPalette.ColorRole.Base,
        QtGui.QPalette.ColorRole.Button,
        QtGui.QPalette.ColorRole.Text,
        QtGui.QPalette.ColorRole.Highlight,
        QtGui.QPalette.ColorRole.HighlightedText,
    )
    for role in roles:
        assert dark.palette().color(role) == light.palette().color(role)
    window = dark.palette().color(QtGui.QPalette.ColorRole.Window)
    assert window.name() != "#ffffff"
    assert window.lightness() < 250
    dark.close()
    light.close()
    qapp.processEvents()


def test_toolbar_has_a_hairline_separator_above_the_figure(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    toolbar = viewer._pages[0].toolbar
    border = viewer._theme_colors["border"].name()
    image = toolbar.grab().toImage()
    bottom_row = {
        image.pixelColor(x, image.height() - 1).name()
        for x in range(10, image.width() - 10)
    }
    assert border in bottom_row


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


def test_view_returns_when_viewer_closes_even_with_another_window_open(qapp):
    other = QtWidgets.QWidget()
    other.show()
    qapp.processEvents()
    figure = make_figure("Shown")
    watchdog_fired = []

    def close_viewer():
        for widget in qapp.topLevelWidgets():
            if isinstance(widget, pc._Viewer):
                widget.close()

    def fire_watchdog():
        watchdog_fired.append(True)
        qapp.quit()

    watchdog = QtCore.QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(fire_watchdog)
    watchdog.start(1000)
    QtCore.QTimer.singleShot(50, close_viewer)
    try:
        pc.view()
        watchdog.stop()
        assert watchdog_fired == []
    finally:
        watchdog.stop()
        other.close()
        qapp.processEvents()

    assert plt.get_fignums() == []
    assert figure.axes[0].get_title() == "Shown"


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
