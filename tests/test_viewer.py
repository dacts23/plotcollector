import gc
import importlib.util
import os
import subprocess
import sys
import tempfile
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
from plotcollector.theme import THEMES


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
from plotcollector.theme import THEMES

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
from plotcollector.theme import THEMES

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


def test_take_figures_accepts_non_qt_pyplot_windows():
    figure = make_figure("From another backend")
    figure.canvas.manager.window = object()

    taken = pc._take_figures()

    assert taken == [figure]
    assert figure.axes[0].get_title() == "From another backend"
    assert plt.get_fignums() == []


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
    assert viewer._tree.indentation() == 14
    assert viewer._separator.line_width == 1


def test_dropdown_and_search_show_a_visible_focus_indicator(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    # Search input keeps a subtle focus border; tab strip buttons stay free of box highlights.
    viewer.setFocus()
    qapp.processEvents()
    unfocused = viewer._search_box.grab().toImage()
    viewer._search_input.setFocus()
    qapp.processEvents()
    focused = viewer._search_box.grab().toImage()
    assert focused != unfocused

    viewer.setFocus()
    qapp.processEvents()
    seg = viewer._names.buttons()[0]
    seg_unfocused = seg.grab().toImage()
    seg.setFocus()
    qapp.processEvents()
    assert seg.grab().toImage() == seg_unfocused


def test_disabled_toolbar_buttons_are_visually_dimmed(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    back = viewer._btn_back
    pan = viewer._btn_pan

    assert not back.isEnabled()
    assert isinstance(back.graphicsEffect(), QtWidgets.QGraphicsOpacityEffect)
    assert back.graphicsEffect().opacity() < 1
    assert pan.graphicsEffect() is None

    back.setEnabled(True)
    qapp.processEvents()
    assert back.graphicsEffect() is None


def test_toolbar_save_writes_the_displayed_figure(qapp, monkeypatch):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    temp = tempfile.NamedTemporaryFile(
        dir=os.path.dirname(__file__), suffix=".png", delete=False
    )
    target = temp.name
    temp.close()
    os.remove(target)
    try:
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            lambda *args, **kwargs: (target, "PNG (*.png)"),
        )

        viewer._btn_save.click()
        qapp.processEvents()
        with open(target, "rb") as saved:
            signature = saved.read(8)
    finally:
        viewer.close()
        if os.path.exists(target):
            os.remove(target)

    assert signature == b"\x89PNG\r\n\x1a\n"


def test_plot_canvas_does_not_draw_a_focus_outline(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    before = canvas.grab().toImage()

    viewer._tree.setFocus()
    qapp.processEvents()
    QtTest.QTest.mouseClick(
        canvas,
        QtCore.Qt.MouseButton.LeftButton,
        pos=canvas.rect().center(),
    )
    qapp.processEvents()
    assert canvas.hasFocus()

    assert canvas.grab().toImage() == before
    viewer.close()
    qapp.processEvents()


def test_plot_toolbar_and_canvas_are_keyboard_accessible(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    page = viewer._pages[0]

    assert page.canvas.focusPolicy() != QtCore.Qt.FocusPolicy.NoFocus
    assert page.canvas.accessibleName()
    buttons = viewer._toolbar.findChildren(QtWidgets.QToolButton)
    assert buttons
    for button in buttons:
        assert button.focusPolicy() != QtCore.Qt.FocusPolicy.NoFocus
        assert button.accessibleName()


def test_fixed_theme_has_readable_text_and_control_contrast():
    for theme_name, tokens in THEMES.items():
        text_primary = QtGui.QColor(tokens["text_primary"])
        for surface in (
            "app_bg",
            "toolbar_bg",
            "card_bg",
            "sidebar_bg",
            "surface_subtle",
            "hover_bg",
            "plot_hover_bg",
            "plot_selected_bg",
        ):
            ratio = _contrast_ratio(text_primary, QtGui.QColor(tokens[surface]))
            assert ratio >= 4.5, (theme_name, surface, round(ratio, 2))
        accent_ratio = _contrast_ratio(
            QtGui.QColor(tokens["accent"]), QtGui.QColor(tokens["accent_soft"])
        )
        assert accent_ratio >= 4.5, (theme_name, "accent_soft", round(accent_ratio, 2))
        focus = QtGui.QColor(tokens["focus_blue"])
        for surface in (
            "app_bg",
            "toolbar_bg",
            "card_bg",
            "sidebar_bg",
            "surface_subtle",
            "hover_bg",
        ):
            ratio = _contrast_ratio(focus, QtGui.QColor(tokens[surface]))
            assert ratio >= 3.0, (theme_name, "focus_blue", surface, round(ratio, 2))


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
    assert viewer.width() == pc._SIDEBAR_MIN_WIDTH + pc._STAGE_MIN_WIDTH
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

    assert viewer._names.accessibleName() == "Plot names"
    assert viewer._names.accessibleDescription()
    assert all(btn.accessibleName() for btn in viewer._names.buttons())


def test_plot_items_show_and_update_full_name_tooltips(qapp):
    long_title = "A very long plot title that will not fit in the narrow sidebar"
    figures = collect_figures({"title": long_title, "description": "Initial name"})
    viewer = pc._Viewer(figures)
    item = viewer._plot_items[0]

    assert item.toolTip(0) == "Initial name"

    viewer._names.set_value("Title")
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
    handle_color = viewer._theme_colors["border_strong"].name()

    assert tree.verticalScrollBar().isVisible()
    image = tree.grab().toImage()
    colors = {
        image.pixelColor(x, y).name()
        for y in range(10, tree.height() - 10)
        for x in range(tree.width() - 12, tree.width() - 1)
    }
    assert handle_color in colors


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


def test_keyboard_arrows_skip_group_headers(qapp):
    figures = collect_figures(
        {"title": "A1", "group": "Alpha"},
        {"title": "A2", "group": "Alpha"},
        {"title": "B1", "group": "Beta"},
        {"title": "B2", "group": "Beta"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    beta = tree.topLevelItem(1)
    beta.setExpanded(True)
    select(viewer, 1)
    tree.setFocus()
    qapp.processEvents()

    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Down)
    qapp.processEvents()
    assert viewer._current_index == 2
    assert tree.currentItem() is viewer._plot_items[2]

    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Up)
    qapp.processEvents()
    assert viewer._current_index == 1
    assert tree.currentItem() is viewer._plot_items[1]

    beta.setExpanded(False)
    qapp.processEvents()
    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Down)
    qapp.processEvents()
    assert viewer._current_index == 2
    assert beta.isExpanded() is True

    select(viewer, 3)
    tree.setFocus()
    qapp.processEvents()
    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Down)
    qapp.processEvents()
    assert viewer._current_index == 3
    assert tree.currentItem() is viewer._plot_items[3]
    viewer.close()
    qapp.processEvents()


def test_arrow_keys_recover_when_search_hides_current_plot(qapp):
    figures = collect_figures(
        {"title": "Alpha One", "group": "Alpha"},
        {"title": "Beta Plot", "group": "Beta"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    select(viewer, 1)
    viewer._search_input.setText("alpha")
    qapp.processEvents()
    assert tree.currentItem().isHidden()

    tree.setFocus()
    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Down)
    qapp.processEvents()
    assert viewer._current_index == 0
    assert tree.currentItem() is viewer._plot_items[0]
    assert not tree.currentItem().isHidden()

    select(viewer, 1)
    qapp.processEvents()
    assert tree.currentItem().isHidden()
    tree.setFocus()
    QtTest.QTest.keyClick(tree, QtCore.Qt.Key.Key_Up)
    qapp.processEvents()
    assert viewer._current_index == 0
    viewer.close()
    qapp.processEvents()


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


def test_plot_groups_toggle_button_collapses_and_expands_all_groups(qapp):
    figures = collect_figures(
        {"title": "A1", "group": "Alpha"},
        {"title": "A2", "group": "Alpha"},
        {"title": "B1", "group": "Beta"},
        {"title": "B2", "group": "Beta"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    tree = viewer._tree
    alpha = tree.topLevelItem(0)
    beta = tree.topLevelItem(1)
    button = viewer._groups_toggle
    assert button.isVisible()
    assert button.accessibleName()
    assert button.toolTip()
    assert alpha.isExpanded() is True
    assert beta.isExpanded() is False
    assert button.text() == "Collapse all"

    button.click()
    qapp.processEvents()
    assert alpha.isExpanded() is False
    assert beta.isExpanded() is False
    assert button.text() == "Expand all"

    button.click()
    qapp.processEvents()
    assert alpha.isExpanded() is True
    assert beta.isExpanded() is True
    assert button.text() == "Collapse all"

    alpha.setExpanded(False)
    qapp.processEvents()
    assert button.text() == "Collapse all"
    button.click()
    qapp.processEvents()
    assert alpha.isExpanded() is False
    assert beta.isExpanded() is False
    assert button.text() == "Expand all"
    viewer.close()
    qapp.processEvents()


def test_plot_groups_toggle_is_hidden_when_there_are_no_groups(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    assert viewer._plots_header.isVisible() is True
    assert viewer._groups_toggle.isVisible() is False
    assert viewer._plot_counter.text() == "1 / 2"
    viewer._btn_next_plot.click()
    qapp.processEvents()
    assert viewer._plot_counter.text() == "2 / 2"
    viewer._btn_prev_plot.click()
    qapp.processEvents()
    assert viewer._plot_counter.text() == "1 / 2"

    viewer._search_input.setText("zzz-no-match")
    qapp.processEvents()
    assert viewer._empty_lbl.isVisible() is True
    assert viewer._tree.isVisible() is False
    assert viewer._plot_counter.text() == "0 / 0"
    viewer._search_input.setText("")
    qapp.processEvents()
    assert viewer._empty_lbl.isVisible() is False
    assert viewer._tree.isVisible() is True
    assert viewer._plot_counter.text() == "1 / 2"
    viewer.close()
    qapp.processEvents()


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
    tips = [button.toolTip() for button in names.buttons()]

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


def test_tree_delegate_uses_minimal_neutral_selection(qapp):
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
    sidebar_bg = viewer._theme_colors["sidebar_bg"].name()
    hover_bg = viewer._theme_colors["plot_hover_bg"].name()
    border = viewer._theme_colors["border"].name()
    text_primary = viewer._theme_colors["text_primary"].name()
    y = selected_rect.center().y()
    # Selected row has no background highlight fill — matches sidebar canvas.
    assert selected_image.pixelColor(selected_rect.right() - 6, y).name() == sidebar_bg
    # Selected bar sits strictly inside item rect with light guide above/below (no dark tail).
    bar_x = selected_rect.left() + 1
    assert selected_image.pixelColor(bar_x, y).name() == text_primary
    assert selected_image.pixelColor(bar_x + 1, y).name() == text_primary
    assert selected_image.pixelColor(bar_x, selected_rect.top() + 2).name() == border
    assert selected_image.pixelColor(bar_x + 1, selected_rect.top() + 2).name() == sidebar_bg
    # Selected row keeps normal font weight (never bold).
    assert viewer._tree_delegate._plot_font.weight() == QtGui.QFont.Weight.Normal

    # Unselected hovered row gets a subtle neutral hover highlight.
    hovered_rect = tree.visualItemRect(viewer._plot_items[1])
    hover_pos = hovered_rect.center()
    hover_event = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseMove,
        QtCore.QPointF(hover_pos),
        QtCore.QPointF(tree.viewport().mapToGlobal(hover_pos)),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(tree.viewport(), hover_event)
    qapp.processEvents()
    hovered_image = tree.viewport().grab().toImage()
    hover_y = hovered_rect.center().y()
    assert hovered_image.pixelColor(hovered_rect.right() - 6, hover_y).name() == hover_bg

    # No focus box highlight around the plot list itself or the Collapse all button.
    viewer.setFocus()
    qapp.processEvents()
    unfocused = tree.grab().toImage()
    tree.setFocus()
    qapp.processEvents()
    assert tree.grab().toImage() == unfocused

    viewer.setFocus()
    qapp.processEvents()
    toggle_unfocused = viewer._groups_toggle.grab().toImage()
    viewer._groups_toggle.setFocus()
    qapp.processEvents()
    assert viewer._groups_toggle.grab().toImage() == toggle_unfocused
    viewer.close()
    qapp.processEvents()


def test_separator_hairline_sits_at_the_plot_edge(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    handle = viewer._separator
    image = handle.grab().toImage()
    border = viewer._theme_colors["border"].name()

    assert handle.geometry().right() + 1 == viewer._sidebar.x()
    assert viewer._tree.x() == 10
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


def test_sidebar_drag_defers_canvas_redraw_until_release(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()
    draws = []
    original_draw = canvas.draw
    canvas.draw = lambda *args, **kwargs: (
        draws.append(1),
        original_draw(*args, **kwargs),
    )[1]
    handle = viewer._separator
    start = handle.rect().center()
    end = start - QtCore.QPoint(30, 0)

    QtTest.QTest.mousePress(
        handle, QtCore.Qt.MouseButton.LeftButton, pos=start
    )
    QtTest.QTest.mouseMove(handle, pos=end)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._RESIZE_DEBOUNCE_MS + 60)
    qapp.processEvents()
    assert draws == []

    QtTest.QTest.mouseRelease(
        handle, QtCore.Qt.MouseButton.LeftButton, pos=end
    )
    QtTest.QTest.qWait(10)
    qapp.processEvents()
    assert len(draws) == 1


def test_hiding_sidebar_mid_drag_releases_resize_hold(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()
    draws = []
    original_draw = canvas.draw
    canvas.draw = lambda *args, **kwargs: (
        draws.append(1),
        original_draw(*args, **kwargs),
    )[1]
    handle = viewer._separator
    start = handle.rect().center()
    end = start - QtCore.QPoint(30, 0)

    QtTest.QTest.mousePress(
        handle, QtCore.Qt.MouseButton.LeftButton, pos=start
    )
    QtTest.QTest.mouseMove(handle, pos=end)
    qapp.processEvents()
    viewer._toggle_sidebar()
    qapp.processEvents()

    assert viewer._resize_held is False
    viewer.resize(1200, 760)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._RESIZE_DEBOUNCE_MS + 40)
    qapp.processEvents()
    assert draws
    assert canvas._resize_snapshot is None
    viewer.close()
    qapp.processEvents()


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
    assert alpha.data(0, pc._ROLE_COUNT) == 2
    assert [alpha.child(index).text(0) for index in range(alpha.childCount())] == [
        "A1",
        "A2",
    ]
    assert not alpha.flags() & QtCore.Qt.ItemFlag.ItemIsSelectable
    assert beta.text(0) == "Beta"
    assert beta.data(0, pc._ROLE_COUNT) == 1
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
    assert viewer._names.modes() == ("Auto", "Description", "Y vs X", "Title")
    assert viewer._names.current_value() == "Auto"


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

    viewer._names.set_value("Title")
    qapp.processEvents()
    assert [viewer._plot_items[index].text(0) for index in range(3)] == [
        "T1",
        "T2",
        "T3",
    ]

    viewer._names.set_value("Y vs X")
    qapp.processEvents()
    assert [viewer._plot_items[index].text(0) for index in range(3)] == [
        "Y1 vs X1",
        "Y2 vs X2",
        "T3",
    ]

    viewer._names.set_value("Description")
    qapp.processEvents()
    assert [viewer._plot_items[index].text(0) for index in range(3)] == [
        "D1",
        "Y2 vs X2",
        "T3",
    ]

    viewer._names.set_value("Auto")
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
    toolbar = viewer._toolbar
    border = viewer._theme_colors["border"].name()
    image = toolbar.grab().toImage()
    bottom_row = {
        image.pixelColor(x, image.height() - 1).name()
        for x in range(10, image.width() - 10)
    }
    assert border in bottom_row
    assert viewer._toolbar.height() == 36


def test_top_toolbar_pan_zoom_and_page_state_sync(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    viewer._btn_pan.click()
    qapp.processEvents()
    assert viewer._btn_pan.isChecked() is True
    assert viewer._btn_zoom.isChecked() is False
    assert viewer._pages[0].toolbar._actions["pan"].isChecked() is True

    viewer._btn_zoom.click()
    qapp.processEvents()
    assert viewer._btn_pan.isChecked() is False
    assert viewer._btn_zoom.isChecked() is True
    assert viewer._pages[0].toolbar._actions["zoom"].isChecked() is True

    select(viewer, 1)
    qapp.processEvents()
    assert viewer._btn_pan.isChecked() is False
    assert viewer._btn_zoom.isChecked() is False

    select(viewer, 0)
    qapp.processEvents()
    assert viewer._btn_zoom.isChecked() is True

    ax = viewer._pages[0].canvas.figure.axes[0]
    original_xlim = ax.get_xlim()
    tb = viewer._pages[0].toolbar
    tb.push_current()
    ax.set_xlim(0.2, 0.8)
    tb.push_current()
    qapp.processEvents()
    assert viewer._btn_back.isEnabled() is True
    assert viewer._btn_forward.isEnabled() is False

    viewer._btn_back.click()
    qapp.processEvents()
    assert viewer._btn_forward.isEnabled() is True
    assert ax.get_xlim() == pytest.approx(original_xlim)

    viewer._btn_forward.click()
    qapp.processEvents()
    assert ax.get_xlim() == pytest.approx((0.2, 0.8))

    viewer._btn_home.click()
    qapp.processEvents()
    assert ax.get_xlim() == pytest.approx(original_xlim)


def test_live_coordinate_readout_tracks_active_canvas(qapp):
    from matplotlib.backend_bases import MouseEvent

    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    page0 = viewer._pages[0]
    ax0 = page0.canvas.figure.axes[0]
    inside = MouseEvent("motion_notify_event", page0.canvas, 100, 100)
    inside.inaxes = ax0
    inside.xdata = 0.67
    inside.ydata = 0.000497
    page0.canvas.callbacks.process("motion_notify_event", inside)
    expected = ax0.format_coord(inside.xdata, inside.ydata).strip()
    assert viewer._coord_lbl.text() == expected
    assert "0.0005" in viewer._coord_lbl.text()

    outside = MouseEvent("motion_notify_event", page0.canvas, 0, 0)
    outside.inaxes = None
    page0.canvas.callbacks.process("motion_notify_event", outside)
    assert viewer._coord_lbl.text() == "(x, y) = — , —"

    page0.canvas.callbacks.process("motion_notify_event", inside)
    select(viewer, 1)
    qapp.processEvents()
    assert viewer._coord_lbl.text() == "(x, y) = — , —"

    page0.canvas.callbacks.process("motion_notify_event", inside)
    assert viewer._coord_lbl.text() == "(x, y) = — , —"


def test_coordinate_readout_is_plain_text_on_the_toolbar(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    toolbar = viewer._toolbar
    label = viewer._coord_lbl
    rect = label.geometry()
    image = toolbar.grab().toImage()
    toolbar_bg = viewer._theme_colors["toolbar_bg"].name()
    corners = (
        rect.topLeft() + QtCore.QPoint(1, 1),
        rect.topRight() + QtCore.QPoint(-1, 1),
        rect.bottomLeft() + QtCore.QPoint(1, -1),
        rect.bottomRight() + QtCore.QPoint(-1, -1),
    )

    assert label.parentWidget() is toolbar
    assert {
        image.pixelColor(point).name() for point in corners
    } == {toolbar_bg}
    viewer.close()
    qapp.processEvents()


def test_live_search_filters_groups_and_loose_items(qapp):
    figures = collect_figures(
        {"title": "Alpha One", "description": "lookup", "group": "Group A"},
        {"title": "Alpha Two", "xlabel": "time", "ylabel": "err", "group": "Group A"},
        {"title": "Beta Plot", "group": "Group B"},
        {"title": "Loose Signal"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    group_a = viewer._tree.topLevelItem(0)
    group_b = viewer._tree.topLevelItem(1)
    loose = viewer._tree.topLevelItem(2)
    group_b.setExpanded(False)

    viewer._search_input.setText("beta")
    qapp.processEvents()
    assert group_a.isHidden() is True
    assert group_b.isHidden() is False
    assert group_b.isExpanded() is True
    assert loose.isHidden() is True

    viewer._search_input.setText("err vs time")
    qapp.processEvents()
    assert group_a.isHidden() is False
    assert group_a.child(0).isHidden() is True
    assert group_a.child(1).isHidden() is False
    assert group_b.isHidden() is True

    viewer._search_input.setText("group b")
    qapp.processEvents()
    assert group_a.isHidden() is True
    assert group_b.isHidden() is False
    assert group_b.child(0).isHidden() is False

    viewer._search_input.clear()
    qapp.processEvents()
    assert group_a.isHidden() is False
    assert group_b.isHidden() is False
    assert loose.isHidden() is False


def test_theme_toggle_updates_chrome_without_modifying_figures(qapp):
    fig1 = make_figure("First")
    ax1 = fig1.axes[0]
    ax1.legend(["Series A"])
    fig1.suptitle("Keep me untouched")
    fig2 = make_figure("Second")
    before = {
        "fig_fc": fig1.patch.get_facecolor(),
        "ax_fc": ax1.get_facecolor(),
        "top_vis": ax1.spines["top"].get_visible(),
        "right_vis": ax1.spines["right"].get_visible(),
        "left_ec": ax1.spines["left"].get_edgecolor(),
        "legend_fc": ax1.get_legend().get_frame().get_facecolor(),
        "suptitle_vis": fig1._suptitle.get_visible(),
    }
    fig2_fc = fig2.patch.get_facecolor()

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()

    assert viewer._theme == "light"
    assert viewer._tree_delegate.theme_name == "light"
    light_bg = viewer._theme_colors["app_bg"].name()

    viewer._toggle_theme()
    qapp.processEvents()
    assert viewer._theme == "dark"
    assert viewer._tree_delegate.theme_name == "dark"
    assert viewer._theme_colors["app_bg"].name() != light_bg

    select(viewer, 1)
    qapp.processEvents()
    viewer._btn_theme.click()
    qapp.processEvents()
    assert viewer._theme == "light"
    assert viewer._theme_colors["app_bg"].name() == light_bg

    assert fig1.patch.get_facecolor() == before["fig_fc"]
    assert ax1.get_facecolor() == before["ax_fc"]
    assert ax1.spines["top"].get_visible() == before["top_vis"]
    assert ax1.spines["right"].get_visible() == before["right_vis"]
    assert ax1.spines["left"].get_edgecolor() == before["left_ec"]
    assert ax1.get_legend().get_frame().get_facecolor() == before["legend_fc"]
    assert fig1._suptitle.get_visible() == before["suptitle_vis"]
    assert fig2.patch.get_facecolor() == fig2_fc


def test_sidebar_toggle_and_focus_search_shortcuts(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()

    shortcuts = {
        shortcut.key().toString(): shortcut
        for shortcut in viewer.findChildren(QtGui.QShortcut)
    }
    assert {"Ctrl+B", "Ctrl+F", "Ctrl+T"}.issubset(shortcuts)

    assert viewer._sidebar.isVisible() is True
    assert viewer._separator.isVisible() is True

    shortcuts["Ctrl+B"].activated.emit()
    qapp.processEvents()
    assert viewer._sidebar.isVisible() is False
    assert viewer._separator.isVisible() is False
    assert viewer._btn_sidebar.isChecked() is False

    shortcuts["Ctrl+F"].activated.emit()
    qapp.processEvents()
    assert viewer._sidebar.isVisible() is True
    assert viewer._separator.isVisible() is True
    assert viewer._btn_sidebar.isChecked() is True
    assert viewer._search_input.hasFocus() is True

    assert viewer._theme == "light"
    shortcuts["Ctrl+T"].activated.emit()
    qapp.processEvents()
    assert viewer._theme == "dark"


def test_inline_label_icons_keep_hidpi_dpr(qapp):
    from plotcollector.theme import make_svg_pixmap

    pm = make_svg_pixmap("sidebar", "#64748B", 13)
    assert pm.size() == QtCore.QSize(26, 26)
    assert pm.devicePixelRatio() == 2
    search_pm = make_svg_pixmap("search", "#64748B", 14)
    assert search_pm.size() == QtCore.QSize(28, 28)
    assert search_pm.devicePixelRatio() == 2


def test_rapid_resizing_debounces_expensive_canvas_draws(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()

    draws = []
    original_draw = canvas.draw

    def counted_draw(*args, **kwargs):
        draws.append(1)
        return original_draw(*args, **kwargs)

    canvas.draw = counted_draw
    for width in range(1000, 1200, 20):
        viewer.resize(width, 760)
        qapp.processEvents()
        canvas.grab()
    assert draws == []

    QtTest.QTest.qWait(pc._RESIZE_DEBOUNCE_MS + 40)
    qapp.processEvents()
    assert len(draws) == 1
    assert canvas._resize_snapshot is None


def test_canvas_repaints_without_recopying_the_renderer_buffer(qapp, monkeypatch):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()
    expected = canvas.grab().toImage()

    def fail_copy(*args, **kwargs):
        raise AssertionError("paint copied the renderer buffer")

    monkeypatch.setattr(canvas, "copy_from_bbox", fail_copy)

    assert canvas.grab().toImage() == expected


def test_canvas_paint_runs_matplotlib_overlay_callback(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()
    overlay = QtGui.QColor("#123456")
    canvas._draw_rect_callback = lambda painter: painter.fillRect(
        QtCore.QRect(10, 10, 20, 20), overlay
    )

    assert canvas.grab().toImage().pixelColor(15, 15).name() == "#123456"


def test_transparent_figure_paints_over_the_normal_canvas_background(qapp):
    transparent = plt.figure()
    transparent.patch.set_alpha(0)
    opaque = plt.figure()
    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    transparent_canvas = viewer._pages[0].canvas
    transparent_canvas.draw()
    qapp.processEvents()
    transparent_color = (
        transparent_canvas.grab().toImage().pixelColor(5, 5).name()
    )

    select(viewer, 1)
    qapp.processEvents()
    opaque_canvas = viewer._pages[1].canvas
    opaque_canvas.draw()
    qapp.processEvents()
    opaque_color = opaque_canvas.grab().toImage().pixelColor(5, 5).name()

    assert transparent_color == opaque_color
    viewer.close()
    qapp.processEvents()


def test_resize_preview_uses_fast_pixel_scaling(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    snapshot = QtGui.QImage(64, 64, QtGui.QImage.Format.Format_RGBA8888)
    painter = QtGui.QPainter(snapshot)
    for y in range(64):
        for x in range(64):
            color = QtGui.QColor("#ffffff" if (x + y) % 2 else "#000000")
            painter.fillRect(x, y, 1, 1, color)
    painter.end()
    canvas._resize_snapshot = snapshot

    image = canvas.grab().toImage()
    colors = {
        image.pixelColor(x, y).name()
        for x in range(20, image.width() - 20, 13)
        for y in range(20, image.height() - 20, 13)
    }

    assert colors <= {"#000000", "#ffffff"}


def test_next_visible_plot_prefetches_during_idle(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second", "Third"))
    viewer.show()
    qapp.processEvents()
    assert list(viewer._pages) == [0]

    select(viewer, 1)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()

    assert set(viewer._pages) == {0, 1, 2}
    prefetched = viewer._pages[2]
    assert not prefetched.isVisible()
    assert hasattr(prefetched.canvas, "renderer")
    draws = []
    original_draw = prefetched.canvas.draw
    prefetched.canvas.draw = lambda *args, **kwargs: (
        draws.append(1),
        original_draw(*args, **kwargs),
    )[1]

    select(viewer, 2)
    qapp.processEvents()

    assert draws == []
    assert prefetched.isVisible()
    viewer.close()
    qapp.processEvents()


def test_prefetch_follows_visible_group_order(qapp):
    figures = collect_figures(
        {"title": "A1", "group": "Alpha"},
        {"title": "B1", "group": "Beta"},
        {"title": "A2", "group": "Alpha"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    for index in range(viewer._tree.topLevelItemCount()):
        viewer._tree.topLevelItem(index).setExpanded(True)

    select(viewer, 2)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()

    assert 1 in viewer._pages
    viewer.close()
    qapp.processEvents()


def test_prefetch_includes_next_plot_in_collapsed_group(qapp):
    figures = collect_figures(
        {"title": "A1", "group": "Alpha"},
        {"title": "A2", "group": "Alpha"},
        {"title": "B1", "group": "Beta"},
        {"title": "B2", "group": "Beta"},
    )
    viewer = pc._Viewer(figures)
    viewer.show()
    qapp.processEvents()
    assert viewer._tree.topLevelItem(1).isExpanded() is False

    select(viewer, 1)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()

    assert 2 in viewer._pages
    viewer.close()
    qapp.processEvents()


def test_prefetch_moves_backward_after_backward_switch(qapp):
    viewer = pc._Viewer(
        make_collected_figures("One", "Two", "Three", "Four", "Five")
    )
    viewer.show()
    qapp.processEvents()

    select(viewer, 3)
    select(viewer, 2)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()

    assert 1 in viewer._pages
    assert 4 not in viewer._pages
    viewer.close()
    qapp.processEvents()


def test_closing_cancels_pending_prefetch(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second", "Third"))
    viewer.show()
    qapp.processEvents()
    select(viewer, 1)
    qapp.processEvents()

    viewer.close()
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()

    assert viewer._prefetch_timer.isActive() is False
    assert viewer._pages == {}


def test_prefetch_replaces_only_the_unused_prefetched_page(qapp):
    viewer = pc._Viewer(
        make_collected_figures("Zero", "One", "Two", "Three", "Four", "Five")
    )
    viewer.show()
    qapp.processEvents()

    select(viewer, 2)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()
    assert 3 in viewer._pages

    select(viewer, 4)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()
    assert 5 in viewer._pages
    assert 3 not in viewer._pages

    select(viewer, 5)
    select(viewer, 2)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._PREFETCH_DELAY_MS + 80)
    qapp.processEvents()
    assert 1 in viewer._pages
    assert 4 in viewer._pages
    assert 5 in viewer._pages
    viewer.close()
    qapp.processEvents()


def test_resize_to_same_size_skips_redraw(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()

    draws = []
    original_draw = canvas.draw

    def counted_draw(*args, **kwargs):
        draws.append(1)
        return original_draw(*args, **kwargs)

    canvas.draw = counted_draw
    same = canvas.size()
    canvas.resizeEvent(QtGui.QResizeEvent(same, same))
    qapp.processEvents()
    QtTest.QTest.qWait(pc._RESIZE_DEBOUNCE_MS + 40)
    qapp.processEvents()
    assert draws == []


def test_customize_toolbar_button_invokes_edit_parameters(qapp, monkeypatch):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    assert viewer._btn_customize.isEnabled() is True
    assert viewer._btn_customize.accessibleName() == "Customize plot"

    called = []
    monkeypatch.setattr(
        viewer._pages[0].toolbar,
        "edit_parameters",
        lambda: called.append(True),
    )
    viewer._btn_customize.click()
    qapp.processEvents()
    assert called == [True]


def test_toolbar_action_flushes_pending_resize(qapp, monkeypatch):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw()
    qapp.processEvents()

    viewer.resize(1100, 740)
    qapp.processEvents()
    assert canvas._resize_timer.isActive() is True

    seen = []
    monkeypatch.setattr(
        viewer._pages[0].toolbar,
        "edit_parameters",
        lambda: seen.append(
            (canvas._resize_timer.isActive(), canvas._committed_key)
        ),
    )
    viewer._btn_customize.click()
    qapp.processEvents()
    expected_key = (canvas.width(), canvas.height(), canvas.device_pixel_ratio)
    assert seen == [(False, expected_key)]


def test_switching_pages_mid_resize_skips_hidden_draw_and_commits_on_return(qapp):
    viewer = pc._Viewer(make_collected_figures("First", "Second"))
    viewer.show()
    qapp.processEvents()
    canvas0 = viewer._pages[0].canvas
    canvas0.draw()
    qapp.processEvents()

    draws0 = []
    original_draw = canvas0.draw
    canvas0.draw = lambda *args, **kwargs: (
        draws0.append(1),
        original_draw(*args, **kwargs),
    )[1]

    viewer.resize(1120, 740)
    qapp.processEvents()
    select(viewer, 1)
    qapp.processEvents()
    QtTest.QTest.qWait(pc._RESIZE_DEBOUNCE_MS + 40)
    qapp.processEvents()
    assert draws0 == []

    select(viewer, 0)
    qapp.processEvents()
    assert len(draws0) == 1
    assert canvas0._committed_key == (
        canvas0.width(),
        canvas0.height(),
        canvas0.device_pixel_ratio,
    )


def test_closing_with_pending_draw_clears_draw_pending_without_error(qapp):
    viewer = pc._Viewer(make_collected_figures("First"))
    viewer.show()
    qapp.processEvents()
    canvas = viewer._pages[0].canvas
    canvas.draw_idle()
    assert canvas._draw_pending is True

    viewer.close()
    assert canvas._draw_pending is False
    qapp.processEvents()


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


def test_view_returns_when_application_quits():
    script = """
import matplotlib.pyplot as plt
from PySide6 import QtCore, QtWidgets
from plotcollector import plotcollector as pc
from plotcollector.theme import THEMES

plt.figure().add_subplot()
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
watchdog_fired = []

def close_viewer():
    watchdog_fired.append(True)
    for widget in app.topLevelWidgets():
        if isinstance(widget, pc._Viewer):
            widget.close()

QtCore.QTimer.singleShot(50, app.quit)
QtCore.QTimer.singleShot(400, close_viewer)
pc.view()
print("watchdog", bool(watchdog_fired))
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
    assert "watchdog False" in result.stdout


def test_view_runs_inside_an_existing_qt_event_loop(qapp):
    result = {}
    timed_out = []
    outer = QtCore.QEventLoop()

    def close_viewer():
        for widget in qapp.topLevelWidgets():
            if isinstance(widget, pc._Viewer):
                widget.close()

    def run_viewer():
        make_figure("Nested")
        QtCore.QTimer.singleShot(20, close_viewer)
        pc.view()
        result["returned"] = True
        outer.quit()

    def fail_timeout():
        timed_out.append(True)
        close_viewer()
        outer.quit()

    timeout = QtCore.QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(fail_timeout)
    QtCore.QTimer.singleShot(0, run_viewer)
    timeout.start(1000)
    outer.exec()
    timeout.stop()

    assert timed_out == []
    assert result == {"returned": True}
    assert not any(
        isinstance(widget, pc._Viewer) and widget.isVisible()
        for widget in qapp.topLevelWidgets()
    )
    assert plt.get_fignums() == []


def test_viewer_reuses_matplotlib_selected_qt_binding():
    if importlib.util.find_spec("PyQt5") is None:
        pytest.skip("PyQt5 is not installed")
    script = """
import matplotlib.pyplot as plt

fig, axes = plt.subplots()
axes.plot([0, 1], [0, 1])
fig.d = "From PyQt5"
fig.g = "Group"
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from plotcollector import plotcollector as pc
from plotcollector.theme import THEMES

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
viewer = pc._Viewer(pc._take_figures())
viewer.show()
app.processEvents()
tree = viewer._tree
group = tree.topLevelItem(0)
initial = group.isExpanded()
QtTest.QTest.mouseClick(
    tree.viewport(), QtCore.Qt.LeftButton,
    pos=tree.visualItemRect(group).center(),
)
app.processEvents()
assert group.isExpanded() is not initial
handle = viewer._separator
before = viewer._sidebar.width()
start = handle.rect().center()
end = start - QtCore.QPoint(40, 0)
for event_type, point, button, buttons in (
    (QtCore.QEvent.MouseButtonPress, start, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton),
    (QtCore.QEvent.MouseMove, end, QtCore.Qt.NoButton, QtCore.Qt.LeftButton),
    (QtCore.QEvent.MouseButtonRelease, end, QtCore.Qt.LeftButton, QtCore.Qt.NoButton),
):
    event = QtGui.QMouseEvent(
        event_type,
        QtCore.QPointF(point),
        QtCore.QPointF(handle.mapToGlobal(point)),
        button,
        buttons,
        QtCore.Qt.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(handle, event)
app.processEvents()
assert viewer._sidebar.width() == before + 40, viewer._sidebar.width()
viewer.close()
app.processEvents()
print("OK")
"""
    env = os.environ.copy()
    env["QT_API"] = "pyqt5"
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
