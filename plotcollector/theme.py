from matplotlib.backends.qt_compat import QtCore, QtGui, QtSvg

THEMES = {
    "light": {
        "app_bg": "#F4F4F5",
        "toolbar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "sidebar_bg": "#FAFAFA",
        "surface_subtle": "#EFEFF1",
        "border": "#E4E4E7",
        "border_strong": "#D4D4D8",
        "text_primary": "#18181B",
        "text_secondary": "#52525B",
        "text_muted": "#71717A",
        "focus_blue": "#71717A",
        "accent": "#18181B",
        "accent_soft": "#E4E4E7",
        "hover_bg": "#EFEFF1",
        "plot_hover_bg": "#F0F0F2",
        "plot_selected_bg": "#FAFAFA",
        "plot_selected_border": "#FAFAFA",
        "badge_bg": "#E4E4E7",
        "badge_text": "#71717A",
    },
    "dark": {
        "app_bg": "#101012",
        "toolbar_bg": "#161618",
        "card_bg": "#18181B",
        "sidebar_bg": "#141416",
        "surface_subtle": "#1F1F23",
        "border": "#27272A",
        "border_strong": "#3F3F46",
        "text_primary": "#F4F4F5",
        "text_secondary": "#A1A1AA",
        "text_muted": "#8B8B94",
        "focus_blue": "#A1A1AA",
        "accent": "#F4F4F5",
        "accent_soft": "#27272A",
        "hover_bg": "#27272A",
        "plot_hover_bg": "#1D1D20",
        "plot_selected_bg": "#141416",
        "plot_selected_border": "#141416",
        "badge_bg": "#27272A",
        "badge_text": "#8B8B94",
    },
}

SVG_PATHS = {
    "home": '<path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9.5"/><path d="M9 21v-6h6v6"/>',
    "back": '<path d="M19 12H5"/><path d="m12 19-7-7 7-7"/>',
    "forward": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "pan": '<path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v6"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.9-5.7-2.4L3.3 16a2 2 0 0 1 2.8-2.8L8 15"/>',
    "zoom": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6"/><path d="M8 11h6"/>',
    "subplots": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "customize": '<line x1="21" y1="4" x2="14" y2="4"/><line x1="10" y1="4" x2="3" y2="4"/><line x1="21" y1="12" x2="12" y2="12"/><line x1="8" y1="12" x2="3" y2="12"/><line x1="21" y1="20" x2="16" y2="20"/><line x1="12" y1="20" x2="3" y2="20"/><line x1="14" y1="2" x2="14" y2="6"/><line x1="8" y1="10" x2="8" y2="14"/><line x1="16" y1="18" x2="16" y2="22"/>',
    "save": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "sidebar": '<rect x="3" y="3" width="18" height="18" rx="2.5"/><line x1="15" y1="3" x2="15" y2="21"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "crosshair": '<circle cx="12" cy="12" r="7"/><line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/><line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/>',
    "construction": '<path d="M4 20L20 4v16H4z"/><path d="M10 20l6-6v6"/>',
    "hline": '<line x1="3" y1="12" x2="21" y2="12" stroke-dasharray="3.5 2.5"/><circle cx="12" cy="12" r="1.5"/>',
    "vline": '<line x1="12" y1="3" x2="12" y2="21" stroke-dasharray="3.5 2.5"/><circle cx="12" cy="12" r="1.5"/>',
    "axline": '<line x1="3" y1="21" x2="21" y2="3" stroke-dasharray="3.5 2.5"/><circle cx="8" cy="16" r="2"/><circle cx="16" cy="8" r="2"/>',
    "polyline": '<polyline points="4 18 9 7 15 15 20 6"/><circle cx="4" cy="18" r="1.6"/><circle cx="9" cy="7" r="1.6"/><circle cx="15" cy="15" r="1.6"/><circle cx="20" cy="6" r="1.6"/>',
    "point": '<circle cx="12" cy="12" r="2.6"/><line x1="12" y1="4" x2="12" y2="7"/><line x1="12" y1="17" x2="12" y2="20"/><line x1="4" y1="12" x2="7" y2="12"/><line x1="17" y1="12" x2="20" y2="12"/>',
    "annotation": '<path d="M21 14a2 2 0 0 1-2 2H8l-4 4V6a2 2 0 0 1 2-2h13a2 2 0 0 1 2 2z"/>',
    "callout": '<rect x="10" y="4" width="11" height="8" rx="1.8"/><path d="M10 11 4 19"/><polyline points="4 14 4 19 9 19"/>',
    "text": '<polyline points="5 6 5 4 19 4 19 6"/><line x1="12" y1="4" x2="12" y2="20"/><line x1="9" y1="20" x2="15" y2="20"/>',
    "measure": '<rect x="2" y="8" width="20" height="8" rx="1.5"/><line x1="6" y1="8" x2="6" y2="12"/><line x1="10" y1="8" x2="10" y2="11"/><line x1="14" y1="8" x2="14" y2="12"/><line x1="18" y1="8" x2="18" y2="11"/>',
    "measure_v": '<line x1="7" y1="4" x2="17" y2="4"/><line x1="7" y1="20" x2="17" y2="20"/><line x1="12" y1="4" x2="12" y2="20"/><polyline points="9 7 12 4 15 7"/><polyline points="9 17 12 20 15 17"/>',
    "measure_h": '<line x1="4" y1="7" x2="4" y2="17"/><line x1="20" y1="7" x2="20" y2="17"/><line x1="4" y1="12" x2="20" y2="12"/><polyline points="7 9 4 12 7 15"/><polyline points="17 9 20 12 17 15"/>',
    "measure_d": '<line x1="5" y1="19" x2="19" y2="5"/><polyline points="13 5 19 5 19 11"/><circle cx="5" cy="19" r="1.4"/><line x1="5" y1="19" x2="19" y2="19" stroke-dasharray="2.5 2"/>',
    "edit": '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    "select": '<path d="M5 3l14 9-6 1.5L9.5 20z"/>',
    "move": '<polyline points="9 5 12 2 15 5"/><polyline points="9 19 12 22 15 19"/><polyline points="5 9 2 12 5 15"/><polyline points="19 9 22 12 19 15"/><line x1="12" y1="2" x2="12" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/>',
    "trash": '<polyline points="3 6 5 6 21 6"/><path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>',
    "delete_vertex": '<line x1="3" y1="16" x2="9.5" y2="12"/><line x1="14.5" y1="12" x2="21" y2="16"/><circle cx="12" cy="11" r="2.5"/><line x1="17" y1="4" x2="21" y2="8"/><line x1="21" y1="4" x2="17" y2="8"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "close": '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>',
    "hspan": '<rect x="3" y="7" width="18" height="10" rx="1"/><line x1="3" y1="12" x2="21" y2="12" stroke-dasharray="2.5 2"/>',
    "vspan": '<rect x="7" y="3" width="10" height="18" rx="1"/><line x1="12" y1="3" x2="12" y2="21" stroke-dasharray="2.5 2"/>',
    "chevron_left": '<polyline points="15 18 9 12 15 6"/>',
    "chevron_right": '<polyline points="9 18 15 12 9 6"/>',
    "shapes": '<rect x="3" y="3" width="8" height="8" rx="1"/><circle cx="17" cy="17" r="4"/>',
    "rect": '<rect x="3" y="6" width="18" height="12" rx="1"/><circle cx="3" cy="18" r="1.5"/><circle cx="21" cy="6" r="1.5"/>',
    "square": '<rect x="5" y="5" width="14" height="14" rx="1"/><circle cx="12" cy="12" r="1.3"/><circle cx="19" cy="5" r="1.5"/>',
    "square_corners": '<rect x="5" y="5" width="14" height="14" rx="1"/><circle cx="5" cy="19" r="1.5"/><circle cx="19" cy="5" r="1.5"/>',
    "oval": '<ellipse cx="12" cy="12" rx="9" ry="6"/><circle cx="12" cy="12" r="1.3"/><circle cx="21" cy="6" r="1.4"/>',
    "foci_ellipse": '<ellipse cx="12" cy="12" rx="9" ry="6" transform="rotate(-20 12 12)"/><circle cx="7.5" cy="13.6" r="1.2"/><circle cx="16.5" cy="10.4" r="1.2"/><circle cx="9.95" cy="6.36" r="1.3"/>',
    "circle": '<circle cx="12" cy="12" r="7.5"/><line x1="12" y1="12" x2="19.5" y2="12"/><circle cx="12" cy="12" r="1.3"/><circle cx="19.5" cy="12" r="1.4"/>',
    "triangle": '<polygon points="12 4 21 19 3 19"/><circle cx="12" cy="4" r="1.4"/><circle cx="21" cy="19" r="1.4"/><circle cx="3" cy="19" r="1.4"/>',
}

def text_width(fm, text):
    return float(
        fm.horizontalAdvance(text) if hasattr(fm, "horizontalAdvance") else fm.width(text)
    )


def make_svg_pixmap(name, color, size=16):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{SVG_PATHS[name]}</svg>"
    )
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode("utf-8")))
    dpr = 2
    pixmap = QtGui.QPixmap(size * dpr, size * dpr)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(dpr)
    return pixmap


def make_svg_icon(name, color, size=16):
    return QtGui.QIcon(make_svg_pixmap(name, color, size))


def build_palette(theme_name):
    t = THEMES[theme_name]
    palette = QtGui.QPalette()
    role = QtGui.QPalette.ColorRole
    for palette_role, key in (
        (role.Window, "app_bg"),
        (role.WindowText, "text_primary"),
        (role.Base, "card_bg"),
        (role.AlternateBase, "surface_subtle"),
        (role.Text, "text_primary"),
        (role.Button, "surface_subtle"),
        (role.ButtonText, "text_primary"),
        (role.BrightText, "accent"),
        (role.Highlight, "accent_soft"),
        (role.HighlightedText, "accent"),
        (role.ToolTipBase, "card_bg"),
        (role.ToolTipText, "text_primary"),
        (role.PlaceholderText, "text_muted"),
        (role.Link, "accent"),
        (role.Mid, "border"),
        (role.Dark, "text_muted"),
    ):
        palette.setColor(palette_role, QtGui.QColor(t[key]))
    disabled = QtGui.QPalette.ColorGroup.Disabled
    muted = QtGui.QColor(t["text_muted"])
    for palette_role in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(disabled, palette_role, muted)
    return palette


def build_stylesheet(theme_name):
    t = THEMES[theme_name]
    return f"""
        QWidget#AppRoot {{
            background: {t["app_bg"]};
            color: {t["text_primary"]};
            font-family: "Segoe UI Variable", "Inter", "Segoe UI", "SF Pro Text", sans-serif;
            font-size: 13px;
        }}
        QFrame#TopToolbar {{
            background: {t["toolbar_bg"]};
            border: none;
            border-bottom: 1px solid {t["border"]};
        }}
        QFrame#ToolbarDivider {{
            background: {t["border"]};
            border: none;
            margin: 0 2px;
        }}
        QToolButton#IconToolButton {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
        }}
        QToolButton#IconToolButton:hover {{
            background: {t["hover_bg"]};
        }}
        QToolButton#IconToolButton:checked {{
            background: {t["accent_soft"]};
            border: 1px solid {t["border_strong"]};
        }}
        QToolButton#IconToolButton:focus {{
            background: {t["hover_bg"]};
            border: 1px solid {t["focus_blue"]};
        }}
        QToolButton#IconToolButton:checked:focus {{
            background: {t["accent_soft"]};
            border: 1px solid {t["focus_blue"]};
        }}
        QToolButton#IconToolButton:disabled {{
            background: transparent;
            border: 1px solid transparent;
        }}
        QLabel#CoordText {{
            color: {t["text_secondary"]};
            background: transparent;
            font-family: "Cascadia Code", "JetBrains Mono", "Consolas", monospace;
            font-size: 11.5px;
        }}
        QWidget#PlotStage {{
            background: {t["app_bg"]};
        }}
        QFrame#PlotCard {{
            background: {t["card_bg"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
        }}
        QFrame#Sidebar {{
            background: {t["sidebar_bg"]};
            border: none;
        }}
        QFrame#SearchBox {{
            background: {t["card_bg"]};
            border: 1px solid {t["border"]};
            border-radius: 5px;
        }}
        QFrame#SearchBox[focused="true"] {{
            border: 1px solid {t["focus_blue"]};
        }}
        QLineEdit#SearchInput {{
            background: transparent;
            border: none;
            color: {t["text_primary"]};
            font-size: 11.5px;
        }}
        QLabel#SidebarLabel {{
            color: {t["text_muted"]};
            background: transparent;
            font-size: 10.5px;
            font-weight: 500;
            letter-spacing: 0.6px;
        }}
        QFrame#SegmentedControl {{
            background: transparent;
            border: none;
            border-bottom: 1px solid {t["border"]};
            border-radius: 0;
        }}
        QPushButton#SegmentButton {{
            background: transparent;
            border: 1px solid transparent;
            border-bottom: 1.5px solid transparent;
            border-radius: 0;
            color: {t["text_muted"]};
            font-size: 11px;
            font-weight: 400;
            padding: 0 2px;
        }}
        QPushButton#SegmentButton:hover {{
            color: {t["text_primary"]};
            background: {t["plot_hover_bg"]};
        }}
        QPushButton#SegmentButton:checked {{
            background: transparent;
            color: {t["text_primary"]};
            font-weight: 500;
            border: 1px solid transparent;
            border-bottom: 1.5px solid {t["text_primary"]};
        }}
        QPushButton#SegmentButton:focus {{
            outline: none;
        }}
        QToolButton#SidebarToggleButton {{
            background: transparent;
            border: none;
            border-radius: 4px;
            color: {t["text_muted"]};
            font-size: 10.5px;
            font-weight: 400;
            padding: 1px 5px;
        }}
        QToolButton#SidebarToggleButton:hover {{
            background: {t["plot_hover_bg"]};
            color: {t["text_primary"]};
        }}
        QToolButton#SidebarToggleButton:focus {{
            outline: none;
        }}
        QToolButton#SidebarToggleButton:pressed {{
            background: {t["hover_bg"]};
            color: {t["text_primary"]};
        }}
        QFrame#SidebarDivider {{
            background: {t["border"]};
            border: none;
        }}
        QTreeWidget#PlotTree {{
            background: {t["sidebar_bg"]};
            border: none;
            outline: none;
            font-size: 12px;
            show-decoration-selected: 0;
        }}
        QTreeWidget#PlotTree:focus {{
            border: none;
            outline: none;
        }}
        QTreeWidget#PlotTree::item {{
            border: none;
            padding: 0;
        }}
        QTreeWidget#PlotTree::branch,
        QTreeWidget#PlotTree::branch:hover,
        QTreeWidget#PlotTree::branch:selected {{
            background: transparent;
            border: none;
        }}
        QScrollBar:vertical {{
            background: transparent;
            width: 6px;
            margin: 1px;
        }}
        QScrollBar::handle:vertical {{
            background: {t["border_strong"]};
            border-radius: 3px;
            min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {t["text_muted"]};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: transparent;
        }}
        QScrollBar:horizontal {{
            background: transparent;
            height: 6px;
            margin: 1px;
        }}
        QScrollBar::handle:horizontal {{
            background: {t["border_strong"]};
            border-radius: 3px;
            min-width: 24px;
        }}
        QScrollBar::handle:horizontal:hover {{
            background: {t["text_muted"]};
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            width: 0px;
        }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
            background: transparent;
        }}
        QMenu {{
            background: {t["card_bg"]};
            color: {t["text_primary"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            padding: 4px;
        }}
        QMenu::item {{
            padding: 5px 22px 5px 8px;
            border-radius: 5px;
            margin: 1px 0;
        }}
        QMenu::item:selected {{
            background: {t["hover_bg"]};
            color: {t["text_primary"]};
        }}
        QMenu::item:checked {{
            background: {t["accent_soft"]};
            color: {t["accent"]};
        }}
        QMenu::icon {{
            padding-left: 4px;
        }}
        QMenu::separator {{
            height: 1px;
            background: {t["border"]};
            margin: 4px 6px;
        }}
    """
