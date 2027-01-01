from matplotlib.backends.qt_compat import QtCore, QtGui, QtSvg

THEMES = {
    "light": {
        "app_bg": "#F4F6FA",
        "toolbar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "sidebar_bg": "#F8FAFC",
        "surface_subtle": "#EEF2F7",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "focus_blue": "#6366F1",
        "accent": "#4F46E5",
        "accent_soft": "#EEF2FF",
        "hover_bg": "#F1F5F9",
        "plot_hover_bg": "#E2EAF6",
        "plot_selected_bg": "#DBE5FF",
        "plot_selected_border": "#A5B4FC",
        "badge_bg": "#E2E8F0",
        "badge_text": "#475569",
    },
    "dark": {
        "app_bg": "#0B1120",
        "toolbar_bg": "#111827",
        "card_bg": "#151F32",
        "sidebar_bg": "#111827",
        "surface_subtle": "#1E293B",
        "border": "#1F2937",
        "border_strong": "#334155",
        "text_primary": "#F1F5F9",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "focus_blue": "#818CF8",
        "accent": "#818CF8",
        "accent_soft": "#1E1B4B",
        "hover_bg": "#1E293B",
        "plot_hover_bg": "#27354C",
        "plot_selected_bg": "#2D3A72",
        "plot_selected_border": "#6366F1",
        "badge_bg": "#1E293B",
        "badge_text": "#94A3B8",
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
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "sidebar": '<rect x="3" y="3" width="18" height="18" rx="2.5"/><line x1="15" y1="3" x2="15" y2="21"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "crosshair": '<circle cx="12" cy="12" r="7"/><line x1="12" y1="2" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="22"/><line x1="2" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="22" y2="12"/>',
}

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
            border: 1px solid {t["accent"]};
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
            border-radius: 8px;
        }}
        QFrame#SearchBox[focused="true"] {{
            border: 1px solid {t["focus_blue"]};
        }}
        QLineEdit#SearchInput {{
            background: transparent;
            border: none;
            color: {t["text_primary"]};
            font-size: 12.5px;
        }}
        QLabel#SidebarLabel {{
            color: {t["text_muted"]};
            background: transparent;
            font-size: 11.5px;
            font-weight: 600;
            letter-spacing: 0.3px;
        }}
        QFrame#SegmentedControl {{
            background: {t["surface_subtle"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
        }}
        QPushButton#SegmentButton {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            color: {t["text_secondary"]};
            font-size: 12px;
            font-weight: 500;
            padding: 0 6px;
        }}
        QPushButton#SegmentButton:hover {{
            color: {t["text_primary"]};
        }}
        QPushButton#SegmentButton:checked {{
            background: {t["card_bg"]};
            color: {t["text_primary"]};
            font-weight: 600;
            border: 1px solid {t["border"]};
        }}
        QPushButton#SegmentButton:focus {{
            border: 1px solid {t["focus_blue"]};
        }}
        QToolButton#SidebarToggleButton {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 5px;
            color: {t["text_muted"]};
            font-size: 11px;
            font-weight: 500;
            padding: 2px 6px;
        }}
        QToolButton#SidebarToggleButton:hover {{
            background: {t["hover_bg"]};
            color: {t["text_primary"]};
        }}
        QToolButton#SidebarToggleButton:focus {{
            border: 1px solid {t["focus_blue"]};
            color: {t["text_primary"]};
        }}
        QToolButton#SidebarToggleButton:pressed {{
            background: {t["card_bg"]};
            color: {t["text_primary"]};
        }}
        QFrame#SidebarDivider {{
            background: {t["border"]};
            border: none;
        }}
        QTreeWidget#PlotTree {{
            background: {t["surface_subtle"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            outline: none;
            font-size: 12.5px;
            show-decoration-selected: 0;
        }}
        QTreeWidget#PlotTree:focus {{
            border: 1px solid {t["focus_blue"]};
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
            width: 8px;
            margin: 2px;
        }}
        QScrollBar::handle:vertical {{
            background: {t["border_strong"]};
            border-radius: 4px;
            min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {t["focus_blue"]};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: transparent;
        }}
        QScrollBar:horizontal {{
            background: transparent;
            height: 8px;
            margin: 2px;
        }}
        QScrollBar::handle:horizontal {{
            background: {t["border_strong"]};
            border-radius: 4px;
            min-width: 24px;
        }}
        QScrollBar::handle:horizontal:hover {{
            background: {t["focus_blue"]};
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            width: 0px;
        }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
            background: transparent;
        }}
    """
