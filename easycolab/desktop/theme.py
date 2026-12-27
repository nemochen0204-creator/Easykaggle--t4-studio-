"""Dark theme stylesheet for EasyKaggle-T4 Studio Desktop."""

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: bold;
    color: #f8fafc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
    background-color: #0b1120;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 6px 8px;
    color: #f1f5f9;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
    border: 1px solid #6366f1;
}
QPushButton {
    background-color: #334155;
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 7px 12px;
    color: #f8fafc;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #475569;
}
QPushButton:disabled {
    background-color: #1e293b;
    color: #64748b;
}
QPushButton#PrimaryBtn {
    background-color: #4f46e5;
    border: 1px solid #6366f1;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #4338ca;
}
QPushButton#DangerBtn {
    background-color: #991b1b;
    border: 1px solid #dc2626;
    color: #ffffff;
}
QPushButton#DangerBtn:hover {
    background-color: #7f1d1d;
}
QTabWidget::pane {
    border: 1px solid #334155;
    border-radius: 10px;
    background-color: #1e293b;
    padding: 8px;
}
QTabBar::tab {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 16px;
    margin-right: 4px;
    color: #94a3b8;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #ffffff;
    border-color: #6366f1;
}
"""
