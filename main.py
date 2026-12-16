#!/usr/bin/env python3
"""SpectroLab : traitement des spectres astronomiques (fente longue et échelle).

Lancer : python3 -I main.py [dossier des poses]
"""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
# le thème de GNOME imposerait ses polices et ses couleurs : on garde celles de Windows 95
os.environ["QT_QPA_PLATFORMTHEME"] = ""

from PyQt6.QtWidgets import QApplication  # noqa: E402

import theme95  # noqa: E402
from app import Fenetre  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SpectroLab")
    app.setDesktopFileName("spectrolab")
    theme95.appliquer(app)
    w = Fenetre()
    w.show()
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        w.charger_dossier(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
