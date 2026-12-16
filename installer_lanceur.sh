#!/bin/sh
# Ajoute SpectroLab au menu des applications de l'utilisateur.
# Usage : ./installer_lanceur.sh [chemin du python]
#   par défaut : ~/astro_env314/bin/python s'il existe, sinon python3 (il faut PyQt6, pyqtgraph, numpy, scipy, astropy)
set -e
ICI=$(cd "$(dirname "$0")" && pwd)
PY=${1:-}
if [ -z "$PY" ]; then
    if [ -x "$HOME/astro_env314/bin/python" ]; then PY="$HOME/astro_env314/bin/python"; else PY=$(command -v python3); fi
fi
DEST="$HOME/.local/share/applications/spectrolab.desktop"
mkdir -p "$(dirname "$DEST")"
cat > "$DEST" <<FIN
[Desktop Entry]
Type=Application
Name=SpectroLab
Comment=Traitement des spectres astronomiques : fente longue (Star'Ex…) et échelle (eShel)
Exec="$PY" -I "$ICI/main.py"
Icon=$ICI/spectrolab.svg
Terminal=false
Categories=Education;Science;Astronomy;
StartupWMClass=spectrolab
FIN
echo "Lanceur ajouté au menu : $DEST"
