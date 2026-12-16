"""Fenêtre principale de SpectroLab : tri des poses en tuiles de couleur, traitement, spectres."""
from __future__ import annotations

import json
import os
import traceback
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QFont, QIcon, QImage, QPainter, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QSizePolicy, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
                             QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                             QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter,
                             QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QLineEdit)

import fits_io as F
import mise_a_jour as MAJ
import pipeline as P
import raies as RA
from fente import TYPES_T, continu

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True, background="w", foreground="k")

ICI = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.join(os.path.expanduser("~"), ".config", "spectrolab.json")

# couleurs des tuiles, une par type de pose
TUILES = {
    F.OFFSET: ("#008080", "OFFSETS", "poses à 0 s : niveau de base de la caméra"),
    F.NOIR: ("#404040", "NOIRS", "poses dans le noir : courant d'obscurité"),
    F.PLAT: ("#B08800", "PLATS", "lampe tungstène : défauts de pixels, ordres de l'échelle"),
    F.LAMPE: ("#C04000", "LAMPES", "néon, argon, ThAr : étalonnage en longueur d'onde"),
    F.ETOILE: ("#000080", "OBJETS", "étoiles, nébuleuses : les spectres à traiter"),
}


# ----------------------------------------------------------------------------- éléments
class Creux(QFrame):
    """Cadre en creux, comme les zones d'affichage de Windows 95."""

    def __init__(self, enfant: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.Panel)
        self.setFrameShadow(QFrame.Shadow.Sunken)
        self.setLineWidth(2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(enfant)


def titre(texte: str) -> QLabel:
    lab = QLabel(texte)
    lab.setObjectName("titre95")
    return lab


class Tuile(QPushButton):
    """Grande tuile de couleur : nom du type de pose, nombre de poses, petite explication."""

    def __init__(self, cat: str) -> None:
        super().__init__()
        self.cat = cat
        self.couleur, self.nom, self.aide = TUILES[cat]
        self.setCheckable(True)
        self.setObjectName("tuile")
        self.setMinimumHeight(74)
        self.setToolTip(self.aide)
        self.n = 0
        self.n_util = 0

    def compter(self, n: int, n_util: int) -> None:
        self.n, self.n_util = n, n_util
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        super().paintEvent(ev)
        p = QPainter(self)
        r = self.rect().adjusted(6, 6, -6, -6)
        if self.isChecked():
            r.translate(1, 1)
        bande = r.adjusted(0, 0, 0, -(r.height() - 22))
        p.fillRect(bande, QColor(self.couleur))
        f = QFont(self.font())
        f.setBold(True)
        f.setPixelSize(13)
        p.setFont(f)
        p.setPen(QColor("#FFFFFF"))
        p.drawText(bande.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.nom)
        f.setPixelSize(26)
        p.setFont(f)
        p.setPen(QColor(self.couleur if self.n else "#808080"))
        bas = r.adjusted(8, 24, -8, 0)
        p.drawText(bas, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, str(self.n))
        f.setPixelSize(11)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor("#000000"))
        txt = "aucune pose" if self.n == 0 else (f"{self.n_util} utilisée" + ("s" if self.n_util > 1 else ""))
        p.drawText(bas, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, txt)
        p.end()


class VueImage(pg.GraphicsLayoutWidget):
    """Image FITS avec traces par-dessus ; molette pour zoomer, glisser pour déplacer."""

    def __init__(self) -> None:
        super().__init__()
        self.setBackground("#000000")
        self.vb = self.addViewBox(lockAspect=True, invertY=True)
        self.vb.setMenuEnabled(False)
        self.img = pg.ImageItem()
        self.vb.addItem(self.img)
        self.courbes: List[pg.PlotCurveItem] = []
        self.texte = pg.TextItem("", color="#FFFF00", anchor=(0, 0))
        self.vb.addItem(self.texte)

    def montrer(self, data: Optional[np.ndarray], traces=None, texte: str = "") -> None:
        for c in self.courbes:
            self.vb.removeItem(c)
        self.courbes = []
        if data is None:
            self.img.clear()
            self.texte.setText(texte)
            return
        sub = data[:: max(1, data.shape[0] // 400), :: max(1, data.shape[1] // 400)]
        lo, hi = np.nanpercentile(sub, [1, 99.7])
        if hi <= lo:
            hi = lo + 1
        # racine : les faibles ordres restent visibles
        aff = np.sqrt(np.clip((data - lo) / (hi - lo), 0, 1))
        self.img.setImage(aff, levels=(0, 1), autoLevels=False)
        for i, (x, y) in enumerate(traces or []):
            stylo = pg.mkPen(QColor(255, 48, 48, 150), width=1,
                             style=Qt.PenStyle.DashLine if (len(traces) == 3 and i > 0) else Qt.PenStyle.SolidLine)
            c = pg.PlotCurveItem(np.asarray(x, float), np.asarray(y, float), pen=stylo)
            self.vb.addItem(c)
            self.courbes.append(c)
        self.texte.setText(texte)
        self.vb.autoRange(padding=0.01)

    def showEvent(self, ev) -> None:  # noqa: N802
        super().showEvent(ev)
        # cachée, la vue n'a pas encore sa taille : on recadre une fois affichée
        QTimer.singleShot(0, self._recadrer)

    def _recadrer(self) -> None:
        if self.img.image is not None:
            self.vb.autoRange(padding=0.01)


class BandeCouleur(pg.PlotWidget):
    """Le spectre vu « en vrai » : bande arc-en-ciel assombrie là où le flux baisse."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(46)
        self.hideAxis("left")
        self.hideAxis("bottom")
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)
        self.img = pg.ImageItem()
        self.addItem(self.img)
        self.setBackground("#000000")

    def montrer(self, lam: np.ndarray, flux: np.ndarray) -> None:
        ok = np.isfinite(flux)
        if ok.sum() < 10:
            self.img.clear()
            return
        n = min(2000, len(lam))
        g = np.linspace(np.nanmin(lam[ok]), np.nanmax(lam[ok]), n)
        f = np.interp(g, lam[ok], flux[ok])
        haut = np.nanpercentile(f, 99)
        b = np.clip(f / haut if haut > 0 else f, 0, 1) ** 0.6
        rgb = RA.couleur(g) * b[:, None]
        im = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[None, :, :]
        im = np.repeat(im, 2, axis=0)
        self.img.setImage(im, levels=(0, 255))
        pas = (g[-1] - g[0]) / (n - 1)
        self.img.setRect(g[0], 0, g[-1] - g[0] + pas, 1)
        self.setYRange(0, 1, padding=0)


# ----------------------------------------------------------------------------- travail en fond
class Travail(QObject):
    journal = pyqtSignal(str)
    progres = pyqtSignal(str, float)
    fini = pyqtSignal(object, object)          # résultats, maîtres
    erreur = pyqtSignal(str)
    classe = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        self._arret = False

    def arreter(self) -> None:
        self._arret = True

    def classer(self, chemins: List[str]) -> None:
        try:
            res = F.classer(chemins, progres=lambda i, n: self.progres.emit(f"lecture des en-têtes {i}/{n}", i / n))
            self.classe.emit(res)
        except Exception as e:
            self.erreur.emit(f"{e}\n\n{traceback.format_exc()}")

    def traiter(self, poses, reglages) -> None:
        self._arret = False
        try:
            ch = P.Chaine(poses, reglages, journal=self.journal.emit,
                          progres=lambda t, f: self.progres.emit(t, f), arret=lambda: self._arret)
            res = ch.lancer()
            self.fini.emit(res, ch.maitres)
        except P.Arret:
            self.erreur.emit("Traitement arrêté.")
        except Exception as e:
            self.erreur.emit(f"{e}\n\n{traceback.format_exc()}")


class FilMaj(QThread):
    """Cherche (ou installe) une version plus récente sur GitHub, sans bloquer la fenêtre."""
    trouve = pyqtSignal(str, str)      # étiquette, nouveautés ("" = à jour)
    installe = pyqtSignal(bool, str)   # réussi, message
    echec = pyqtSignal(str)

    def __init__(self, tag: str = "") -> None:
        super().__init__()
        self.tag = tag

    def run(self) -> None:
        try:
            if self.tag:
                try:
                    self.installe.emit(True, MAJ.installer(self.tag))
                except MAJ.ErreurMaj as e:
                    self.installe.emit(False, str(e))
                return
            tag = MAJ.derniere_version()
            if tag and MAJ.plus_recente(tag, MAJ.version_locale()):
                self.trouve.emit(tag, MAJ.notes_version(tag))
            else:
                self.trouve.emit("", "")
        except Exception as e:  # pas d'Internet, GitHub absent…
            self.echec.emit(str(e))


class Fil(QThread):
    def __init__(self, fonction, *args) -> None:
        super().__init__()
        self.fonction, self.args = fonction, args

    def run(self) -> None:
        self.fonction(*self.args)


# ----------------------------------------------------------------------------- réglages
class FenetreReglages(QDialog):
    def __init__(self, r: P.Reglages, objets: List[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Réglages du traitement")
        self.r = r
        lay = QVBoxLayout(self)
        lay.addWidget(titre("Réglages"))
        g1 = QGroupBox("Fente longue (Star'Ex, LHIRES, Alpy…)")
        f1 = QFormLayout(g1)
        self.largeur = QDoubleSpinBox()
        self.largeur.setRange(0, 200)
        self.largeur.setDecimals(1)
        self.largeur.setSpecialValueText("automatique")
        self.largeur.setValue(r.demi_largeur)
        self.largeur.setSuffix(" px")
        f1.addRow("Demi-hauteur d'extraction", self.largeur)
        self.ciel = QDoubleSpinBox()
        self.ciel.setRange(1, 60)
        self.ciel.setDecimals(1)
        self.ciel.setValue(r.ecart_ciel)
        self.ciel.setToolTip("Distance du fond de ciel, en largeurs de trace. Plus grand pour une nébuleuse.")
        f1.addRow("Écart du fond de ciel (× largeur)", self.ciel)
        self.degre = QSpinBox()
        self.degre.setRange(1, 5)
        self.degre.setValue(r.degre_lambda)
        f1.addRow("Degré de la loi λ(x)", self.degre)
        self.liste = QComboBox()
        self.liste.addItems(["henear.dat", "thar.dat"])
        self.liste.setCurrentText(r.liste_lampe)
        self.liste.setToolTip("henear : néon, hélium, argon (Star'Ex, Alpy). thar : thorium-argon.")
        f1.addRow("Liste de raies de la lampe", self.liste)
        lay.addWidget(g1)
        g2 = QGroupBox("Étoile de référence (réponse de l'instrument)")
        f2 = QFormLayout(g2)
        self.rep = QCheckBox("Corriger la réponse de l'instrument")
        self.rep.setChecked(r.appliquer_reponse)
        f2.addRow(self.rep)
        self.ref = QComboBox()
        self.ref.addItem("choisie toute seule (fente) / aucune (échelle)", "")
        for o in objets:
            self.ref.addItem(o, o)
        i = self.ref.findData(r.etoile_ref)
        self.ref.setCurrentIndex(max(0, i))
        f2.addRow("Étoile", self.ref)
        self.type = QComboBox()
        for t, k in TYPES_T.items():
            self.type.addItem(f"{t}  ({k} K)", t)
        self.type.setCurrentIndex(max(0, self.type.findData(r.type_ref)))
        f2.addRow("Type spectral", self.type)
        lay.addWidget(g2)
        g3 = QGroupBox("Échelle (eShel…)")
        f3 = QFormLayout(g3)
        self.traits = QDoubleSpinBox()
        self.traits.setRange(10, 1000)
        self.traits.setValue(r.traits_mm)
        self.traits.setSuffix(" traits/mm")
        f3.addRow("Réseau", self.traits)
        self.blaze = QDoubleSpinBox()
        self.blaze.setRange(20, 80)
        self.blaze.setValue(r.blaze_deg)
        self.blaze.setSuffix(" °")
        f3.addRow("Angle de blaze", self.blaze)
        self.focale = QDoubleSpinBox()
        self.focale.setRange(0, 2000)
        self.focale.setValue(r.focale_mm)
        self.focale.setSuffix(" mm")
        self.focale.setSpecialValueText("inconnue (recherche plus longue)")
        f3.addRow("Focale de la chambre", self.focale)
        self.seuil = QDoubleSpinBox()
        self.seuil.setRange(0.02, 0.9)
        self.seuil.setSingleStep(0.05)
        self.seuil.setValue(r.seuil_blaze)
        f3.addRow("Part du blaze gardée", self.seuil)
        self.ttung = QDoubleSpinBox()
        self.ttung.setRange(0, 4000)
        self.ttung.setSingleStep(100)
        self.ttung.setValue(r.t_tungstene)
        self.ttung.setSuffix(" K")
        self.ttung.setSpecialValueText("pas de correction")
        f3.addRow("Couleur du tungstène", self.ttung)
        lay.addWidget(g3)
        g4 = QGroupBox("Enregistrement")
        f4 = QHBoxLayout(g4)
        self.sortie = QLineEdit(r.dossier_sortie)
        self.sortie.setPlaceholderText("sous-dossier « SpectroLab » du dossier des poses")
        b = QPushButton("Choisir…")
        b.clicked.connect(self._choisir)
        f4.addWidget(self.sortie, 1)
        f4.addWidget(b)
        lay.addWidget(g4)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _choisir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Dossier des résultats", self.sortie.text() or os.path.expanduser("~"))
        if d:
            self.sortie.setText(d)

    def valeurs(self) -> P.Reglages:
        r = self.r
        r.demi_largeur = self.largeur.value()
        r.ecart_ciel = self.ciel.value()
        r.degre_lambda = self.degre.value()
        r.liste_lampe = self.liste.currentText()
        r.appliquer_reponse = self.rep.isChecked()
        r.etoile_ref = self.ref.currentData() or ""
        r.type_ref = self.type.currentData()
        r.traits_mm = self.traits.value()
        r.blaze_deg = self.blaze.value()
        r.focale_mm = self.focale.value()
        r.seuil_blaze = self.seuil.value()
        r.t_tungstene = self.ttung.value()
        r.dossier_sortie = self.sortie.text().strip()
        return r


# ----------------------------------------------------------------------------- fenêtre
COLS = ["", "Fichier", "Objet", "Pose (s)", "Temp. (°C)", "Date", "Remarque"]


class Fenetre(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SpectroLab")
        self.resize(1400, 900)
        icone = os.path.join(ICI, "spectrolab.svg")
        if os.path.exists(icone):
            self.setWindowIcon(QIcon(icone))
        self.poses: Dict[str, List[F.Pose]] = {c: [] for c in F.CATEGORIES + [F.IGNORE]}
        self.dossier = ""
        self.resultats: List[P.Resultat] = []
        self.maitres: Dict[str, np.ndarray] = {}
        self.reglages = P.Reglages()
        self.cat_courante = F.ETOILE
        self._charger_conf()
        self.travail = Travail()
        self.travail.journal.connect(self._journal)
        self.travail.progres.connect(self._progres)
        self.travail.fini.connect(self._fini)
        self.travail.erreur.connect(self._erreur)
        self.travail.classe.connect(self._classe)
        self.fil: Optional[Fil] = None
        self._construire()
        self._rafraichir_tuiles()
        self.fil_maj: Optional[FilMaj] = None
        self._maj_dispo = ""
        QTimer.singleShot(4000, lambda: self.chercher_maj(silencieux=True))

    # -------------------------------------------------------------- construction
    def _construire(self) -> None:
        centre = QWidget()
        self.setCentralWidget(centre)
        lay = QVBoxLayout(centre)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        lay.addWidget(titre("SpectroLab  —  traitement des spectres astronomiques"))
        # barre d'outils
        barre = QHBoxLayout()
        self.b_ouvrir = QPushButton("Ouvrir un dossier…")
        self.b_ouvrir.clicked.connect(self.ouvrir_dossier)
        self.b_ajouter = QPushButton("Ajouter des fichiers…")
        self.b_ajouter.clicked.connect(self.ajouter_fichiers)
        self.b_vider = QPushButton("Vider")
        self.b_vider.clicked.connect(self.vider)
        barre.addWidget(self.b_ouvrir)
        barre.addWidget(self.b_ajouter)
        barre.addWidget(self.b_vider)
        barre.addSpacing(16)
        barre.addWidget(QLabel("Instrument :"))
        self.c_mode = QComboBox()
        self.c_mode.addItem("Reconnu tout seul", "auto")
        self.c_mode.addItem("Fente longue", "fente")
        self.c_mode.addItem("Échelle", "echelle")
        self.c_mode.setCurrentIndex(max(0, self.c_mode.findData(self.reglages.mode)))
        barre.addWidget(self.c_mode)
        self.b_reglages = QPushButton("Réglages…")
        self.b_reglages.clicked.connect(self.ouvrir_reglages)
        barre.addWidget(self.b_reglages)
        barre.addStretch(1)
        self.b_ouvrir_sp = QPushButton("Ouvrir un spectre…")
        self.b_ouvrir_sp.setToolTip("Afficher un spectre 1D déjà traité (FITS ou texte à deux colonnes)")
        self.b_ouvrir_sp.clicked.connect(self.ouvrir_spectre)
        barre.addWidget(self.b_ouvrir_sp)
        self.b_go = QPushButton("TRAITER")
        self.b_go.setObjectName("BoutonGo")
        self.b_go.setMinimumWidth(140)
        self.b_go.clicked.connect(self.traiter)
        self.b_stop = QPushButton("Arrêter")
        self.b_stop.setObjectName("BoutonStop")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.travail.arreter)
        barre.addWidget(self.b_go)
        barre.addWidget(self.b_stop)
        self.b_maj = QPushButton("Mise à jour")
        self.b_maj.setToolTip(f"Version {MAJ.version_locale()} : chercher une version plus récente sur Internet")
        self.b_maj.clicked.connect(lambda: self.chercher_maj(silencieux=False))
        barre.addWidget(self.b_maj)
        lay.addLayout(barre)
        # corps
        corps = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(corps, 1)
        gauche = QWidget()
        gl = QVBoxLayout(gauche)
        gl.setContentsMargins(0, 0, 0, 0)
        self.tuiles: Dict[str, Tuile] = {}
        for c in F.CATEGORIES:
            t = Tuile(c)
            t.clicked.connect(lambda _=False, c=c: self.montrer_categorie(c))
            gl.addWidget(t)
            self.tuiles[c] = t
        gl.addWidget(QLabel("<b>Spectres obtenus</b>"))
        self.l_res = QListWidget()
        self.l_res.setSpacing(2)
        self.l_res.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.l_res.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.l_res.currentRowChanged.connect(self.montrer_resultat)
        gl.addWidget(self.l_res, 1)
        gauche.setMinimumWidth(240)
        gauche.setMaximumWidth(320)
        corps.addWidget(gauche)
        self.onglets = QTabWidget()
        corps.addWidget(self.onglets)
        corps.setStretchFactor(1, 1)
        self._onglet_poses()
        self._onglet_spectre()
        self._onglet_image()
        self._onglet_etalon()
        self._onglet_ordres()
        self._onglet_combiner()
        self.journal = QPlainTextEdit()
        self.journal.setReadOnly(True)
        self.onglets.addTab(self.journal, "Journal")
        # bas
        bas = QHBoxLayout()
        self.etat = QLabel("Ouvrir le dossier d'une nuit : les poses sont rangées toutes seules.")
        self.barre = QProgressBar()
        self.barre.setMaximumWidth(360)
        self.barre.setRange(0, 1000)
        self.barre.setTextVisible(False)
        bas.addWidget(self.etat, 1)
        bas.addWidget(self.barre)
        lay.addLayout(bas)

    def _onglet_poses(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        haut = QHBoxLayout()
        self.l_cat = QLabel()
        self.l_cat.setObjectName("grand")
        haut.addWidget(self.l_cat, 1)
        haut.addWidget(QLabel("Ranger la sélection dans :"))
        self.c_ranger = QComboBox()
        for c in F.CATEGORIES + [F.IGNORE]:
            self.c_ranger.addItem(F.NOMS[c], c)
        haut.addWidget(self.c_ranger)
        b = QPushButton("Ranger")
        b.clicked.connect(self.ranger)
        haut.addWidget(b)
        b2 = QPushButton("Tout cocher")
        b2.clicked.connect(lambda: self.cocher(True))
        b3 = QPushButton("Tout décocher")
        b3.clicked.connect(lambda: self.cocher(False))
        haut.addWidget(b2)
        haut.addWidget(b3)
        lay.addLayout(haut)
        sp = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._coche_changee)
        self.table.currentCellChanged.connect(lambda r, *_: self.apercu(r))
        sp.addWidget(Creux(self.table))
        self.v_apercu = VueImage()
        sp.addWidget(Creux(self.v_apercu))
        sp.setSizes([380, 420])
        lay.addWidget(sp, 1)
        self.onglets.addTab(w, "Poses")

    def _onglet_spectre(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        haut = QHBoxLayout()
        self.l_obj = QLabel("Aucun spectre")
        self.l_obj.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.l_obj.setMinimumWidth(200)
        self.l_obj.setObjectName("grand")
        haut.addWidget(self.l_obj, 1)
        self.k_norm = QCheckBox("Normaliser au continu")
        self.k_norm.toggled.connect(lambda: self.montrer_resultat(self.l_res.currentRow()))
        haut.addWidget(self.k_norm)
        self.k_raies = {}
        for fam, (nom, coul) in RA.FAMILLES.items():
            k = QCheckBox(nom)
            k.setChecked(fam in ("H", "metal"))
            k.setStyleSheet(f"color: {coul};")
            k.toggled.connect(self._dessiner_raies)
            haut.addWidget(k)
            self.k_raies[fam] = k
        lay.addLayout(haut)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Longueur d'onde (Å)")
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.setLabel("left", "Flux relatif")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.courbe = self.plot.plot([], [], pen=pg.mkPen("#000080", width=1))
        self.courbe2 = self.plot.plot([], [], pen=pg.mkPen("#C04000", width=1))
        self.marques: List = []
        self.curseur = pg.InfiniteLine(angle=90, pen=pg.mkPen("#808080", style=Qt.PenStyle.DashLine))
        self.plot.addItem(self.curseur, ignoreBounds=True)
        self.plot.scene().sigMouseMoved.connect(self._souris)
        self.plot.sigXRangeChanged.connect(lambda *_: self._dessiner_raies())
        self.bande = BandeCouleur()
        self.bande.setXLink(self.plot)
        boite = QWidget()
        bl = QVBoxLayout(boite)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        bl.addWidget(self.plot, 1)
        bl.addWidget(self.bande)
        lay.addWidget(Creux(boite), 1)
        bas = QHBoxLayout()
        self.l_info = QLabel("")
        self.l_info.setWordWrap(True)
        bas.addWidget(self.l_info, 1)
        self.l_curseur = QLabel("")
        self.l_curseur.setMinimumWidth(240)
        bas.addWidget(self.l_curseur)
        b0 = QPushButton("Tout voir")
        b0.clicked.connect(lambda: self.plot.autoRange())
        bas.addWidget(b0)
        b_sup = QPushButton("Superposer…")
        b_sup.setToolTip("Superposer un autre spectre 1D (référence, autre nuit)")
        b_sup.clicked.connect(self.superposer)
        bas.addWidget(b_sup)
        b1 = QPushButton("Enregistrer")
        b1.setToolTip("Spectre en FITS 1D et en texte, et image PNG du graphique")
        b1.clicked.connect(self.enregistrer_courant)
        bas.addWidget(b1)
        lay.addLayout(bas)
        self.onglets.addTab(w, "Spectre")

    def _onglet_image(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        haut = QHBoxLayout()
        haut.addWidget(QLabel("Montrer :"))
        self.c_image = QComboBox()
        self.c_image.currentIndexChanged.connect(self._image_choisie)
        haut.addWidget(self.c_image, 1)
        lay.addLayout(haut)
        self.v_image = VueImage()
        lay.addWidget(Creux(self.v_image), 1)
        self.onglets.addTab(w, "Image")

    def _onglet_etalon(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.l_etalon = QLabel("")
        self.l_etalon.setObjectName("grand")
        lay.addWidget(self.l_etalon)
        sp = QSplitter(Qt.Orientation.Horizontal)
        self.p_res = pg.PlotWidget()
        self.p_res.setLabel("bottom", "Longueur d'onde (Å)")
        self.p_res.setLabel("left", "Écart (Å)")
        self.p_res.getAxis("left").enableAutoSIPrefix(False)
        self.p_res.showGrid(x=True, y=True, alpha=0.3)
        self.pts_res = pg.ScatterPlotItem(size=7, pen=pg.mkPen("#000080"), brush=pg.mkBrush("#4060FF"))
        self.p_res.addItem(self.pts_res)
        self.p_res.addLine(y=0, pen=pg.mkPen("#808080"))
        sp.addWidget(Creux(self.p_res))
        self.t_etalon = QTableWidget(0, 4)
        self.t_etalon.setHorizontalHeaderLabels(["x (px)", "λ (Å)", "Raie", "Écart (Å)"])
        self.t_etalon.verticalHeader().setVisible(False)
        self.t_etalon.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        sp.addWidget(Creux(self.t_etalon))
        sp.setSizes([700, 400])
        lay.addWidget(sp, 1)
        self.onglets.addTab(w, "Étalonnage")

    def _onglet_ordres(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel("Chaque ordre de l'échelle, divisé par le plat, avant raccord "
                             "(couleurs alternées pour voir les recouvrements)."))
        self.p_ordres = pg.PlotWidget()
        self.p_ordres.setLabel("bottom", "Longueur d'onde (Å)")
        self.p_ordres.showGrid(x=True, y=True, alpha=0.25)
        lay.addWidget(Creux(self.p_ordres), 1)
        self.onglets.addTab(w, "Ordres")

    # -------------------------------------------------------------- combiner
    CASES = [("#C00000", "ROUGE"), ("#008000", "VERT"), ("#0000C0", "BLEU"),
             ("#B08800", "JAUNE"), ("#800080", "VIOLET"), ("#008080", "CYAN")]

    def _onglet_combiner(self) -> None:
        w = QWidget()
        lay = QHBoxLayout(w)
        gauche = QWidget()
        gl = QVBoxLayout(gauche)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(QLabel("Une case par spectre : autre nuit, autre réglage du réseau,\n"
                            "autre instrument. Le poids dit combien il compte."))
        self.cases = []
        for coul, nom in self.CASES:
            boite = QFrame()
            boite.setFrameShape(QFrame.Shape.Panel)
            boite.setFrameShadow(QFrame.Shadow.Raised)
            boite.setLineWidth(2)
            bl = QGridLayout(boite)
            bl.setContentsMargins(4, 4, 4, 4)
            # ligne 1 : bande de couleur (nom, facteur, vitesse) et coche ; ligne 2 : spectre, poids, fichier
            bande = QWidget()
            bande.setStyleSheet(f"background: {coul}; color: #FFFFFF; font-weight: bold;")
            bdl = QHBoxLayout(bande)
            bdl.setContentsMargins(6, 2, 6, 2)
            bdl.addWidget(QLabel(nom))
            bdl.addStretch(1)
            echelle = QLabel("")
            bdl.addWidget(echelle)
            actif = QCheckBox()
            actif.setChecked(True)
            actif.setToolTip("Décocher pour laisser ce spectre de côté")
            bl.addWidget(bande, 0, 0, 1, 3)
            bl.addWidget(actif, 0, 3)
            choix = QComboBox()
            choix.setMinimumWidth(190)
            bl.addWidget(choix, 1, 0)
            poids = QDoubleSpinBox()
            poids.setRange(0, 10)
            poids.setSingleStep(0.1)
            poids.setValue(1.0)
            poids.setPrefix("poids ")
            poids.setMinimumWidth(125)
            poids.setToolTip("Poids du spectre : combien il compte dans le résultat")
            bl.addWidget(poids, 1, 1)
            b = QPushButton("Fichier…")
            bl.addWidget(b, 1, 2, 1, 2)
            bl.setColumnStretch(0, 1)
            case = {"couleur": coul, "choix": choix, "poids": poids, "actif": actif, "echelle": echelle}
            choix.currentIndexChanged.connect(self._apercu_combi)
            poids.valueChanged.connect(self._apercu_combi)
            actif.toggled.connect(self._apercu_combi)
            b.clicked.connect(lambda _=False, c=case: self._case_fichier(c))
            self.cases.append(case)
            gl.addWidget(boite)
        gl.addWidget(QLabel("Façon d'assembler :"))
        self.c_combi = QComboBox()
        for k, t in P.MODES_COMBI.items():
            self.c_combi.addItem(t, k)
        self.c_combi.currentIndexChanged.connect(self._apercu_combi)
        gl.addWidget(self.c_combi)
        self.k_helio = QCheckBox("Corriger du mouvement de la Terre")
        self.k_helio.setToolTip("Correction héliocentrique appliquée à chaque spectre avant de combiner :\n"
                                "les raies de nuits différentes tombent au même endroit.")
        self.k_helio.setChecked(True)
        self.k_helio.toggled.connect(self._apercu_combi)
        gl.addWidget(self.k_helio)
        self.b_combiner = QPushButton("COMBINER")
        self.b_combiner.setObjectName("BoutonGo")
        self.b_combiner.clicked.connect(self.combiner)
        gl.addWidget(self.b_combiner)
        gl.addStretch(1)
        gauche.setMaximumWidth(480)
        lay.addWidget(gauche)
        droite = QWidget()
        dl = QVBoxLayout(droite)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(0)
        self.p_combi = pg.PlotWidget()
        self.p_combi.setLabel("bottom", "Longueur d'onde (Å)")
        self.p_combi.getAxis("bottom").enableAutoSIPrefix(False)
        self.p_combi.showGrid(x=True, y=True, alpha=0.25)
        self.bande_combi = BandeCouleur()
        self.bande_combi.setXLink(self.p_combi)
        dl.addWidget(self.p_combi, 1)
        dl.addWidget(self.bande_combi)
        lay.addWidget(Creux(droite), 1)
        self.onglets.addTab(w, "Combiner")
        self._combi_resultat = None

    def _remplir_cases(self) -> None:
        noms = [r.objet + ("" if r.mode == "fichier" else f"  ({r.n_poses} poses)") for r in self.resultats]
        for c in self.cases:
            avant = c["choix"].currentData()
            c["choix"].blockSignals(True)
            c["choix"].clear()
            c["choix"].addItem("— vide —", -1)
            for i, n in enumerate(noms):
                c["choix"].addItem(n, i)
            j = c["choix"].findData(avant) if avant is not None else 0
            c["choix"].setCurrentIndex(max(0, j))
            c["choix"].blockSignals(False)

    def _case_fichier(self, case) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Spectre 1D", self.dossier or self.dernier or os.path.expanduser("~"),
                                           "Spectres (*.fits *.fit *.fts *.dat *.txt *.csv)")
        if not f:
            return
        try:
            self._ajouter_spectre_fichier(f, montrer=False)
        except Exception as e:
            QMessageBox.warning(self, "SpectroLab", f"Lecture impossible : {e}")
            return
        case["choix"].setCurrentIndex(case["choix"].count() - 1)

    def _entrees_combi(self):
        out = []
        for c in self.cases:
            i = c["choix"].currentData()
            c["echelle"].setText("")
            if i is None or i < 0 or i >= len(self.resultats) or not c["actif"].isChecked():
                continue
            r = self.resultats[i]
            out.append((c, r))
        return out

    def _lam_combi(self, r) -> tuple:
        """λ à combiner et texte de la case : corrigées du mouvement de la Terre si demandé."""
        if not self.k_helio.isChecked():
            return r.lam, ""
        if r.helio_appliquee:
            return r.lam, "déjà corrigé"
        if r.v_helio is None:
            return r.lam, "vitesse inconnue"
        return P.ramener_au_soleil(r.lam, r.v_helio), f"{r.v_helio:+.1f} km/s"

    def _apercu_combi(self) -> None:
        self.p_combi.clear()
        entrees = [(c, r, *self._lam_combi(r)) for c, r in self._entrees_combi()]
        for c, r, lam, _ in entrees:
            self.p_combi.plot(lam, r.flux, pen=pg.mkPen(c["couleur"], width=1), connect="finite")
        self._combi_resultat = None
        if len(entrees) < 2:
            self.bande_combi.img.clear()
            if entrees:
                c, r, lam, t = entrees[0]
                c["echelle"].setText(t)
                self._cadrer_combi(lam, r.flux)
            return
        try:
            g, fl, k = P.combiner([(lam, r.flux, c["poids"].value()) for c, r, lam, _ in entrees],
                                  self.c_combi.currentData())
        except ValueError as e:
            self.etat.setText(str(e))
            return
        actifs = [e for e in entrees if e[0]["poids"].value() > 0]
        for (c, r, lam, t), kk in zip(actifs, k):
            c["echelle"].setText(f"× {kk:.3g}" + (f" · {t}" if t else ""))
        # les entrées sont redessinées au niveau commun, le résultat en noir par-dessus
        self.p_combi.clear()
        for (c, r, lam, _), kk in zip(actifs, k):
            self.p_combi.plot(lam, r.flux * kk, pen=pg.mkPen(c["couleur"], width=1), connect="finite")
        self.p_combi.plot(g, fl, pen=pg.mkPen("#000000", width=1.5), connect="finite")
        self.bande_combi.montrer(g, fl)
        self._cadrer_combi(g, fl)
        self._combi_resultat = (g, fl, actifs)

    def _cadrer_combi(self, lam, fl) -> None:
        ok = np.isfinite(fl)
        if not ok.any():
            return
        lo, hi = np.nanpercentile(fl, [1, 99])
        self.p_combi.setXRange(float(np.nanmin(lam[ok])), float(np.nanmax(lam[ok])), padding=0.01)
        self.p_combi.setYRange(min(0.0, float(lo)), float(hi) * 1.15, padding=0)

    def combiner(self) -> None:
        self._apercu_combi()
        if self._combi_resultat is None:
            QMessageBox.information(self, "SpectroLab", "Mettre au moins deux spectres dans les cases.")
            return
        g, fl, actifs = self._combi_resultat
        noms = " + ".join(r.objet for _, r, _, _ in actifs)
        fl = fl / np.nanpercentile(fl, 99)
        premier = actifs[0][1]
        texte = f"{self.c_combi.currentText().split(' (')[0]} de {len(actifs)} spectres : {noms}"
        sans = [r.objet for _, r, _, t in actifs if t == "vitesse inconnue"]
        corrige = self.k_helio.isChecked() and not sans
        if self.k_helio.isChecked():
            texte += " · corrigés du mouvement de la Terre" if not sans else \
                f" · pas de correction héliocentrique pour {', '.join(sans)} (position ou lieu absents)"
        r = P.Resultat(objet=f"Combiné {noms}", mode="combine", lam=g, flux=fl,
                       n_poses=sum(x.n_poses for _, x, _, _ in actifs),
                       expo_s=sum(x.expo_s for _, x, _, _ in actifs),
                       date=premier.date, entete=dict(premier.entete), etalon=texte,
                       helio_appliquee=corrige)
        if sans:
            QMessageBox.warning(self, "SpectroLab", "Correction héliocentrique impossible pour : "
                                + ", ".join(sans) + "\n(il manque la position de l'objet ou le lieu dans l'en-tête).")
        self.resultats.append(r)
        self._liste_resultats()
        try:
            fs = P.enregistrer(r, self._dossier_sortie())
            self.etat.setText(f"Spectre combiné enregistré : {fs[0]}")
        except OSError as e:
            self.etat.setText(f"Combiné, mais enregistrement impossible : {e}")
        self.l_res.setCurrentRow(len(self.resultats) - 1)
        self.onglets.setCurrentIndex(1)

    # -------------------------------------------------------------- mise à jour
    def chercher_maj(self, silencieux: bool) -> None:
        if self.fil_maj is not None and self.fil_maj.isRunning():
            return
        if self._maj_dispo and not silencieux:
            self._proposer_maj(self._maj_dispo, self._maj_notes)
            return
        self.fil_maj = FilMaj()
        self.fil_maj.trouve.connect(lambda t, n: self._maj_trouvee(t, n, silencieux))
        self.fil_maj.echec.connect(lambda e: None if silencieux else QMessageBox.information(
            self, "SpectroLab", f"Impossible de joindre GitHub : {e}"))
        self.fil_maj.start()

    def _maj_trouvee(self, tag: str, notes: str, silencieux: bool) -> None:
        if not tag:
            if not silencieux:
                QMessageBox.information(self, "SpectroLab", f"SpectroLab est à jour (version {MAJ.version_locale()}).")
            return
        self._maj_dispo, self._maj_notes = tag, notes
        self.b_maj.setText(f"{tag} disponible")
        self.b_maj.setObjectName("BoutonGo")
        self.b_maj.setStyle(self.b_maj.style())
        self.etat.setText(f"Une nouvelle version de SpectroLab ({tag}) est disponible : bouton en haut à droite.")
        if not silencieux:
            self._proposer_maj(tag, notes)

    def _proposer_maj(self, tag: str, notes: str) -> None:
        if self.fil is not None and self.fil.isRunning():
            QMessageBox.information(self, "SpectroLab", "Attendre la fin du traitement avant de mettre à jour.")
            return
        texte = f"Version installée : {MAJ.version_locale()}\nNouvelle version : {tag}"
        if notes:
            texte += "\n\nNouveautés :\n" + notes[:1500]
        texte += "\n\nInstaller maintenant ?"
        if QMessageBox.question(self, "SpectroLab : mise à jour", texte) != QMessageBox.StandardButton.Yes:
            return
        self.b_maj.setEnabled(False)
        self.b_maj.setText("Installation…")
        self.fil_maj = FilMaj(tag)
        self.fil_maj.installe.connect(self._maj_installee)
        self.fil_maj.start()

    def _maj_installee(self, ok: bool, message: str) -> None:
        self.b_maj.setEnabled(True)
        if not ok:
            self.b_maj.setText(f"{self._maj_dispo} disponible")
            QMessageBox.warning(self, "SpectroLab", f"Mise à jour non faite : {message}")
            return
        self._maj_dispo = ""
        self.b_maj.setText("Mise à jour")
        self.b_maj.setObjectName("")
        self.b_maj.setStyle(self.b_maj.style())
        QMessageBox.information(self, "SpectroLab", message + "\n\nFermer et rouvrir SpectroLab pour s'en servir.")

    # -------------------------------------------------------------- réglages, conf
    def _charger_conf(self) -> None:
        try:
            with open(CONF, encoding="utf-8") as fh:
                d = json.load(fh)
            for k, v in d.get("reglages", {}).items():
                if hasattr(self.reglages, k):
                    setattr(self.reglages, k, v)
            self.dernier = d.get("dernier", "")
        except (OSError, ValueError):
            self.dernier = ""

    def _sauver_conf(self) -> None:
        try:
            os.makedirs(os.path.dirname(CONF), exist_ok=True)
            with open(CONF, "w", encoding="utf-8") as fh:
                json.dump({"reglages": self.reglages.__dict__, "dernier": self.dossier or self.dernier}, fh,
                          indent=1, ensure_ascii=False)
        except OSError:
            pass

    def ouvrir_reglages(self) -> None:
        objets = sorted({p.objet for p in self.poses[F.ETOILE] if p.utilise})
        d = FenetreReglages(self.reglages, objets, self)
        if d.exec():
            self.reglages = d.valeurs()
            self._sauver_conf()

    # -------------------------------------------------------------- poses
    def ouvrir_dossier(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Dossier d'une nuit", self.dernier or os.path.expanduser("~"))
        if d:
            self.charger_dossier(d)

    def charger_dossier(self, d: str) -> None:
        self.vider()
        self.dossier = d
        self._sauver_conf()
        chemins = F.lister(d)
        if not chemins:
            QMessageBox.information(self, "SpectroLab", "Aucun fichier FITS dans ce dossier.")
            return
        self._journal(f"Dossier {d} : {len(chemins)} fichiers FITS")
        self._lancer(self.travail.classer, chemins)

    def ajouter_fichiers(self) -> None:
        fs, _ = QFileDialog.getOpenFileNames(self, "Poses FITS", self.dossier or self.dernier or os.path.expanduser("~"),
                                             "Images FITS (*.fits *.fit *.fts)")
        if fs:
            if not self.dossier:
                self.dossier = os.path.dirname(fs[0])
            self._lancer(self.travail.classer, fs)

    def vider(self) -> None:
        self.poses = {c: [] for c in F.CATEGORIES + [F.IGNORE]}
        self._rafraichir_tuiles()
        self.montrer_categorie(self.cat_courante)

    def _classe(self, res) -> None:
        connus = {p.chemin for c in self.poses for p in self.poses[c]}
        for c, l in res.items():
            for p in l:
                if p.chemin not in connus:
                    self.poses[c].append(p)
        n = sum(len(v) for v in self.poses.values())
        self._journal("Rangement : " + ", ".join(f"{F.NOMS[c]} {len(self.poses[c])}" for c in F.CATEGORIES))
        for c in F.CATEGORIES:
            for p in self.poses[c]:
                if p.note:
                    self._journal(f"  {p.nom} : {p.note}")
        self._rafraichir_tuiles()
        self.montrer_categorie(F.ETOILE)
        self.etat.setText(f"{n} poses rangées. Vérifier les tuiles, puis TRAITER.")

    def _rafraichir_tuiles(self) -> None:
        for c, t in self.tuiles.items():
            l = self.poses.get(c, [])
            t.compter(len(l), sum(p.utilise for p in l))
            t.setChecked(c == self.cat_courante)

    def montrer_categorie(self, c: str) -> None:
        self.cat_courante = c
        self._rafraichir_tuiles()
        self.onglets.setCurrentIndex(0)
        self.l_cat.setText(f"{F.NOMS[c]} — {len(self.poses[c])} poses")
        self.table.blockSignals(True)
        l = self.poses[c]
        self.table.setRowCount(len(l))
        for i, p in enumerate(l):
            k = QTableWidgetItem()
            k.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            k.setCheckState(Qt.CheckState.Checked if p.utilise else Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, k)
            vals = [p.nom, p.objet, f"{p.pose_s:g}", "" if p.temp is None else f"{p.temp:.1f}",
                    p.date.replace("T", " ")[:19], p.note]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(i, j + 1, it)
        self.table.resizeColumnToContents(0)
        for j in (2, 3, 4, 5):
            self.table.resizeColumnToContents(j)
        self.table.blockSignals(False)
        if l:
            self.table.setCurrentCell(0, 1)
            self.apercu(0)
        else:
            self.v_apercu.montrer(None, texte="")

    def _coche_changee(self, it: QTableWidgetItem) -> None:
        if it.column() != 0:
            return
        l = self.poses[self.cat_courante]
        if 0 <= it.row() < len(l):
            l[it.row()].utilise = it.checkState() == Qt.CheckState.Checked
            self._rafraichir_tuiles()

    def cocher(self, oui: bool) -> None:
        for p in self.poses[self.cat_courante]:
            p.utilise = oui
        self.montrer_categorie(self.cat_courante)

    def ranger(self) -> None:
        dest = self.c_ranger.currentData()
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows or dest == self.cat_courante:
            return
        l = self.poses[self.cat_courante]
        for r in rows:
            p = l.pop(r)
            p.categorie = dest
            p.utilise = dest != F.IGNORE
            self.poses[dest].append(p)
        self.montrer_categorie(self.cat_courante)

    def apercu(self, row: int) -> None:
        l = self.poses[self.cat_courante]
        if not (0 <= row < len(l)):
            return
        p = l[row]
        try:
            d = F.lire(p.chemin)
            red, _ = P._reduire(d, 1200)
            self.v_apercu.montrer(red, texte=f"{p.nom}  {d.shape[1]}×{d.shape[0]}")
        except Exception as e:
            self.v_apercu.montrer(None, texte=str(e))

    # -------------------------------------------------------------- traitement
    def _lancer(self, fonction, *args) -> None:
        if self.fil is not None and self.fil.isRunning():
            return
        self.fil = Fil(fonction, *args)
        self.fil.finished.connect(self._fil_fini)
        for b in (self.b_go, self.b_ouvrir, self.b_ajouter, self.b_vider):
            b.setEnabled(False)
        self.b_stop.setEnabled(fonction == self.travail.traiter)
        self.fil.start()

    def _fil_fini(self) -> None:
        for b in (self.b_go, self.b_ouvrir, self.b_ajouter, self.b_vider):
            b.setEnabled(True)
        self.b_stop.setEnabled(False)

    def traiter(self) -> None:
        if not any(p.utilise for p in self.poses[F.ETOILE]):
            QMessageBox.information(self, "SpectroLab", "Aucun objet coché : ouvrir d'abord le dossier d'une nuit.")
            return
        self.reglages.mode = self.c_mode.currentData()
        self._sauver_conf()
        self.journal.clear()
        self.barre.setValue(0)
        self.onglets.setCurrentWidget(self.journal)
        self._lancer(self.travail.traiter, self.poses, self.reglages)

    def _journal(self, t: str) -> None:
        self.journal.appendPlainText(t)

    def _progres(self, t: str, f: float) -> None:
        self.etat.setText(t)
        self.barre.setValue(int(1000 * max(0.0, min(1.0, f))))

    def _erreur(self, t: str) -> None:
        self.barre.setValue(0)
        premiere = t.split("\n")[0]
        self.etat.setText(premiere)
        self._journal("ERREUR : " + t)
        QMessageBox.warning(self, "SpectroLab", premiere)

    def _dossier_sortie(self) -> str:
        if self.reglages.dossier_sortie:
            return self.reglages.dossier_sortie
        return os.path.join(self.dossier or os.path.expanduser("~"), "SpectroLab")

    def _fini(self, res, maitres) -> None:
        self.barre.setValue(1000)
        self.maitres = maitres
        # les objets déjà là sont remplacés, les autres gardés (spectres ouverts à la main)
        noms = {r.objet for r in res}
        self.resultats = [r for r in self.resultats if r.objet not in noms] + list(res)
        dossier = self._dossier_sortie()
        for r in res:
            try:
                fs = P.enregistrer(r, dossier)
                self._journal(f"Enregistré : {fs[0]}")
            except OSError as e:
                self._journal(f"{r.objet} : enregistrement impossible ({e})")
        self._liste_resultats()
        self.c_image.blockSignals(True)
        self.c_image.clear()
        for r in self.resultats:
            if r.image is not None:
                self.c_image.addItem(f"{r.objet} : poses empilées", "res:" + r.objet)
        for k in self.maitres:
            self.c_image.addItem(k, "maitre:" + k)
        self.c_image.blockSignals(False)
        self.etat.setText(f"{len(res)} spectres prêts, enregistrés dans {dossier}")
        # échelle : spectre divisé par le tungstène, on le montre ramené au continu
        if res and all(r.mode == "echelle" for r in res):
            self.k_norm.blockSignals(True)
            self.k_norm.setChecked(True)
            self.k_norm.blockSignals(False)
        if self.resultats:
            self.l_res.setCurrentRow(len(self.resultats) - len(res))
            self.onglets.setCurrentIndex(1)

    def _liste_resultats(self) -> None:
        self.l_res.blockSignals(True)
        self.l_res.clear()
        genres = {"echelle": "échelle", "fente": "fente", "combine": "combiné", "fichier": "fichier"}
        for r in self.resultats:
            if r.mode == "fichier":
                t = f"{r.objet}\nouvert depuis un fichier"
            else:
                t = f"{r.objet}\n{r.n_poses} poses · {r.expo_s:g} s · {genres.get(r.mode, r.mode)}"
            self.l_res.addItem(QListWidgetItem(t))
        self.l_res.blockSignals(False)
        self._remplir_cases()

    # -------------------------------------------------------------- affichage du spectre
    def _courant(self) -> Optional[P.Resultat]:
        i = self.l_res.currentRow()
        return self.resultats[i] if 0 <= i < len(self.resultats) else None

    def montrer_resultat(self, i: int) -> None:
        if not (0 <= i < len(self.resultats)):
            return
        r = self.resultats[i]
        lam, fl = r.lam, r.flux.copy()
        if self.k_norm.isChecked():
            ok = np.isfinite(fl)
            c = np.full_like(fl, np.nan)
            pas = float(np.nanmedian(np.diff(lam)))
            larg = int(max(31, (60.0 if r.mode == "echelle" else 250.0) / pas)) | 1
            c[ok] = continu(fl[ok], largeur=larg)
            fl = np.where(c > 0, fl / c, np.nan)
        self.courbe.setData(lam, fl, connect="finite")
        self.courbe2.setData([], [])
        self.bande.montrer(lam, fl)
        ok = np.isfinite(fl)
        if ok.any():
            lo, hi = np.nanpercentile(fl, [0.2, 99.8])
            self.plot.setXRange(float(np.nanmin(lam[ok])), float(np.nanmax(lam[ok])), padding=0.01)
            self.plot.setYRange(min(0.0, float(lo)), float(hi) * 1.08, padding=0)
        self.l_obj.setText(f"{r.objet}  —  {r.date.replace('T', ' ')[:16]}")
        self.l_obj.setToolTip(r.objet)
        if r.helio_appliquee:
            vh = "" if "mouvement de la Terre" in r.etalon else " · corrigé du mouvement de la Terre"
        else:
            vh = f" · correction héliocentrique {r.v_helio:+.2f} km/s (non appliquée)" if r.v_helio is not None else ""
        self.l_info.setText(f"{r.n_poses} poses, {r.expo_s:g} s en tout · {np.nanmin(r.lam):.0f}–{np.nanmax(r.lam):.0f} Å, "
                            f"pas {np.nanmedian(np.diff(r.lam)):.3f} Å · {r.etalon}{vh}")
        self._dessiner_raies()
        # étalonnage
        self.l_etalon.setText(f"{r.objet} : {r.etalon}")
        pts = r.points_etalon
        self.pts_res.setData([p[1] for p in pts], [p[3] for p in pts])
        self.t_etalon.setRowCount(len(pts))
        for j, (x, l, n, e) in enumerate(sorted(pts, key=lambda p: p[1])):
            for k, v in enumerate([f"{x:.2f}", f"{l:.3f}", n, f"{e:+.3f}"]):
                self.t_etalon.setItem(j, k, QTableWidgetItem(v))
        # ordres
        self.p_ordres.clear()
        for k, (m, l, f) in enumerate(r.ordres):
            coul = "#000080" if k % 2 == 0 else "#C04000"
            self.p_ordres.plot(l, f, pen=pg.mkPen(coul, width=1), connect="finite")
        self.onglets.setTabEnabled(4, bool(r.ordres))
        # image
        i_img = self.c_image.findData("res:" + r.objet)
        if i_img >= 0:
            self.c_image.setCurrentIndex(i_img)
            self._image_choisie(i_img)

    def _image_choisie(self, i: int) -> None:
        d = self.c_image.itemData(i)
        if not d:
            return
        d = d.split(":", 1)
        if d[0] == "res":
            r = next((x for x in self.resultats if x.objet == d[1]), None)
            if r is not None and r.image is not None:
                self.v_image.montrer(r.image, r.traces, f"{r.objet} (réduite ×{r.reduction})")
        else:
            img = self.maitres.get(d[1])
            if img is not None:
                red, k = P._reduire(img)
                self.v_image.montrer(red, None, f"{d[1]} (réduite ×{k})")

    def _dessiner_raies(self) -> None:
        for m in self.marques:
            self.plot.removeItem(m)
        self.marques = []
        r = self._courant()
        if r is None:
            return
        (x0, x1), (y0, y1) = self.plot.viewRange()
        ecart_min = (x1 - x0) * 0.018
        dernier: Dict[int, float] = {}
        vus: Dict[str, float] = {}
        n = 0
        for lam, nom, fam in sorted(RA.RAIES):
            if not self.k_raies[fam].isChecked() or not (x0 <= lam <= x1):
                continue
            coul = RA.FAMILLES[fam][1]
            ligne = pg.InfiniteLine(pos=lam, angle=90, pen=pg.mkPen(coul, width=1, style=Qt.PenStyle.DotLine))
            self.plot.addItem(ligne, ignoreBounds=True)
            self.marques.append(ligne)
            # une seule étiquette pour un groupe (Mg b, doublet du sodium…)
            if nom in vus and abs(lam - vus[nom]) < 25:
                continue
            vus[nom] = lam
            niveau = next((k for k in range(4) if lam - dernier.get(k, -1e9) > ecart_min), None)
            if niveau is None:
                continue
            dernier[niveau] = lam
            t = pg.TextItem(nom, color=coul, anchor=(0.5, 0.0))
            t.setPos(lam, y1 - (y1 - y0) * (0.01 + 0.045 * niveau))
            self.plot.addItem(t, ignoreBounds=True)
            self.marques.append(t)
            n += 1

    def _souris(self, pos) -> None:
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        p = self.plot.plotItem.vb.mapSceneToView(pos)
        self.curseur.setPos(p.x())
        r = self._courant()
        if r is None:
            return
        ok = np.isfinite(r.flux)
        if not ok.any():
            return
        f = float(np.interp(p.x(), r.lam[ok], r.flux[ok]))
        self.l_curseur.setText(f"λ = {p.x():.2f} Å   flux = {f:.4g}")

    # -------------------------------------------------------------- fichiers de spectres
    def ouvrir_spectre(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Spectre 1D", self.dossier or self.dernier or os.path.expanduser("~"),
                                           "Spectres (*.fits *.fit *.fts *.dat *.txt *.csv)")
        if not f:
            return
        try:
            self._ajouter_spectre_fichier(f, montrer=True)
        except Exception as e:
            QMessageBox.warning(self, "SpectroLab", f"Lecture impossible : {e}")

    def _ajouter_spectre_fichier(self, f: str, montrer: bool) -> None:
        lam, fl, nom = P.lire_spectre(f)
        fl = fl / np.nanpercentile(fl, 99)
        v, deja = P.vitesse_fichier(f)
        r = P.Resultat(objet=nom, mode="fichier", lam=lam, flux=fl, n_poses=0, expo_s=0, date="", entete={},
                       etalon=os.path.basename(f), v_helio=v, helio_appliquee=deja)
        self.resultats.append(r)
        self._liste_resultats()
        if montrer:
            self.l_res.setCurrentRow(len(self.resultats) - 1)
            self.onglets.setCurrentIndex(1)

    def superposer(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Spectre à superposer", self.dossier or os.path.expanduser("~"),
                                           "Spectres (*.fits *.fit *.fts *.dat *.txt *.csv)")
        if not f:
            return
        try:
            lam, fl, nom = P.lire_spectre(f)
        except Exception as e:
            QMessageBox.warning(self, "SpectroLab", f"Lecture impossible : {e}")
            return
        r = self._courant()
        if r is not None:
            # même niveau que le spectre affiché, sur la partie commune
            a, b = max(np.nanmin(lam), np.nanmin(r.lam)), min(np.nanmax(lam), np.nanmax(r.lam))
            m1 = (r.lam > a) & (r.lam < b)
            m2 = (lam > a) & (lam < b)
            if m1.any() and m2.any():
                fl = fl * np.nanmedian(r.flux[m1]) / np.nanmedian(fl[m2])
        self.courbe2.setData(lam, fl, connect="finite")
        self.etat.setText(f"Superposé : {nom} (en orange)")

    def enregistrer_courant(self) -> None:
        r = self._courant()
        if r is None:
            return
        d = QFileDialog.getExistingDirectory(self, "Enregistrer dans", self._dossier_sortie())
        if not d:
            return
        try:
            fs = P.enregistrer(r, d)
            png = os.path.splitext(fs[0])[0] + ".png"
            self.plot.grab().save(png)
            self.etat.setText("Enregistré : " + ", ".join(os.path.basename(x) for x in fs + [png]))
        except OSError as e:
            QMessageBox.warning(self, "SpectroLab", f"Enregistrement impossible : {e}")

    def closeEvent(self, ev) -> None:  # noqa: N802
        self.travail.arreter()
        if self.fil is not None:
            self.fil.wait(3000)
        self._sauver_conf()
        super().closeEvent(ev)
