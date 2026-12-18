# SpectroLab

Traitement des spectres astronomiques : des poses brutes de la nuit aux spectres étalonnés.
Fait pour les spectrographes à fente (Star'Ex, LHIRES, Alpy, LISA…) et les spectrographes échelle (eShel).

![SpectroLab](captures/spectre.png)

## Installer

Sur Ubuntu 24.04 ou plus récent, Debian 13 ou plus récent : télécharger
**[spectrolab_all.deb](https://github.com/jbandrivet/spectrolab/releases/latest/download/spectrolab_all.deb)**,
puis, dans le dossier du téléchargement :

    sudo apt install ./spectrolab_all.deb

SpectroLab est alors dans le menu des applications.

### Sans le .deb

Il faut un PC sous Linux et Python 3 (essayé avec Python 3.14).

    git clone https://github.com/jbandrivet/spectrolab.git
    cd spectrolab
    python3 -m venv venv
    venv/bin/pip install -r requirements.txt
    venv/bin/python -I main.py [dossier des poses]

Pour l'avoir dans le menu des applications : `./installer_lanceur.sh venv/bin/python`.

## Mise à jour

SpectroLab regarde tout seul, au démarrage, s'il existe une version plus récente sur GitHub.
Si oui, le bouton **Mise à jour** (en haut à droite) devient vert : un clic montre les nouveautés
et installe. Installé par le .deb : le nouveau .deb est téléchargé et installé (mot de passe
demandé). Dossier cloné avec git : `git pull` ; dossier copié : l'ancienne version est gardée
dans `.version_precedente/`. Les réglages ne sont pas touchés.

## Utilisation

1. **Ouvrir un dossier…** : le dossier d'une nuit, avec toutes les poses en FITS.
   Les poses sont rangées toutes seules dans les tuiles de couleur :
   OFFSETS, NOIRS, FLATS (tungstène), LAMPES (néon, ThAr), OBJETS.
   Le rangement lit l'en-tête, le nom du fichier, puis l'image elle-même :
   une pose notée « Flat » qui montre des raies va avec les lampes.
2. Cliquer sur une tuile pour voir ses poses. Décocher celles qui sont ratées, ou les
   ranger ailleurs (« Ranger la sélection dans »).
3. **TRAITER**. Les spectres sont enregistrés dans le sous-dossier `SpectroLab`
   du dossier des poses (ou ailleurs, voir Réglages) :
   un FITS 1D à pas constant (CRVAL1, CDELT1) et un fichier texte à deux colonnes.

Onglets : **Spectre** (raies connues, bande de couleur, normalisation, superposition),
**Image** (poses empilées avec les traces, poses maîtresses), **Étalonnage** (raies
retenues et écarts), **Ordres** (échelle : chaque ordre avant raccord), **Combiner**,
**Journal**.

## Combiner plusieurs spectres

Six cases de couleur (rouge, vert, bleu, jaune, violet, cyan). Dans chaque case, un spectre :
un résultat de la nuit ou un fichier FITS / texte. Chaque case a un poids et une coche.
L'aperçu montre chaque spectre dans la couleur de sa case et le résultat en noir.
Trois façons d'assembler :
- **Raccord** : domaines différents (Star'Ex réglé sur le bleu puis sur le rouge, eShel + Star'Ex…),
  les jonctions sont fondues ;
- **Moyenne pondérée** : même domaine (plusieurs nuits, plusieurs séries) ;
- **Somme** : flux additionnés, seulement sur la partie commune.
Les spectres sont mis au niveau du premier avant d'être assemblés (facteur affiché dans la case).
Avec « Corriger du mouvement de la Terre » (coché d'office), chaque spectre est d'abord corrigé
de la vitesse de la Terre (correction héliocentrique, affichée dans la case) : les raies de nuits
différentes tombent au même endroit. Il faut la position de l'objet, le lieu et la date dans l'en-tête ;
un spectre déjà corrigé (VHELIOAP, ou BSS_VHEL non nul) n'est pas corrigé deux fois.
Le spectre combiné est enregistré avec VHELIOAP = T.
COMBINER ajoute le résultat à la liste et l'enregistre.

## Ce que fait le traitement

Commun : offset maître (médiane), noir maître (médiane, ramené au temps de pose),
flat et lampe maîtres, empilement des objets avec rejet des rayons cosmiques.

**Fente longue**
- trace de l'étoile suivie le long du spectre, poses alignées entre elles ;
- inclinaison des raies mesurée sur la lampe et corrigée ;
- extraction avec retrait du fond de ciel pris de part et d'autre ;
- étalonnage : sur la lampe s'il y en a une, sinon sur les raies de Balmer d'une étoile
  chaude de la nuit (type A) ; les autres objets sont recalés avec les bandes de l'oxygène
  de l'air (6870 et 7605 Å) et Hα quand il est en émission (le spectre glisse pendant la nuit) ;
- réponse de l'instrument tirée de l'étoile de référence (type spectral à choisir).

**Échelle**
- ordres suivis sur le tungstène ;
- numéros d'ordre et loi de dispersion retrouvés seuls à partir de la lampe ThAr et
  d'un modèle du réseau (79 traits/mm, blaze 63°, chambre 85 mm pour l'eShel : voir Réglages) ;
- ajustement λ(x, m) sur plusieurs centaines de raies ThAr ;
- division par le tungstène, raccord des ordres en un seul spectre.

## Essais sur de vraies poses (août 2026)

- Star'Ex (dossier 20260804) : 5 objets en 14 s, étalonnage sur 11 Peg (9 raies,
  écart moyen 0,16 Å, 1,87 Å/px), recalage de +39 à +40 Å des objets pris plus tard.
- eShel (dossier OHP) : 16 Cyg et HD 189733 en 80 s, ordres 58 à 28 (3945–8094 Å),
  773 raies ThAr, écart moyen 0,015 Å.
- L'étalonnage sur lampe néon n'a été essayé que sur des poses néon simulées.

## Fichiers

- `fits_io.py` : lecture, rangement, empilement
- `fente.py` : fente longue
- `echelle.py` : échelle
- `pipeline.py` : enchaînement des étapes, enregistrement
- `app.py`, `theme95.py` : interface
- `raies.py` : raies à repérer, couleur d'une longueur d'onde
- `donnees/thar.dat`, `donnees/henear.dat` : listes de raies d'IRAF (iraf-community, linelists)
- `mise_a_jour.py` : mise à jour depuis les versions publiées sur GitHub
- `paquet/` : fabrication du .deb (programme en Rust)

## Publier une version

Changer `VERSION`, envoyer sur GitHub, puis fabriquer le .deb et le joindre à la version
(sans lui, la mise à jour ne marche pas chez ceux qui ont installé le .deb) :

    mkdir -p dist && rustc -O paquet/faire_deb.rs -o dist/faire_deb && dist/faire_deb
    gh release create vX.Y.Z dist/*.deb --title "SpectroLab X.Y.Z" --notes "ce qui change"

## Licence

GPL v3 (voir `LICENSE`).
