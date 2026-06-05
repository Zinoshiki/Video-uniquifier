# Spoofer iPhone 17 — Vidéo & Photo

Génère des **variantes uniques et iPhone-17-authentiques** de vidéos (Reels/TikTok) et de
photos, pour du repost de masse sans se faire flagger. Joue sur les trois terrains de
détection : **visuel** (anti-clustering PDQ/TMK), **audio**, et **métadonnées** (EXIF /
QuickTime / encodeur).

- `video_uniquifier.py` — moteur vidéo (HEVC/MOV, métadonnées iPhone 17 calibrées au byte)
- `photo_uniquifier.py` — moteur photo (JPEG, EXIF + MakerNote + ICC iPhone 17 calibrés)
- `api_server.py` + `frontend/` — **interface web** (vidéo + photo, file d'attente) ← UI principale
- `shared.py` — helpers communs sans dépendance UI (statut deps, villes, checker métadonnées)

> ⚠️ Chaque variante est garantie unique : un *gatekeeper* (PDQ 256-bit de Meta + SHA-256/MD5)
> refuse tout doublon — il préfère produire moins de variantes que deux identiques.

---

## 1. Prérequis système (à installer AVANT les dépendances Python)

Trois outils externes, **pas** installables via pip :

| Outil | Version | Rôle |
|---|---|---|
| **Python** | ≥ 3.9 (testé 3.12) | exécution |
| **ffmpeg** | ≥ 5.0, **compilé avec libx265** | encodage vidéo HEVC |
| **exiftool** | ≥ 12 | injection des métadonnées |

### Windows
1. **Python** : https://www.python.org/downloads/ — coche *« Add Python to PATH »* à l'install.
2. **ffmpeg** : télécharge un build *« essentials »* ou *« full »* sur https://www.gyan.dev/ffmpeg/builds/
   (les deux incluent libx265). Décompresse, puis ajoute le dossier `bin\` au **PATH** Windows.
3. **exiftool** : https://exiftool.org/ — télécharge le *« Windows Executable »*, renomme
   `exiftool(-k).exe` en `exiftool.exe`, place-le dans un dossier du PATH (ex. `C:\Windows`).

### macOS (Mac mini de déploiement)
```bash
brew install ffmpeg exiftool python
```
(ffmpeg de Homebrew inclut libx265.)

### Vérifier que tout est dans le PATH
```bash
ffmpeg -version      # doit afficher "libx265" dans la ligne configuration
exiftool -ver
python --version
```

---

## 2. Dépendances Python

Depuis le dossier du projet :
```bash
python -m pip install -r requirements.txt
```
Installe : Pillow, numpy, **pdqhash**, tqdm (moteur) +
fastapi, uvicorn, python-multipart, pydantic (interface web).

> 💡 **Recommandé : un environnement virtuel**
> ```bash
> python -m venv .venv
> # Windows :
> .venv\Scripts\activate
> # macOS :
> source .venv/bin/activate
> python -m pip install -r requirements.txt
> ```

---

## 3. Fichiers requis au runtime

À garder dans le dossier (ne pas supprimer) :
- `iphone17_photo_template.jpg` — donneur de métadonnées photo (EXIF + MakerNote + ICC iPhone 17 24MP)
- `cities.json` — pool de villes GPS

Les fichiers `*_ref_*.mov` / `*_ref_*.jpeg` / `jpeg24mp_*.jpeg` sont des **archives de
calibration** (références iPhone réelles) — utiles pour recalibrer, pas requis à l'exécution.

---

## 4. Lancement

### A. Ligne de commande (le plus simple pour tester)

**Vidéo :**
```bash
python video_uniquifier.py reel.mp4 -n 50 -o variants -p account
#   -n  nombre de variantes      -o dossier sortie     -p préfixe
#   --speed   variation de vitesse ±7%
#   --flip    miroir horizontal (×2 capacité ; contenu SANS texte uniquement)
#   --cities cities.json
```

**Photo :**
```bash
python photo_uniquifier.py photo.jpg -n 50 -o photo_variants -p img
#   --flip     miroir horizontal (×2 ; sans texte)
#   --no-gps   ne pas écrire de GPS
#   --cities cities.json
```

### B. Interface web (vidéo + photo, file d'attente) — `http://127.0.0.1:7861`
C'est **l'interface principale**.
```bash
python api_server.py
```
Windows : double-clique **`start_web.bat`**. Arrêt : `Ctrl+C` dans la console.

> Les helpers communs (statut deps, villes, checker métadonnées) vivent dans `shared.py`
> (importés par `api_server.py`) — pas d'interface à lancer séparément.

---

## 5. Vérifier l'authenticité d'une sortie

Les interfaces ont un onglet « Check Metadata ». En Python :
```python
from app import check_metadata_ui                     # vidéo (.mov)
from photo_uniquifier import check_photo_metadata     # photo (.jpg)
print(check_photo_metadata("photo_variants/img_001.jpg"))
# → rapport 16/16 « Authentic iPhone 17 photo »
```

---

## 6. Limites connues (impossibles sans hardware Apple)

Le re-encode serveur d'Instagram détruit de toute façon ces éléments ; ils ne sont donc
pas répliqués :
- **Vidéo** : codec audio spatial `apac`, bitstream HEVC VideoToolbox, certaines mebx tracks
  (visage/illuminance) — nécessitent un vrai iPhone.
- **Photo** : extras ProRAW/HDR (MPF, AROT, gain-map) — absents d'un JPEG iPhone standard.

Tout le reste (métadonnées, empreinte encodeur DQT, structure des atomes, ICC, PDQ) est
répliqué fidèlement.

---

## 7. Notes de performance / capacité

- **Vitesse** : GPU auto-détecté (NVENC/AMF) ; sinon CPU x265. Traitement parallèle.
- **Capacité par source** : limitée par l'espace PDQ « invisible ». Pour des centaines de
  variantes, activer `--flip` (contenu sans texte) ou utiliser **plusieurs sources**.
- **Seuil anti-Meta** : `PDQ_MIN_DISTANCE = 31` (juste au-dessus du seuil de match Meta de 30).
