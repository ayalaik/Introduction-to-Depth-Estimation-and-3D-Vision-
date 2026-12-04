# Sujet 23 - Estimation de profondeur et vision 3D

Le projet utilise KITTI Stereo 2015. Placez les dossiers `training` et `testing` dans `data/KITTI`, avec les images `image_2` et `image_3`, la calibration `calib_cam_to_cam` et les masques `training/obj_map`. [Source officielle KITTI](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)

## Exécution sur CPU

Depuis la racine du projet, avec PowerShell et l'environnement existant.

```powershell
.\.venv3D\Scripts\python.exe main.py train --epochs 20
.\.venv3D\Scripts\python.exe main.py evaluate-depth
.\.venv3D\Scripts\python.exe main.py predict 0 --split testing
```

Le script utilise NumPy, OpenCV et PyTorch. L'entraînement enregistre les poids dans `models/kitti_foreground.pt`. Le rapport `outputs/detections/training_report.json` contient les identifiants des scènes d'entraînement, de validation et de test, l'historique et les scores. Pour afficher une scène du test interne, prenez son identifiant dans le champ `test` et passez `--split training`, car cette scène provient du dossier annoté du jeu KITTI.

Le notebook [05_recognition.ipynb](notebooks/05_recognition.ipynb) affiche les rapports et exécute une démonstration sur une scène du test interne.

## Chaîne de traitement

1. Les images KITTI sont fournies rectifiées. OpenCV convertit la paire en niveaux de gris pour StereoSGBM. Les notebooks 01 à 04 couvrent l'exploration, le prétraitement, la comparaison StereoBM/StereoSGBM et la profondeur.
2. StereoSGBM calcule les correspondances et la disparité en pixels. Les matrices de projection KITTI permettent de trianguler la profondeur axiale Z depuis la caméra gauche. Dans le cas rectifié à focales et centres principaux identiques et sans décalage axial entre caméras, la formule se réduit à Z = fB/d.
3. Un CNN compact apprend à segmenter le premier plan à partir des images gauches et des masques `obj_map`. Les scènes annotées sont réparties en 120 pour l'entraînement, 40 pour la validation et 40 pour le test interne. Le choix de l'époque repose sur l'IoU de validation. L'IoU, la précision et le rappel du test sont calculés au niveau pixel.
4. En inférence, les composantes connexes du masque prédit donnent les régions d'objets. Le CSV présente la médiane de Z, la médiane de la distance euclidienne jusqu'à la caméra et la proportion de pixels triangulés. Les estimations sont calculées sur les surfaces visibles. Une région avec moins de 30 pixels valides ou moins de 20 % de couverture reçoit une valeur vide.

Chaque inférence produit dans `outputs/detections/<split>_<scene>/` une image annotée, un masque, un CSV d'objets, la disparité et la profondeur numérique. Les pixels sans estimation de profondeur sont représentés par NaN.

Le modèle prédit une seule classe correspondant au premier plan de KITTI Scene Flow, principalement les véhicules en mouvement annotés. La prédiction repose sur l'apparence d'une image. Des véhicules adjacents peuvent se retrouver dans la même composante et un même véhicule peut produire plusieurs régions.

La commande `evaluate-depth` compare Z à la profondeur dérivée de la disparité de référence KITTI sur les 40 scènes du test interne. Elle écrit `outputs/detections/depth_report.json`. La MAE et la RMSE portent sur les pixels pour lesquels les deux profondeurs sont disponibles. La couverture indique la proportion de pixels de référence ainsi comparés.


## Résultats du test interne

Après 20 époques sur CPU, les poids de l'époque 17 ont été retenus sur la validation. Sur les 40 scènes de test, la segmentation du premier plan obtient une IoU de 46,6 %, une précision de 55,6 % et un rappel de 74,2 %. La profondeur axiale atteint une MAE de 1,45 m et une RMSE de 9,70 m, avec 88,0 % de couverture des pixels de référence.

## Interface Streamlit

Depuis la racine du projet, lancez l’interface avec les poids déjà entraînés.

```powershell
.\.venv3D\Scripts\python.exe -m streamlit run app.py
```

La scène 000122 s’affiche au démarrage. Le panneau latéral permet de choisir une autre paire KITTI. L’interface affiche les images stéréo, les cartes, les distances, le CSV téléchargeable et les métriques du test interne.
