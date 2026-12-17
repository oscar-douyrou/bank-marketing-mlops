# Comparaison des modèles

On a testé quatre modèles avec trois méthodes de normalisation. Le tableau
donne le meilleur score de PR AUC obtenu en validation croisée pour chaque
combinaison.

| Modèle | StandardScaler | RobustScaler | MinMaxScaler |
|---|---:|---:|---:|
| Régression logistique | 0,390 | 0,390 | 0,390 |
| Gradient boosting | 0,428 | 0,428 | 0,428 |
| Forêt aléatoire | 0,418 | 0,417 | 0,418 |
| KNN | 0,332 | 0,317 | 0,345 |

Les meilleurs paramètres sont les mêmes avec les trois normalisations
pour chaque modèle.

- Régression logistique avec `C=1.0`
- Gradient boosting avec `learning_rate=0.05` et `max_depth=None`
- Forêt aléatoire avec `max_depth=None` et `min_samples_leaf=5`
- KNN avec `n_neighbors=100`

## 1. Quel modèle est le plus sensible à la normalisation ?

Le gradient boosting reste à 0,428 avec les trois méthodes. Ses arbres
coupent les données à partir de seuils. Quand on change l’échelle d’une
variable, l’ordre des valeurs reste le même. La régression logistique
garde aussi le même score arrondi, même si la normalisation peut changer
le poids des variables dans le modèle.

C’est KNN qui varie le plus. Il passe de 0,317 avec RobustScaler à 0,345
avec MinMaxScaler. Comme il choisit les voisins en fonction des distances,
changer l’échelle des variables peut changer les voisins sélectionnés.

## 2. Pourquoi KNN a-t-il son score le plus faible avec RobustScaler ?

Une explication possible vient de `pdays`. Cette colonne vaut `-1` pour
les clients qui n’ont jamais été contactés lors d’une campagne précédente.
Si les quartiles à 25 % et 75 % valent tous les deux `-1`, l’écart entre
eux est nul. Dans ce cas, RobustScaler ne réduit pas l’échelle de cette
colonne. Les grandes valeurs de `pdays` peuvent alors peser beaucoup dans
le calcul des distances et influencer le choix des voisins.

## 3. Que faire si le meilleur résultat avec StandardScaler est à 100 voisins ?

On a testé 25, 50 et 100 voisins. Le meilleur score est de 0,332 avec
100 voisins, qui est aussi la plus grande valeur testée. On pourrait
essayer 125, 150 et 200 voisins avec les mêmes plis de validation croisée
pour voir si le score continue d’augmenter.

## 4. Pourquoi chercher les hyperparamètres sur l’entraînement ?

On utilise la validation croisée sur les données d’entraînement pour
comparer les réglages. Ensuite, le jeu de validation sert à choisir le
seuil de décision qui donne le coût le plus faible. On utilise le jeu
de test à la fin pour mesurer les performances du modèle choisi sur
des données qu’il n’a encore jamais vues.