# KNN (K-Nearest Neighbors)

🧠 **Le KNN** est un algorithme de machine learning supervisé que l'on retrouve dans scikit-learn.  
Il est qualifié d'**algorithme paresseux** (Lazy Learner) car il se contente de mémoriser l'intégralité des données d'entraînement pendant la phase `fit()`. Contrairement à la régression linéaire, il n'effectue **aucun calcul** pour trouver une formule ou des coefficients avant d'avoir reçu une nouvelle donnée à prédire.

Il est principalement utilisé pour la **classification** (prédire une catégorie) et peut aussi être adapté à la **régression** (prédire une valeur continue).

---

## 🔑 Principe de fonctionnement (Les k-voisins)

Le postulat est simple : **"Dis-moi qui sont tes voisins, je te dirai qui tu es."**

Pour classer un nouveau point, l'algorithme :
1. Regarde les `k` points du jeu d'entraînement qui sont les plus **proches** de lui.
2. Compte les étiquettes de ces `k` voisins.
3. Assigne au nouveau point l'étiquette majoritaire (classification) ou la moyenne de leurs valeurs (régression).

---

## 🚩 Étapes de fonctionnement

### 1. 🏋️ Entraînement (Fit)
Le modèle ne fait **rien d'autre** que de stocker les données :
- `X_train` : une matrice NumPy (n_samples, n_features).
- `y_train` : un vecteur NumPy (n_samples,) contenant les étiquettes.

### 2. 💫 Prédiction (Predict)
Pour chaque point inconnu, voici les étapes mathématiques :

1. **Calcul des écarts** : Pour chaque élement de `X_train`, on calcule l'écart entre cet élement et tous les autres dans le dataset d'entrainement.
2. **Choix de la distance** : On applique la métrique choisie (section suivante).
3. **Tri** : On trie les distances pour trouver les `k` plus petites.
4. **Vote** : On récupère les étiquettes de ces `k` voisins et on procède au vote majoritaire (gestion des égalités incluse).

---

## 📏 Les métriques de distance

La performance de KNN dépend fortement du choix de la métrique de distance. Voici celles implémentées dans cette version :

| Métrique | Formule (pour 2 points A et B) | Analogie | Cas d'usage |
| :--- | :--- | :--- | :--- |
| **Euclidienne (p=2)** | $\sqrt{\sum (A_i - B_i)^2}$ | La distance "à vol d'oiseau" | Idéale pour des données continues homogènes. |
| **Manhattan (p=1)** | $\sum \|A_i - B_i\|$ | La distance parcourue en taxi dans une ville (blocs). | Utile pour des données avec beaucoup de dimensions (plus robuste que l'Euclidienne). |
| **Chebyshev (p=∞)** | $\max \|A_i - B_i\|$ | Le déplacement du roi aux échecs. | Utilisée quand seule la plus grande différence compte. |
| **Minkowski** | $\left( \sum \|A_i - B_i\|^p \right)^{1/p}$ | **Généralisation** : avec `p=1` = Manhattan, `p=2` = Euclidienne. | Permet de tester facilement plusieurs métriques via un seul paramètre. |

**⚠️ Attention** : Si `p < 1`, la formule de Minkowski ne respecte plus l'inégalité triangulaire et cesse d'être une métrique valide.

---

## ⚙️ Hyperparamètres principaux

Cette implémentation est volontairement simple pour rester pédagogique. Elle inclut les hyperparamètres les plus essentiels :

| Paramètre | Type | Description |
| :--- | :--- | :--- |
| **`n_neighbors`** (k) | `int` | Nombre de voisins à considérer. <br> *Petit k* : modèle sensible au bruit (surdaptation). <br> *Grand k* : modèle plus lisse mais risque de sous-adaptation. |
| **`metric`** | `str` | Méthode de calcul de la distance. Valeurs supportées : `'euclidean'`, `'manhattan'`, `'chebyshev'`, `'minkowski'`. |
| **`p`** | `int` | Paramètre de puissance pour la métrique Minkowski. Doit être `>= 1`. |

> **À noter** : Cette version retrace le fonctionnement de base du KNN avec les hyperparamètres fondamentaux. Les autres hyperparamètres de configuration peuvent etre implémentés à volonté.

---

## 🌡️ L'importance de la normalisation

KNN étant basé sur des distances, une variable mesurée en **centimètres** (0-100) aura beaucoup plus d'influence qu'une variable mesurée en **mètres** (0-1). **C'est un piège classique !**

**Pour éviter cela :** Il est **impératif** de normaliser (standardiser) vos données avant de les passer au modèle, par exemple avec `StandardScaler` ou `MinMaxScaler` de sklearn.

---

## 🧠 Force et Faiblesse

**✅ Forces :**
- Très simple à comprendre et à expliquer.
- Pas de phase d'apprentissage coûteuse (`fit` est instantané).
- Efficace sur des petits jeux de données (benchmark de base).

**❌ Faiblesses :**
- La prédiction est **lente** (`O(n_samples)`), car il faut calculer la distance avec tous les points à chaque prédiction.
- Très sensible au choix de la métrique et à l'échelle des données.
- Peu performant sur des données de grande dimension (malédiction de la dimensionnalité).

---

## 💻 Code source

L'implémentation complète est disponible dans le fichier [`knn.py`](knn.py) ou directement via la classe [`KNeighborsClassifier`](knn.py).

*Exemple d'utilisation :*
```python
model = KNeighborsClassifier(n_neighbors=5, metric='manhattan')
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = model.score(X_test, y_test)
```
