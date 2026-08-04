# 🤝 KNN (K-Nearest Neighbors / K-Plus Proches Voisins)

> **En résumé :** Le KNN est un algorithme qui prédit la catégorie ou la valeur d'une nouvelle donnée simplement en regardant à quelles données déjà connues elle ressemble le plus.

---

## 💡 L'idée toute simple (L'analogie du quartier)

Imaginez que vous arriviez dans une nouvelle ville et que vous cherchiez un bon restaurant.  
Ne connaissant pas le coin, vous demandez leur avis aux **3 personnes les plus proches de vous** :
* 2 personnes vous disent : *"Le restaurant Italien juste là est super !"*
* 1 personne vous dit : *"Le restaurant Japonais à côté est meilleur."*

Par **vote majoritaire** (2 contre 1), vous choisissez d'aller au restaurant Italien.  

**Le KNN fonctionne exactement de cette façon !**  
Son proverbe préféré est : **« Dis-moi qui sont tes voisins, et je te dirai qui tu es. »**

---

## 🎯 Un exemple concret : Classer un fruit inconnu

Imaginez que nous ayons un tableau de données avec deux caractéristiques pour des fruits : leur **poids** (en grammes) et leur **couleur** (du rouge au vert).

Vous ramassez un fruit inconnu. Comment l'algorithme devine ce que c'est ?

```text
[ Données déjà connues ]
  🍎 Pomme  (180g, Rouge)
  🍎 Pomme  (200g, Rouge)
  🍓 Fraise (15g,  Rouge)
  🍓 Fraise (20g,  Rouge)

[ Fruit mystère à deviner ]
  ❓ Fruit X (18g, Rouge)
```

1. **Calcul des distances :** L'algorithme compare votre fruit mystère à **tous** les fruits de la liste.
2. **Sélection des $k$ plus proches :** Si on choisit $k = 3$ voisins :
   * Voisin 1 : Fraise de 20g (très proche)
   * Voisin 2 : Fraise de 15g (très proche)
   * Voisin 3 : Pomme de 180g (plus loin)
3. **Vote :** 2 Fraises contre 1 Pomme $
ightarrow$ **C'est une Fraise !** 🍓

---

## ⚙️ Les 2 étapes de fonctionnement

Contrairement à d'autres algorithmes qui calculent de longues formules complexes pendant l'apprentissage, le KNN est un élève **« paresseux »** (*Lazy Learner*) :

1. **Étape 1 : L'enregistrement (`fit`)**  
   Le modèle ne fait aucun calcul complexe ! Il se contente de sauvegarder toutes les données dans sa mémoire (comme remplir un annuaire téléphonique). C'est pour cela que l'entraînement est instantané.

2. **Étape 2 : La recherche et décision (`predict`)**  
   C'est ici que tout le travail se fait :
   * **Mesurer :** Il calcule la distance entre la nouvelle donnée et chaque donnée enregistrée.
   * **Trier :** Il classe les distances du plus proche au plus éloigné.
   * **Conserver :** Il garde uniquement les $k$ plus proches voisins.
   * **Décider :** 
     * *Pour deviner une catégorie (Classification) :* Il fait un vote à la majorité.
     * *Pour deviner une valeur/prix (Régression) :* Il calcule la moyenne des valeurs de ses voisins.

---

## 📏 Comment mesure-t-on la "distance" ?

Pour savoir qui est "proche", l'algorithme utilise un mètre ruban mathématique. Voici les principales façons de mesurer la distance entre deux points A et B :

| Métrique | En français simple | Image / Analogie | Quand l'utiliser ? |
| :--- | :--- | :--- | :--- |
| **Euclidienne** (`'euclidean'`) | **Ligne droite** | La distance à vol d'oiseau 🦅 avec une règle. | Par défaut, idéale pour la plupart des cas simples. |
| **Manhattan** (`'manhattan'`) | **Grille de rue** | Le trajet d'un taxi 🚖 qui doit contourner des blocs d'immeubles. | Utile quand vos données comportent beaucoup de critères. |
| **Chebyshev** (`'chebyshev'`) | **Le pire écart** | Le déplacement du Roi aux échecs ♔ (1 case dans n'importe quelle direction). | Quand seule la différence la plus extrême compte. |
| **Minkowski** (`'minkowski'`) | **La formule globale** | Un bouton de réglage `p` : si `p=1` c'est Manhattan, si `p=2` c'est Euclidienne. | Idéale pour tester plusieurs métriques facilement. |

---

## 🎛️ Les boutons de réglage (Hyperparamètres)

Vous pouvez ajuster le comportement du KNN avec quelques paramètres clés :

* **`n_neighbors` ($k$) : Le nombre de voisins consultés**
  * **Un petit $k$ (ex: $k=1$) :** Très sensible au moindre détail ou erreur dans vos données (surapprentissage / bruit).
  * **Un grand $k$ (ex: $k=50$) :** Très prudent et lisse, mais il risque d'ignorer les petites spécificités locales.
  * 💡 *Astuce : Utilisez un nombre impair (3, 5, 7...) pour éviter les égalités lors des votes !*

* **`metric` : La méthode de calcul de la distance**
  * Choisir entre `'euclidean'`, `'manhattan'`, `'chebyshev'` ou `'minkowski'`.

* **`p` : Le paramètre pour Minkowski**
  * S'utilise quand `metric='minkowski'` (`p=1` $
ightarrow$ Manhattan, `p=2` $
ightarrow$ Euclidienne).

---

## ⚠️ Le piège classique : La Normalisation (Scaling) !

Imaginez qu'on compare deux personnes selon 2 critères :
* Leur **Âge** (entre 18 et 90 ans $
ightarrow$ écart max de 72)
* Leur **Salaire annuel** (entre 20 000 € et 100 000 € $
ightarrow$ écart de dizaines de milliers !)

Sans correction, l'écart de salaire va **écraser complètement** l'écart d'âge dans la formule de distance. L'âge deviendra totalement invisible pour l'algorithme !

👉 **La règle d'or :** Il faut toujours **ramener toutes les variables à la même échelle** (par exemple entre 0 et 1) avant d'utiliser KNN. En Python, on utilise `StandardScaler` ou `MinMaxScaler`.

---

## ⚖️ Avantages et Inconvénients

### ✅ Les forces
* **Ultra simple à comprendre :** Le concept de vote de voisinage est très naturel.
* **Aucun temps d'apprentissage :** La méthode `fit()` est instantanée.
* **Très adaptable :** Fonctionne aussi bien pour classer (catégories) que pour prédire des chiffres (régression).

### ❌ Les faiblesses
* **Lent à la prédiction :** Si vous avez 1 million de données, il doit calculer 1 million de distances pour *chaque* nouvelle prédiction !
* **Gourmand en mémoire :** Doit conserver en mémoire l'intégralité du dataset d'entraînement.
* **Sensible aux échelles :** Nécessite obligatoirement de normaliser les données.

---

## 💻 Exemple de code simple

Voici comment l'utiliser proprement dans un script Python :

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. Normaliser les données (Etape cruciale !)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Initialiser le modèle (5 voisins, distance de Manhattan)
model = KNeighborsClassifier(n_neighbors=5, metric='manhattan')

# 3. Mémoriser les données
model.fit(X_train_scaled, y_train)

# 4. Prédire sur de nouvelles données
predictions = model.predict(X_test_scaled)

# 5. Calculer le score de précision
accuracy = model.score(X_test_scaled, y_test)
print(f"Précision du modèle : {accuracy * 100:.2f}%")
```
