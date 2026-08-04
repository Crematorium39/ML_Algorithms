# 📈 Régression Linéaire (avec Descente de Gradient)

🧠 **La Régression Linéaire** est l'algorithme le plus simple et le plus puissant pour **prédire un chiffre** (par exemple : le prix d'un logement, le salaire d'un employé, ou la température de demain).

> **💡 Pourquoi cette version est intéressante ?**  
> Au lieu d'utiliser une formule mathématique directe qui calcule la réponse d'un coup (comme le fait Scikit-Learn par défaut), cette classe utilise la **Descente de Gradient**. C'est une méthode où le modèle apprend **étape par étape en se corrigeant à chaque erreur**. C'est exactement comme ça que fonctionnent les réseaux de neurones et les IAs modernes !

---

## 🔑 Principe de fonctionnement (L'analogy de la Pizza 🍕)

Imaginons qu'un livreur cherche à estimer son temps de livraison en fonction de la distance à parcourir.

Il remarque deux choses :
1. Même si la livraison est juste à côté (0 km), il lui faut au minimum **5 minutes** pour emballer la pizza. C'est son **point de départ (le Biais)**.
2. Pour chaque kilomètre supplémentaire, il ajoute **3 minutes**. C'est le **rythme (le Poids)**.

Pour n'importe quelle livraison, sa prédiction s'écrit :
$$\text{Temps prédit} = (\text{Distance} \times \text{Rythme}) + \text{Point de départ}$$

Dans le code :
* **Le Poids ($w$)** : C'est le coefficient accordé à une information (ex: +3 min par km).
* **Le Biais ($b$)** : C'est la valeur de base quand tout le reste vaut zéro (ex: 5 min d'emballage).

L'objectif de l'entraînement, c'est que l'ordinateur **trouve tout seul les bons chiffres** pour le Poids et le Biais !

---

## 🏔️ Comment l'ordinateur apprend-il avec la descente de gradient? (La montagne dans le brouillard)

Imaginons qu'on soit au sommet d'une montagne en plein **brouillard**. On veut descendre tout en bas dans la vallée (atteindre l'erreur la plus petite possible), mais on ne voit rien à 1 mètre.

**Comment on fais ?**
1. On tâtonne avec son pied pour sentir la pente.
2. On fait un petit pas dans la direction qui descend.
3. On répètes ça jusqu'à être arrivé tout en bas.

C'est exactement ce que fait la **Descente de Gradient** !

💡 La descente de gradient c'est une technique mathématique qui va consister à chercher à tatons(pas à pas) les meilleurs paramètres (le sens dans lequel il faut descendre) pour arriver vers la bonne réponse (le bas de la montagne)

---

## 🚩 Les 4 étapes de la boucle d'apprentissage (`fit`)

À chaque tour d'entraînement (`n_iterations`), le modèle fait 4 actions très simples :

1. **Il tente sa chance (Prédiction)** : Il utilise ses réglages actuels pour deviner une valeur.
2. **Il regarde son erreur** : Il calcule l'écart entre sa devinette et la vraie réponse :
   $$\text{Erreur} = \text{Devinette} - \text{Vraie valeur}$$
3. **Il calcule la pente (Gradient)** : Il regarde à quel point et dans quel sens il s'est trompé pour savoir s'il doit augmenter ou diminuer ses réglages.
4. **Il fait un pas (Mise à jour)** : Il corrige légèrement son Poids ($w$) et son Biais ($b$) pour faire mieux au tour suivant.

---

## ⚙️ Les boutons de réglage (Hyperparamètres)

| Bouton | Nom dans le code | Ce que c'est | Ce qui se passe si c'est mal réglé |
| :--- | :--- | :--- | :--- |
| **Taille des pas** | `learning_rate` | La taille des pas que fait le modèle en descendant la montagne. | • **Pas trop grands** : Le modèle fait des bonds géants, saute par-dessus la vallée et remonte sur la montagne d'en face ! (Les erreurs deviennent gigantesques). <br>• **Pas trop petits** : Le modèle avance à pas de tortue, il faudra des heures pour arriver en bas. |
| **Nombre de pas** | `n_iterations` | Le nombre de fois que le modèle répète l'opération. | • **Pas assez** : Le modèle s'arrête au milieu de la montagne avant d'être arrivé en bas. <br>• **Trop** : Le modèle continue de piétiner au fond de la vallée alors qu'il a déjà trouvé la meilleure réponse. |

---

## 📐 Comment savoir si le modèle est bon ? (Le R² Score)

La méthode `score()` donne une note au modèle appelée le **Score $R^2$**. C'est comme une note sur 100 :

* **Score = 1.0 (100%)** : 🌟 **Parfait !** Le modèle ne se trompe jamais.
* **Score = 0.0 (0%)** : 😴 **Inutile !** Le modèle se contente de donner la moyenne générale à tout le monde sans réfléchir.
* **Score négatif (< 0)** : 💥 **Catastrophe !** Le modèle est encore plus mauvais que si on devinait au hasard.

---

## ⚠️ Le piège classique : La taille des données (Scaling)

Imaginons qu'on veuilles prédire le prix d'une maison avec deux informations :
- Le nombre de chambres (ex: `2` ou `3`).
- La surface en cm² (ex: `800 000` cm²).

Comme `800 000` est un chiffre gigantesque par rapport à `3`, le modèle va devenir fou et accorder toute son attention à la surface en ignorant les chambres.

👉 **La règle absolue** : Avant de donner tes données au modèle, il faut les **remettre sur la même échelle** (par exemple ramener tous les chiffres entre 0 et 1) avec un outil comme `StandardScaler` ou `MinMaxScaler` de Scikit-Learn.

---

## 🧠 Forces et Faiblesses

**✅ Pourquoi c'est génial :**
- C'est limpide et très facile à expliquer à un non-technicien.
- C'est hyper rapide à exécuter, même sur des millions de données.
- C'est la porte d'entrée indispensable pour comprendre le Deep Learning et les réseaux de neurones.

**❌ Les limites :**
- Ça ne marche que si la réalité suit une ligne droite (si la relation est une courbe, le modèle sera à côté de la plaque).
- Il faut trouver le bon dosage pour la taille des pas (`learning_rate`).

---

## 💻 Exemple d'utilisation rapide

```python
import numpy as np
from linear_regression import LinearRegression

# Données d'exemple : Le temps de livraison (y) selon la distance (X)
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([8, 11, 14, 17, 20])  # Formule cachée : (Distance * 3) + 5

# On crée le modèle avec des petits pas de 0.01 et 1000 itérations
model = LinearRegression(learning_rate=0.01, n_iterations=1000)

# 1. On lance l'apprentissage
model.fit(X, y)

# 2. On évalue la qualité du modèle
print("Note du modèle (R²) :", model.score(X, y))

# 3. On prédit pour de nouvelles distances
nouvelles_distances = np.array([[6], [10]])
print("Prédictions :", model.predict(nouvelles_distances))
