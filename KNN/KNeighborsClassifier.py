import numpy as np
from typing import Literal

class KNeighborsClassifier:
    # Constructor
    def __init__(
        self, 
        n_neighbors: int = 3,
        metric: Literal['euclidean', 'manhattan', 'chebyshev', 'minkowski'] = 'euclidean',
        p: int = 2
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.p = p
        self.__X_train = None
        self.__y_train = None

    @staticmethod
    def __vote_class(line: np.ndarray):
        values, counts = np.unique(line, return_counts=True)
        return values[np.argmax(counts)]

    # Training
    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.array(X)
        y = np.array(y).ravel()
        if self.n_neighbors > X.shape[0]:
            raise ValueError("Le nombre de voisins est supérieur aux données d'entrainement")
        self.__X_train = X
        self.__y_train = y

    # Prediction
    def predict(self, X: np.ndarray):
        X = np.array(X)
        
        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != self.__X_train.shape[1]:
            raise ValueError("Dimensions du tableau incompatible.")
        
        X = X.reshape(X.shape[0], 1, X.shape[1])
        gaps = X - self.__X_train
        # --- Calcul de la distance selon la métrique choisie ---
        distance = None
        if self.metric == 'manhattan':
            # p=1
            distance = np.sum(np.abs(gaps), axis=2)
        elif self.metric == 'chebyshev':
            # p infini : on prend le maximum des écarts absolus
            distance = np.max(np.abs(gaps), axis=2)
        elif self.metric == 'minkowski':
            # Vérification : p doit être >= 1 pour rester une métrique
            if self.p < 1:
                raise ValueError("p doit être >= 1 pour une métrique de Minkowski valide.")
            # Formule générale : $ D(x, y) = \left( \sum_{i=1}^{n} |x_i - y_i|^p \right)^{1/p} $
            distance = np.sum(np.abs(gaps) ** self.p, axis=2) ** (1 / self.p)
        else:
            distance = np.sum(gaps ** 2, axis=2)

        sort_args = np.argsort(distance, axis=1)[:, :self.n_neighbors]
        classes = self.__y_train[sort_args]
        predictions = [self.__vote_class(line) for line in classes]
        return np.array(predictions)

    # Scoring
    def score(self, X: np.ndarray, y: np.ndarray):
        X = np.array(X)
        y = np.array(y).ravel()
        if X.shape[1] != self.__X_train.shape[1]:
            raise ValueError("Dimensions du tableau incompatible.")
        predictions = self.predict(X)
        if predictions.shape != y.shape:
            raise ValueError('Dimensions des matrices resultats incompatibles.')
        return np.mean(predictions == y)
