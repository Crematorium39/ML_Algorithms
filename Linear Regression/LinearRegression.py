import numpy as np

class LinearRegression:
    # Constructor
    def __init__(
      self, 
      learning_rate=0.01, 
      n_iterations=1500
    ):
        self.__weights = None
        self.__bias = None
        self.__n_iterations = n_iterations
        self.__learning_rate = learning_rate

    # Training
    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.array(X)
        y = np.array(y).ravel()

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_samples, n_features = X.shape
        self.__weights = np.zeros(n_features)
        self.__bias = 0.0

        for n in range(self.__n_iterations):
            # 1. Calcul vectorisé de toutes les prédictions
            y_pred = X.dot(self.__weights) + self.__bias  # Forme (n_samples,)

            # 2. Calcul vectorisé de toutes les erreurs
            erreurs = y_pred - y  # Forme (n_samples,)

            # 3. Calcul vectorisé du gradient pour tous les poids
            dv_weights = 2 * X.T.dot(erreurs)  # Forme (n_features,)
            dv_bias = 2 * np.sum(erreurs)      # Scalaire

            # 4. Mise à jour
            self.__weights -= self.__learning_rate * dv_weights / n_samples
            self.__bias -= self.__learning_rate * dv_bias / n_samples

    # Prediction
    def predict(self, X: np.ndarray):
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X.dot(self.__weights) + self.__bias

    # Scoring
    def score(self, X: np.ndarray, y: np.ndarray):
        X = np.array(X)
        y = np.array(y).ravel()

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.shape[1] != self.__weights.shape[0]:
            raise ValueError("Dimensions du tableau incompatible.")
        
        predictions = self.predict(X)

        # 1. Erreur résiduelle (ce que le modèle n'explique pas)
        residuelle = np.sum((y - predictions) ** 2)
        
        # 2. Erreur totale (variance des données réelles)
        totale = np.sum((y - np.mean(y)) ** 2)

        if totale == 0: return 0.0
        
        # 3. R² = 1 - (erreur_residuelle / erreur_totale)
        # Si le modèle est parfait, R² = 1. S'il est mauvais, R² peut être négatif.
        return 1 - (residuelle / totale)
