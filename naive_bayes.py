import numpy as np

class NaiveBayes:
    def __init__(self, alpha, beta):
        self.X_train = None
        self.t_train = None
        self.alpha = alpha
        self.beta = beta
        self.pi = None
        self.theta = None

    def fit(self, X_train, t_train):
        self.X_train = X_train
        self.t_train = t_train
        self.naive_bayes_map()

    def naive_bayes_map(self):
        N, vocab_size = self.X_train.shape
        classes = np.unique(self.t_train)
        K = len(classes)

        self.pi = np.array([(np.sum(self.t_train == c) + self.alpha - 1) for c in classes]) / (N + self.alpha + self.beta - 2)

        self.theta = np.zeros((vocab_size, K))

        for idx, c in enumerate(classes):
            X_c = self.X_train[self.t_train == c]
            self.theta[:, idx] = (np.sum(X_c, axis=0) + self.alpha - 1) / (X_c.shape[0] + self.alpha + self.beta - 2)

    def predict(self, X):
        log_pi = np.log(self.pi)

        log_theta = np.log(self.theta)
        log_one_minus_theta = np.log(1 - self.theta)

        log_probs = X @ log_theta + (1 - X) @ log_one_minus_theta + log_pi

        y = np.argmax(log_probs, axis=1)
        return y