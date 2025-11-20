import numpy as np


class LogisticRegression:
    
    def __init__(self, learning_rate=0.01, n_iterations=1000, 
                 regularization='l2', lambda_reg=0.01, verbose=False):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.lambda_reg = lambda_reg
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.losses = []
        
    def _sigmoid(self, z):
        """Vectorized sigmoid with numerical stability"""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _compute_loss(self, y_true, y_pred, weights):
        """Vectorized loss computation"""
        m = len(y_true)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Vectorized binary cross-entropy
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        
        # Vectorized regularization
        if self.regularization == 'l2':
            loss += (self.lambda_reg / (2 * m)) * np.sum(weights ** 2)
        elif self.regularization == 'l1':
            loss += (self.lambda_reg / m) * np.sum(np.abs(weights))
        
        return loss
    
    def fit(self, X, y):
        """Fully vectorized training"""
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for i in range(self.n_iterations):
            # Vectorized forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)
            
            loss = self._compute_loss(y, y_pred, self.weights)
            self.losses.append(loss)
            
            # Vectorized gradient computation
            error = y_pred - y
            dw = np.dot(X.T, error) / n_samples
            db = np.sum(error) / n_samples
            
            # Vectorized regularization gradient
            if self.regularization == 'l2':
                dw += (self.lambda_reg / n_samples) * self.weights
            elif self.regularization == 'l1':
                dw += (self.lambda_reg / n_samples) * np.sign(self.weights)
            
            # Vectorized parameter update
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            if self.verbose and (i % 100 == 0 or i == self.n_iterations - 1):
                print(f"Iteration {i}: Loss = {loss:.4f}")
    
    def predict(self, X, threshold=0.5):
        """Vectorized class prediction"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def predict_proba(self, X):
        """Vectorized probability prediction"""
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)

class NaiveBayes:
    """
    Gaussian Naive Bayes - FULLY VECTORIZED
    """
    
    def __init__(self):
        self.classes = None
        self.mean = None
        self.var = None
        self.priors = None
    
    def fit(self, X, y):
        """Vectorized training"""
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        
        # Vectorized initialization
        self.mean = np.zeros((n_classes, n_features))
        self.var = np.zeros((n_classes, n_features))
        self.priors = np.zeros(n_classes)
        
        # Vectorized computation for each class
        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.mean[idx, :] = np.mean(X_c, axis=0)
            self.var[idx, :] = np.var(X_c, axis=0) + 1e-9
            self.priors[idx] = X_c.shape[0] / n_samples
    
    def _calculate_likelihood_vectorized(self, X):
        """Fully vectorized likelihood calculation"""
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        
        # Vectorized log posteriors computation
        log_posteriors = np.zeros((n_samples, n_classes))
        
        for idx in range(n_classes):
            log_prior = np.log(self.priors[idx])
            mean = self.mean[idx]
            var = self.var[idx]
            
            # Vectorized Gaussian log likelihood using broadcasting
            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * var) + ((X - mean) ** 2) / var,
                axis=1
            )
            
            log_posteriors[:, idx] = log_prior + log_likelihood
        
        return log_posteriors
    
    def predict(self, X):
        """Vectorized prediction"""
        log_posteriors = self._calculate_likelihood_vectorized(X)
        return self.classes[np.argmax(log_posteriors, axis=1)]


class KNearestNeighbors:
    """
    K-Nearest Neighbors - FULLY VECTORIZED
    """
    
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None
    
    def fit(self, X, y):
        """Store training data"""
        self.X_train = X
        self.y_train = y
    
    def _euclidean_distance_vectorized(self, X):
        """Fully vectorized distance calculation"""
        # Using broadcasting: ||x - y||^2 = ||x||^2 + ||y||^2 - 2*x.y
        X_squared = np.sum(X ** 2, axis=1, keepdims=True)
        X_train_squared = np.sum(self.X_train ** 2, axis=1, keepdims=True).T
        cross_term = np.dot(X, self.X_train.T)
        
        squared_distances = X_squared + X_train_squared - 2 * cross_term
        squared_distances = np.maximum(squared_distances, 0)
        
        return np.sqrt(squared_distances)
    
    def predict(self, X):
        """Vectorized prediction with optimized majority voting"""
        distances = self._euclidean_distance_vectorized(X)
        k_indices = np.argsort(distances, axis=1)[:, :self.k]
        k_nearest_labels = self.y_train[k_indices]
        
        # Vectorized majority voting using np.apply_along_axis
        def majority_vote(labels):
            unique, counts = np.unique(labels, return_counts=True)
            return unique[np.argmax(counts)]
        
        predictions = np.apply_along_axis(majority_vote, axis=1, arr=k_nearest_labels)
        return predictions.astype(float)
    

def accuracy_score(y_true, y_pred):
    """Vectorized accuracy"""
    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred, pos_label=1):
    """Vectorized precision"""
    tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
    fp = np.sum((y_true != pos_label) & (y_pred == pos_label))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall_score(y_true, y_pred, pos_label=1):
    """Vectorized recall"""
    tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
    fn = np.sum((y_true == pos_label) & (y_pred != pos_label))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true, y_pred, pos_label=1):
    """Vectorized F1 score"""
    precision = precision_score(y_true, y_pred, pos_label)
    recall = recall_score(y_true, y_pred, pos_label)
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0


def cross_validation_split(X, y, n_folds=5, random_state=42):
    """Vectorized CV split creation"""
    np.random.seed(random_state)
    
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    # Vectorized fold size calculation
    fold_sizes = np.full(n_folds, n_samples // n_folds, dtype=int)
    fold_sizes[:n_samples % n_folds] += 1
    
    # Vectorized fold creation
    current = 0
    folds = []
    for fold_size in fold_sizes:
        test_indices = indices[current:current + fold_size]
        train_indices = np.concatenate([indices[:current], indices[current + fold_size:]])
        folds.append((train_indices, test_indices))
        current += fold_size
    
    return folds


def cross_val_score(model, X, y, n_folds=5, metric='accuracy', random_state=42):
    """Vectorized cross-validation"""
    folds = cross_validation_split(X, y, n_folds, random_state)
    
    # Metric function mapping
    metric_funcs = {
        'accuracy': accuracy_score,
        'precision': precision_score,
        'recall': recall_score,
        'f1': f1_score
    }
    
    if metric not in metric_funcs:
        raise ValueError(f"Unknown metric: {metric}")
    
    metric_func = metric_funcs[metric]
    
    # Vectorized score computation
    scores = []
    for train_idx, test_idx in folds:
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores.append(metric_func(y_test, y_pred))
    
    return np.array(scores)
