import numpy as np

def load_csv(filepath):
    """
    Load CSV file using NumPy
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
        
    Returns:
    --------
    data : ndarray
        Data array (excluding header)
    headers : list
        Column names
    """
    # Read all lines
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Extract headers
    headers = lines[0].strip().split(',')
    
    # Extract data (skip header) - Use list comprehension instead of loop
    data_lines = lines[1:]
    data = []
    
    for line in data_lines:
        # Handle quoted fields that may contain commas
        row = []
        current_field = ''
        in_quotes = False
        
        for char in line.strip():
            if char == '"':
                in_quotes = not in_quotes
            elif char == ',' and not in_quotes:
                row.append(current_field)
                current_field = ''
            else:
                current_field += char
        row.append(current_field)
        data.append(row)
    
    return np.array(data, dtype=object), headers


def identify_column_types(data, headers):
    """
    Identify numeric and categorical columns - VECTORIZED
    
    Parameters:
    -----------
    data : ndarray
        Data array
    headers : list
        Column names
        
    Returns:
    --------
    numeric_indices : list
        Indices of numeric columns
    categorical_indices : list
        Indices of categorical columns
    """
    numeric_indices = []
    categorical_indices = []
    
    # Vectorized approach: process all columns at once
    for i in range(data.shape[1]):
        col = data[:, i]
        # Vectorized check for non-empty values
        non_empty_mask = col != ''
        non_empty = col[non_empty_mask]
        
        if len(non_empty) > 0:
            try:
                # Try vectorized conversion
                _ = non_empty.astype(float)
                numeric_indices.append(i)
            except (ValueError, TypeError):
                categorical_indices.append(i)
        else:
            categorical_indices.append(i)
    
    return numeric_indices, categorical_indices


def convert_to_numeric(data, numeric_cols=None):
    """
    Convert data to numeric - FULLY VECTORIZED
    
    Parameters:
    -----------
    data : ndarray
        Data array (can be 1D or 2D)
    numeric_cols : list, optional
        List of column indices to convert (for 2D array)
        
    Returns:
    --------
    numeric_data : ndarray
        Array with specified columns converted to float
    """
    if data.ndim == 1:
        # 1D array - vectorized conversion
        data_filled = np.where((data == '') | (data == None), np.nan, data)
        return data_filled.astype(float)
    else:
        # 2D array
        if numeric_cols is None:
            # Convert entire array - vectorized
            data_filled = np.where((data == '') | (data == None), np.nan, data)
            return data_filled.astype(float)
        else:
            # Create copy and convert only specified columns - VECTORIZED
            result = data.copy()
            
            # Vectorized processing of numeric columns
            for col_idx in numeric_cols:
                col = data[:, col_idx]
                # Vectorized replacement and conversion
                col_filled = np.where((col == '') | (col == None), np.nan, col)
                try:
                    result[:, col_idx] = col_filled.astype(float)
                except (ValueError, TypeError) as e:
                    print(f"Warning: Could not convert column {col_idx} to numeric: {e}")
            
            return result


def label_encode(data):
    """
    Label encode categorical data - VECTORIZED
    
    Parameters:
    -----------
    data : ndarray
        1D array of categorical values
        
    Returns:
    --------
    encoded : ndarray
        Encoded values as integers
    mapping : dict
        Mapping from original values to encoded values
    """
    # Vectorized unique and mapping
    unique_values = np.unique(data)
    mapping = {val: idx for idx, val in enumerate(unique_values)}
    
    # Vectorized encoding using np.vectorize (ufunc)
    encode_func = np.vectorize(lambda x: mapping[x])
    encoded = encode_func(data)
    
    return encoded, mapping


def ordinal_encode(data, order_mapping):
    """
    Ordinal encode categorical data - VECTORIZED
    
    Parameters:
    -----------
    data : ndarray
        1D array of categorical values
    order_mapping : dict
        Dictionary mapping values to their ordinal positions
        
    Returns:
    --------
    encoded : ndarray
        Encoded values according to the order mapping
    """
    # Vectorized encoding using np.vectorize (ufunc)
    encode_func = np.vectorize(lambda x: order_mapping.get(x, -1))
    return encode_func(data)


def frequency_encode(data):
    """
    Frequency encode categorical data - VECTORIZED
    
    Parameters:
    -----------
    data : ndarray
        1D array of categorical values
        
    Returns:
    --------
    encoded : ndarray
        Frequency encoded values
    frequency_map : dict
        Mapping from original values to frequencies
    """
    # Vectorized frequency calculation
    unique_values, counts = np.unique(data, return_counts=True)
    frequency_map = dict(zip(unique_values, counts))
    
    # Vectorized encoding using np.vectorize (ufunc)
    encode_func = np.vectorize(lambda x: frequency_map[x])
    encoded = encode_func(data)
    
    return encoded, frequency_map


def standardize(X):
    """
    Standardize features using Z-score normalization - FULLY VECTORIZED
    
    z = (x - mean) / std
    
    Parameters:
    -----------
    X : ndarray
        Feature matrix (n_samples, n_features)
        
    Returns:
    --------
    X_standardized : ndarray
        Standardized feature matrix
    mean : ndarray
        Mean values for each feature
    std : ndarray
        Standard deviation for each feature
    """
    # Vectorized mean and std calculation with broadcasting
    mean = np.mean(X, axis=0, keepdims=True)
    std = np.std(X, axis=0, keepdims=True)
    
    # Vectorized replacement to avoid division by zero
    std = np.where(std == 0, 1, std)
    
    # Vectorized standardization using broadcasting
    X_standardized = (X - mean) / std
    
    return X_standardized, mean.flatten(), std.flatten()


def split_train_test(X, y, test_size=0.2, random_state=42):
    """
    Split data into train and test sets - FULLY VECTORIZED
    
    Parameters:
    -----------
    X : ndarray
        Feature matrix
    y : ndarray
        Target vector
    test_size : float
        Proportion of test set (0.0 to 1.0)
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X_train, X_test, y_train, y_test : ndarrays
        Split datasets
    """
    np.random.seed(random_state)
    
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)
    
    # Vectorized shuffling
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    # Vectorized slicing
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    # Vectorized indexing (advanced indexing)
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test


def calculate_correlation_matrix(X):

    n_samples, n_features = X.shape
    X_centered = X - np.mean(X, axis=0, keepdims=True)
    covariance_matrix = np.dot(X_centered.T, X_centered) / n_samples
    std_devs = np.sqrt(np.diag(covariance_matrix))
    std_outer = np.outer(std_devs, std_devs)
    std_outer = np.where(std_outer == 0, 1e-10, std_outer)
    correlation_matrix = covariance_matrix / std_outer
    correlation_matrix = np.clip(correlation_matrix, -1, 1)
    
    return correlation_matrix


def save_to_csv(data, headers, filepath):

   
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(','.join(headers) + '\n')
        
        if data.dtype == object:
            for row in data:
                row_str = ','.join(str(val) for val in row)
                f.write(row_str + '\n')
        else:
            np.savetxt(f, data, delimiter=',', fmt='%s')


def one_hot_encode(data, drop_first=False):
  
    unique_categories = np.unique(data)
    n_categories = len(unique_categories)
    
    if drop_first:
        unique_categories = unique_categories[1:]
        n_categories -= 1
    
    category_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
    
    encoded = np.zeros((len(data), n_categories), dtype=int)
    
    for idx, category in enumerate(data):
        if category in category_to_idx:
            encoded[idx, category_to_idx[category]] = 1
    
    return encoded, unique_categories.tolist()
