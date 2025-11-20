# HR Analytics: Job Change Prediction for Data Scientists

Dự đoán khả năng thay đổi công việc của ứng viên Data Science sử dụng Machine Learning được implement từ đầu bằng **NumPy**.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Only-green.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📑 Mục Lục

1. [Giới thiệu](#-giới-thiệu)
2. [Dataset](#-dataset)
3. [Method](#-method)
4. [Installation & Setup](#️-installation--setup)
5. [Usage](#-usage)
6. [Results](#-results)
7. [Project Structure](#-project-structure)
8. [Challenges & Solutions](#-challenges--solutions)
9. [Future Improvements](#-future-improvements)
10. [Contributors](#-contributors)
11. [License](#-license)

---

## 🎯 Giới Thiệu

### Mô tả bài toán

Dự án này giải quyết bài toán **dự đoán khả năng thay đổi công việc** của các ứng viên trong lĩnh vực Data Science. Đây là một bài toán **binary classification** quan trọng giúp các công ty HR và đào tạo:

- Xác định ứng viên có khả năng rời bỏ vị trí hiện tại
- Tối ưu hóa chiến lược tuyển dụng và giữ chân nhân tài
- Hiểu rõ các yếu tố ảnh hưởng đến quyết định nghề nghiệp

### Động lực và ứng dụng thực tế

**Tại sao bài toán này quan trọng?**

1. **Chi phí tuyển dụng cao**: Việc tuyển dụng nhân sự mới tốn kém cả thời gian và tiền bạc
2. **Hiệu quả đào tạo**: Công ty đào tạo cần biết học viên nào có khả năng chuyển việc cao
3. **Chiến lược retention**: Giúp HR xây dựng chính sách giữ chân nhân tài hiệu quả
4. **Matching tốt hơn**: Kết nối đúng người với đúng công việc

**Ứng dụng thực tế:**
- Hệ thống HR Analytics trong doanh nghiệp
- Platform tuyển dụng thông minh
- Tư vấn nghề nghiệp cá nhân hóa
- Đánh giá hiệu quả chương trình đào tạo

### Mục tiêu cụ thể

1. ✅ **Implement ML pipeline từ đầu** sử dụng **ONLY NumPy** (không dùng Pandas, Scikit-learn)
2. ✅ **Xây dựng Logistic Regression** với gradient descent và regularization
3. ✅ **Phân tích dữ liệu sâu** với visualization (Matplotlib, Seaborn)
4. ✅ **Đạt accuracy > 75%** trên test set
5. ✅ **Implement evaluation metrics** từ đầu (accuracy, precision, recall, F1)

---

## 📊 Dataset

### Nguồn dữ liệu

**Dataset**: [HR Analytics: Job Change of Data Scientists](https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists)

**Nguồn**: Kaggle - HR Analytics Competition

### Mô tả các features

Dataset bao gồm **14 features** mô tả thông tin của ứng viên:

| Feature | Type | Description | 
|---------|------|-------------|
| `enrollee_id` | Categorical | ID duy nhất của ứng viên | 
| `city` | Categorical | Mã thành phố |
| `city_development_index` | Numeric | 
| `gender` | Categorical | Giới tính |
| `relevent_experience` | Categorical | Có kinh nghiệm liên quan hay không | 
| `enrolled_university` | Categorical | Loại trường đại học đang theo học | 
| `education_level` | Categorical | Trình độ học vấn | 
| `major_discipline` | Categorical | Chuyên ngành | 
| `experience` | Categorical | Số năm kinh nghiệm làm việc |
| `company_size` | Categorical | Quy mô công ty hiện tại | 
| `company_type` | Categorical | Loại hình công ty | 
| `last_new_job` | Categorical | Số năm kể từ lần đổi việc gần nhất | 
| `training_hours` | Numeric | Số giờ training đã hoàn thành | 
| **`target`** | **Binary** | **0: Không đổi việc, 1: Muốn đổi việc** | **0%** |

### Kích thước và đặc điểm dữ liệu

- **Training set**: 19,158 samples
- **Test set**: 2,129 samples (public)
- **Features**: 13 features (exclude ID) + 1 target
- **Class distribution**: Imbalanced (~75% class 0, ~25% class 1)
- **Missing values**: Nhiều features có missing data đáng kể
- **Data types**: Mix của numeric và categorical features

**Thách thức chính**:
1. ⚠️ **Class imbalance**: Cần xử lý cẩn thận
2. ⚠️ **Missing values**: Tỷ lệ cao ở một số features
3. ⚠️ **Categorical encoding**: Nhiều categorical features cần encode
4. ⚠️ **Feature scaling**: Các features có scale khác nhau

---

## 🔬 Method

### Quy trình xử lý dữ liệu

Toàn bộ preprocessing được implement bằng **NumPy thuần túy**:

#### 1. Data Loading

#### 2. Missing Value Handling
- **`gender`**: Điền "Unknown" (người dùng không cung cấp thông tin)
- **`company_size`**, **`company_type`**: Điền "Unknown" (tỉ lệ thiếu cao >30%, có thể là tín hiệu quan trọng)
- **`major_discipline`**: Điền "Unknown"
- Các cột còn lại: Điền Mode (giá trị xuất hiện nhiều nhất)

#### 3. Feature Encoding
- **Label Encoding**: Chuyển categorical → numeric
   1. **`experience`**: >20 → 21, <1 → 0, chuyển sang số
   2. **`last_new_job`**: never → 0, >4 → 5, chuyển sang số
   3. **`company_size`**: Chuyển khoảng thành số đại diện lấy trung bình của hai số đầu và cuối tương ứng.
   4. **`relevent_experience`**: Chuyển thành Binary (0/1)


#### 4. Feature Standardization
- **Z-score normalization**: $(x - \mu) / \sigma$
- **Purpose**: Cải thiện convergence của gradient descent


### Thuật toán sử dụng

### Logistic Regression

**Thuật toán:**
Mô hình hồi quy logistic sử dụng hàm sigmoid để dự đoán xác suất:

$$h(x) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$

Hàm mất mát (Binary Cross-Entropy) với regularization:

$$J(\mathbf{w}) = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i\log(h(x_i)) + (1-y_i)\log(1-h(x_i))\right] + \frac{\lambda}{2m}\|\mathbf{w}\|^2$$

Cập nhật gradient descent:

$$\mathbf{w} := \mathbf{w} - \alpha\left(\frac{1}{m}\mathbf{X}^T(\mathbf{h} - \mathbf{y}) + \frac{\lambda}{m}\mathbf{w}\right)$$

**Implement NumPy:**

- **Sigmoid function**: Sử dụng `np.clip(z, -500, 500)` để tránh số quá lớn làm `exp()` overflow. Công thức sigmoid được áp dụng toàn vector: `1 / (1 + np.exp(-z))` thay vì tính từng phần tử.

- **Forward pass**: Thay vì loop qua từng mẫu, tính linear model cho toàn bộ batch một lần: `linear_model = np.dot(X, weights) + bias`. X có shape (n_samples, n_features), weights có shape (n_features,) nên kết quả là vector (n_samples,).

- **Loss computation**: 
  - Binary cross-entropy được tính vector hóa: `-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))`
  - Clip y_pred để tránh log(0): `np.clip(y_pred, epsilon, 1 - epsilon)`
  - Regularization L2: `(lambda_reg / (2*m)) * np.sum(weights ** 2)` - bình phương tất cả weights cùng lúc
  - Regularization L1: `(lambda_reg / m) * np.sum(np.abs(weights))` - lấy abs tất cả cùng lúc

- **Gradient computation**: 
  - Error vector cho toàn bộ batch: `error = y_pred - y` (shape: n_samples,)
  - Gradient weights: `dw = np.dot(X.T, error) / n_samples` - X.T (n_features, n_samples) nhân error (n_samples,) = (n_features,)
  - Gradient bias: `db = np.sum(error) / n_samples` - tổng toàn bộ error
  - Regularization gradient: L2 `+ (lambda_reg / n_samples) * weights`, L1 `+ (lambda_reg / n_samples) * np.sign(weights)`

- **Parameter update**: Cập nhật toàn bộ weights cùng lúc: `weights -= learning_rate * dw` (vector subtraction)

---

### Naive Bayes

**Thuật toán:**
Phân loại dựa trên định lý Bayes với giả định độc lập có điều kiện:

$$P(y|x) = \frac{P(x|y)P(y)}{P(x)}$$

Với phân phối Gaussian:

$$P(x_j|y) = \frac{1}{\sqrt{2\pi\sigma_y^2}}\exp\left(-\frac{(x_j-\mu_y)^2}{2\sigma_y^2}\right)$$

Dự đoán class:

$$\hat{y} = \arg\max_c \left[\log P(y=c) + \sum_j \log P(x_j|y=c)\right]$$

**Implement NumPy:**

- **Huấn luyện (fit)**:
  - Khởi tạo mean, variance, prior cho từng class: `self.mean[idx, :] = np.mean(X_c, axis=0)` - tính mean qua tất cả mẫu của class c cùng lúc (không loop)
  - `X_c = X[y == c]` - boolean indexing để lấy mẫu của class c
  - Variance: `self.var[idx, :] = np.var(X_c, axis=0) + 1e-9` - thêm epsilon để tránh chia cho 0
  - Prior: `self.priors[idx] = X_c.shape[0] / n_samples` - tỉ lệ mẫu của class c

- **Log-likelihood calculation** (vectorized):
  - Tạo ma trận log_posteriors shape (n_samples, n_classes) chứa log P(y|x) cho từng mẫu và class
  - Với mỗi class: `log_prior = np.log(self.priors[idx])` - scalar value
  - Gaussian log-likelihood: `-0.5 * np.sum(np.log(2*π*var) + ((X - mean)²)/var, axis=1)`
    - `(X - mean)` broadcasting: X shape (n_samples, n_features), mean shape (n_features,) → (n_samples, n_features)
    - `((X - mean) ** 2) / var` - phép chia phần tử với phần tử
    - `np.sum(..., axis=1)` - cộng toàn bộ features cho mỗi mẫu → vector (n_samples,)
  - Kết quả: một cột trong log_posteriors = log_prior + log_likelihood (broadcast cộng scalar với vector)

- **Dự đoán (predict)**:
  - Gọi `_calculate_likelihood_vectorized(X)` trả về ma trận (n_samples, n_classes)
  - `np.argmax(log_posteriors, axis=1)` - tìm class có log-posterior cao nhất cho mỗi mẫu (axis=1)
  - `self.classes[indices]` - chuyển indices thành class labels

---

### K-Nearest Neighbors

**Thuật toán:**
Phân loại dựa trên k mẫu huấn luyện gần nhất trong không gian Euclidean:

$$d(\mathbf{x}, \mathbf{x}_i) = \sqrt{\sum_{j=1}^{n}(x_j - x_{i,j})^2}$$

Dự đoán: Lấy label xuất hiện nhiều nhất trong k neighbors gần nhất.

**Implement NumPy:**

- **Fit method**: Lưu trữ training data `self.X_train = X` và `self.y_train = y` (không huấn luyện)

- **Euclidean distance vectorized**:
  - Tối ưu hóa công thức: `||x - y||² = ||x||² + ||y||² - 2x·y`
  - Tính `X_squared = np.sum(X ** 2, axis=1, keepdims=True)` → shape (n_test, 1)
  - Tính `X_train_squared = np.sum(X_train ** 2, axis=1, keepdims=True).T` → shape (1, n_train)
  - Broadcasting: `X_squared + X_train_squared - 2 * np.dot(X, X_train.T)` → ma trận (n_test, n_train)
  - Mỗi phần tử [i,j] = khoảng cách giữa mẫu test i và train j
  - `np.sqrt()` để lấy căn bậc 2, sau đó `np.maximum(..., 0)` để tránh số âm do floating point error

- **Predict method**:
  - Gọi `_euclidean_distance_vectorized(X)` để tính toàn bộ ma trận khoảng cách (n_test, n_train) một lần
  - `np.argsort(distances, axis=1)` - sắp xếp indices theo khoảng cách tăng dần cho mỗi hàng
  - `[:, :self.k]` - lấy k neighbors gần nhất (k cột đầu tiên)
  - `k_nearest_labels = self.y_train[k_indices]` - lấy labels của k neighbors → shape (n_test, k)
  
- **Majority voting**:
  - `np.apply_along_axis(majority_vote, axis=1, arr=k_nearest_labels)` - áp dụng hàm majority_vote cho mỗi hàng (mỗi test sample)
  - Hàm majority_vote: `np.unique(labels, return_counts=True)` để đếm frequency, `np.argmax(counts)` để tìm label xuất hiện nhiều nhất
  - Kết quả là vector dự đoán (n_test,)

---

## ⚙️ Installation & Setup

### Requirements

- Python 3.8+
- NumPy 1.24.3
- Matplotlib 3.7.1
- Seaborn 0.12.2

### Cài đặt

```bash
# Clone repository
git clone https://github.com/Hieuabssy/HR-Analytics-JobChange-NumPy.git
cd HR-Analytics-JobChange-NumPy


# Install dependencies
pip install -r requirements.txt
```


---

## 🚀 Usage

### Hướng dẫn cách chạy từng phần

#### 1. Data Exploration
- Mở notebook**01_data_exploration.ipynb** rồi bấm run all hoặc bấm chạy từng cell

**Output**:
- Phân tích phân phối dữ liệu
- Visualization các features
- Missing value analysis
- Target distribution insights

#### 2. Data Preprocessing
- - Mở notebook**02_preprocessing.ipynb** rồi bấm run all hoặc bấm chạy từng cell


**Output**:
- Cleaned và encoded data
- Standardized features
- Train/test split
- Saved processed files trong `data/processed/`

#### 3. Model Training và Evaluation
- Mở notebook**03_modeling.ipynb** rồi bấm run all hoặc bấm chạy từng cell


**Output**:
- Trained models
- Performance metrics
- Visualizations 
- Conclustion


---

## 📈 Results

### Kết quả đạt được (metrics)

| Mô Hình | Độ Chính Xác Test | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **0.775** | **0.590** | 0.316 | 0.411 |
| **Naive Bayes** | 0.729 | 0.465 | **0.599** | **0.524** |
| **KNN (k=5)** | 0.756 | 0.507 | 0.367 | 0.426 |




### Hình ảnh trực quan hóa kết quả
<img src="img/img1.png" alt="Văn bản thay thế" width="500" height="300">
<img src="img/img2.png" alt="Văn bản thay thế" width="500" height="300">


---

## 📁 Project Structure

```
HW02/
│
├── README.md                          # Documentation đầy đủ (file này)
├── requirements.txt                   # Dependencies
│
├── data/
│   ├── raw/
│   │   ├── aug_train.csv             # Raw training data (19,158 samples)
│   │   └── aug_test.csv              # Raw test data (2,129 samples)
│   └── processed/
│       ├── X_train.npy               # Processed training features
│       ├── X_test.npy                # Processed test features
│       ├── y_train.npy               # Training labels
│       ├── y_test.npy                # Test labels
│       ├── full_precessed.csv        # full data after preprocessing
│       ├── test_processed.csv        # test data after preprocessing
│       └── train_processed.csv       # train data after preprocessing
│
├── notebooks/
│   ├── 01_data_exploration.ipynb     # EDA với visualization
│   ├── 02_preprocessing.ipynb        # Data cleaning và feature engineering
│   └── 03_modeling.ipynb             # Model training và evaluation
│
├── src/
│    ├── __init__.py                   # Package initialization
│    ├── data_processing.py            # Data loading, preprocessing, feature engineering
│    │                                 # Functions: load_csv
│    │                                 # label_encode, standardize, split_train_test
│    ├── visualization.py              # Plotting functions với Matplotlib/Seaborn
│    │                                 # Functions: plot_distribution, plot_heatmap,
│    │                                 # plot_confusion_matrix, plot_roc_curve
│    └── models.py                     # ML models implementation từ đầu
│                                      # Classes: LogisticRegression, NaiveBayes, KNN
│                                      # Functions: accuracy, precision, recall, f1,
└───img/                               # visualization image
                                       
```


## 💡 Challenges & Solutions

### Khó khăn gặp phải khi dùng NumPy

#### 1. **CSV Parsing without Pandas**

**Challenge**:
```python
# Pandas: 1 dòng
df = pd.read_csv('data.csv')

# NumPy: Phải implement custom parser
```

**Solution**:
- Đọc file line-by-line với Python built-in
- Parse CSV manually (handle quotes, commas)
- Convert sang NumPy array với dtype phù hợp
- **Lesson learned**: Pandas rất powerful, nhưng hiểu low-level operations quan trọng hơn

#### 2. **Categorical Encoding**

**Challenge**:
- NumPy không có built-in categorical handling
- Phải track mapping dictionaries manually

**Solution**:
```python
def label_encode(column):
    unique_vals = np.unique(column)
    mapping = {val: idx for idx, val in enumerate(unique_vals)}
    encoded = np.array([mapping[val] for val in column])
    return encoded, mapping
```
- **Optimization**: Vectorize với np.searchsorted cho large arrays
- **Trade-off**: Code phức tạp hơn nhưng hiểu rõ hơn cơ chế

#### 3. **Missing Value Detection**

**Challenge**:
```python
# Mixed types trong array (strings, numbers, None)
data = np.array([['1.0', 'abc', ''], ['2.0', 'def', '3.0']], dtype=object)
```

**Solution**:
- Kiểm tra empty strings và 'nan' strings
- Type conversion cẩn thận với try-except
- Separate handling cho numeric vs categorical

#### 4. **Memory Efficiency**

**Challenge**:
- Large dataset (19K+ samples) với many features
- NumPy arrays có thể consume nhiều RAM

**Solution**:
- In-place operations khi có thể: `X -= mean` thay vì `X = X - mean`
- Delete intermediate arrays: `del temp_array`
- Use appropriate dtypes: `float32` thay vì `float64` khi đủ precision

#### 5. **Numerical Stability trong Logistic Regression**

**Challenge**:
```python
# exp(-large_number) → 0 → division by zero
# log(0) → -inf
```

**Solution**:
```python
# Clip values
z = np.clip(z, -500, 500)
sigmoid = 1 / (1 + np.exp(-z))

# Add epsilon
epsilon = 1e-15
y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
```

#### 6. **Vectorization vs Readability**

**Challenge**:
- Vectorized code đôi khi khó đọc
- Trade-off giữa performance và maintainability

**Solution**:
```python
# Readable version
for i in range(len(X)):
    distances[i] = euclidean_distance(X[i], x_test)

# Vectorized version (faster nhưng khó đọc hơn)
distances = np.sqrt(np.sum((X - x_test)**2, axis=1))
```
- **Best practice**: Document vectorized code rõ ràng
- Sử dụng meaningful variable names

---

## 🚀 Future Improvements

### Hướng phát triển tiếp theo

#### 1. Cải thiện Model Performance

**Class Balancing**:
- [ ] Implement SMOTE (Synthetic Minority Over-sampling) với NumPy
- [ ] Class weight adjustment trong loss function
- [ ] Under-sampling majority class

**Advanced Algorithms**:
- [ ] Random Forest từ đầu (decision trees + bagging)
- [ ] Gradient Boosting implementation
- [ ] Neural Network với backpropagation (NumPy only)


## 👥 Contributors

### Thông tin tác giả

**Tên**: Vũ Nguyễn Trung Hiếu 

**MSSV**: 23122028 
**Trường**: Đại học Khoa học Tự nhiên, ĐHQG TP.HCM  


**Khoa**: Công nghệ Thông tin  

**GitHub**: https://github.com/Hieuabssy 

**Email**: trunghieuak2005@gmail.com

### Contributions

- 🔬 Research và phân tích bài toán
- 💻 Implementation toàn bộ codebase (NumPy only)
- 📊 Data analysis và visualization
- 📝 Documentation và README
- 🧪 Testing và validation

### Acknowledgments

- **Giảng viên**: Lê Nhựt Nam (lnnam@fit.hcmus.edu.vn)
- **Dataset**: Kaggle - HR Analytics Competition
- **Inspiration**: NumPy Documentation
- **Tools**: VS Code, Jupyter Notebook, Git

---

## 📄 License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2025 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
