import numpy as np
import matplotlib.pyplot as plt
import time
import json
import pickle
from collections import Counter
from tabulate import tabulate
from sklearn.model_selection import train_test_split
import os

# =============================
# CẤU HÌNH DỮ LIỆU ĐẦU VÀO
# =============================
NPZ_FILE_PATH = r"D:\python\features_aug.npz" 
# Cấu hình lưu trữ
MODEL_SAVE_PATH = r"D:\python\decision_tree_model_cart.pkl"
SCALER_SAVE_PATH = r"D:\python\scaler.pkl"


# =============================
# 1️⃣ HÀM TÍNH IMPURITY
# =============================
def gini(Y):
    if len(Y) == 0:
        return 0.0
    classes = np.unique(Y)
    impurity = 1.0
    for c in classes:
        p = np.sum(Y == c) / len(Y)
        impurity -= p ** 2
    return impurity

# =============================
# 2️⃣ HÀM CHIA DỮ LIỆU
# =============================
def split_dataset(X, Y, feature_index, threshold):
    """Chia tập dữ liệu thành 2 tập con dựa trên ngưỡng và đặc trưng."""
    left_idx = X[:, feature_index] <= threshold
    right_idx = X[:, feature_index] > threshold
    return X[left_idx], Y[left_idx], X[right_idx], Y[right_idx]

# =============================
# 3️⃣ TÌM CHỖ CHIA TỐT NHẤT
# =============================
def best_split(X, Y):
    best_feat, best_thresh, best_gini_after, max_gain = None, None, 999, -1
    n_features = X.shape[1]
    current_gini = gini(Y)

    for feat in range(n_features):
        thresholds = np.unique(X[:, feat]) 
        for t in thresholds:
            X_left, Y_left, X_right, Y_right = split_dataset(X, Y, feat, t)
            
            if len(Y_left) == 0 or len(Y_right) == 0:
                continue

            # Tính Gini sau khi chia (Gini có trọng số)
            gini_after = (len(Y_left) / len(Y)) * gini(Y_left) + \
                         (len(Y_right) / len(Y)) * gini(Y_right)
            
            # Tính Gini Gain
            gain = current_gini - gini_after
            
            # Cập nhật điểm chia tốt nhất (tìm Gain lớn nhất)
            if gain > max_gain:
                best_feat, best_thresh, best_gini_after, max_gain = feat, t, gini_after, gain
    
    return best_feat, best_thresh, best_gini_after, max_gain 

# =============================
# 4️⃣ HÀM TẠO NODE LÁ
# =============================
def create_leaf(Y):
    counts = Counter(Y)
    return max(counts, key=counts.get)

# =============================
# 5️⃣ XÂY CÂY QUYẾT ĐỊNH (ĐỆ QUY) - CÓ THU THẬP GINI GAIN
# =============================
def build_tree(X, Y, depth=0, max_depth=10, min_size=5, min_gini_gain=0.001, gini_gains_by_depth=None):
    # Khởi tạo danh sách lưu gain nếu chưa có
    if gini_gains_by_depth is None:
        gini_gains_by_depth = []

    # Điều kiện dừng
    if depth >= max_depth or len(Y) <= min_size or len(np.unique(Y)) == 1:
        return create_leaf(Y)

    # Tìm chỗ chia tốt nhất
    feat, thresh, gini_after, gain = best_split(X, Y)
    
    # --- BỔ SUNG: Thu thập Gini Gain tại độ sâu hiện tại ---
    if depth >= len(gini_gains_by_depth):
        gini_gains_by_depth.append([])
    # Chỉ lưu gain nếu phép chia là hợp lệ (feat is not None)
    if feat is not None:
        gini_gains_by_depth[depth].append(gain)
    # --------------------------------------------------------
    
    # Điều kiện dừng (Pruning) dựa trên Gini Gain
    if feat is None or gain < min_gini_gain:
        return create_leaf(Y)

    # Thực hiện chia
    X_left, Y_left, X_right, Y_right = split_dataset(X, Y, feat, thresh)
    
    # Xây dựng nhánh con (Đệ quy), truyền list thu thập gain
    left = build_tree(X_left, Y_left, depth + 1, max_depth, min_size, min_gini_gain, gini_gains_by_depth)
    right = build_tree(X_right, Y_right, depth + 1, max_depth, min_size, min_gini_gain, gini_gains_by_depth)
    
    # Trả về node hiện tại
    return {"feature": feat, "threshold": thresh, "left": left, "right": right}

# =============================
# 6️⃣ HÀM DỰ ĐOÁN
# =============================
def predict_one(x, tree):
    """Dự đoán nhãn cho một mẫu x."""
    if not isinstance(tree, dict): # Nếu là node lá
        return tree
    if x[tree["feature"]] <= tree["threshold"]:
        return predict_one(x, tree["left"])
    else:
        return predict_one(x, tree["right"])

def predict(X, tree):
    """Dự đoán nhãn cho toàn bộ tập dữ liệu X."""
    return np.array([predict_one(x, tree) for x in X])

# =============================
# 7️⃣ HÀM ĐÁNH GIÁ
# =============================
def accuracy(Y_pred, Y_true):
    """Tính độ chính xác (Accuracy)."""
    return np.mean(Y_pred == Y_true)

def loss_fn(Y_pred, Y_true):
    """Tính Loss (trong trường hợp này là Tỷ lệ lỗi)."""
    return np.mean(Y_pred != Y_true)

# =============================
# 8️⃣ MAIN: TẢI & CHIA DỮ LIỆU
# =============================
print("Đang tải dữ liệu...")
try:
    # LƯU Ý: Phải sử dụng khóa 'X' và 'Y' trong file NPZ
    data = np.load(NPZ_FILE_PATH, allow_pickle=True)
    X = data["X"]
    Y = data["Y"] 
    try:
        # Thay đổi tên file json nếu cần
        label_map_path = os.path.join(os.path.dirname(NPZ_FILE_PATH), "label_map.json") 
        with open(label_map_path, "r") as f:
            label_map = json.load(f)
        classes_list = list(label_map.keys())
    except Exception:
        # Tạo nhãn mặc định nếu không tìm thấy file json
        classes_list = [f"Class {i}" for i in np.unique(Y)]
    
    label_names = {i: name for i, name in enumerate(classes_list)}
    
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file NPZ tại đường dẫn: {NPZ_FILE_PATH}")
    exit()
except KeyError as e:
    print(f"Lỗi Key: Không tìm thấy khóa {e} trong file NPZ. Hãy đảm bảo khóa là 'X' và 'Y'.")
    exit()

print(f"Đã tải {X.shape[0]} mẫu với {X.shape[1]} đặc trưng.")
print(f"Các lớp được nhận diện: {label_names}")

# Chia Train/Test
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y, shuffle=True)
print(f"Train set: {len(X_train)} mẫu, Test set: {len(X_test)} mẫu.")

# =============================
# HUẤN LUYỆN
# =============================
print(f"\nBắt đầu huấn luyện Decision Tree...\n")

start = time.time()
# Khởi tạo list để lưu Gini Gain
gini_gains_data = [] 
tree = build_tree(X_train, Y_train, max_depth=10, min_size=5, min_gini_gain=0.001, gini_gains_by_depth=gini_gains_data)
duration = time.time() - start

# Dự đoán trên tập test
Y_pred_test = predict(X_test, tree)

test_acc = accuracy(Y_pred_test, Y_test)
test_loss = loss_fn(Y_pred_test, Y_test)

print("==============================")
print(f"⏱️ Thời gian huấn luyện: {duration:.2f}s")
print(f"🎯 Test Accuracy: {test_acc:.4f}")
print(f"📉 Test Loss (Tỷ lệ lỗi): {test_loss:.4f}")

# =============================
# 9️⃣ BÁO CÁO ĐÁNH GIÁ
# =============================
# Precision / Recall / F1 từng nhãn
print("\nĐộ chính xác cho từng nhãn:\n")
labels = np.unique(Y_test)
class_report = []

for label in labels:
    tp = np.sum((Y_pred_test == label) & (Y_test == label))
    fp = np.sum((Y_pred_test == label) & (Y_test != label))
    fn = np.sum((Y_pred_test != label) & (Y_test == label))
    support = np.sum(Y_test == label)

    precision = tp / (tp + fp + 1e-9) 
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    class_report.append([
        label_names.get(label, f"Class {label}"),
        f"{precision:.2f}",
        f"{recall:.2f}",
        f"{f1:.2f}",
        support
    ])

print(tabulate(class_report, headers=["Class", "Precision", "Recall", "F1-score", "Support"], tablefmt="grid"))

# Confusion Matrix
labels_unique_y = np.unique(Y)
cm = np.zeros((len(labels_unique_y), len(labels_unique_y)), dtype=int)

for actual, predicted in zip(Y_test, Y_pred_test):
    row_idx = np.where(labels_unique_y == actual)[0][0]
    col_idx = np.where(labels_unique_y == predicted)[0][0]
    cm[row_idx, col_idx] += 1

plt.figure(figsize=(8, 7))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix", fontsize=14, weight='bold')
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks(np.arange(len(labels_unique_y)), [label_names.get(l, f"Class {l}") for l in labels_unique_y], rotation=45, ha='right')
plt.yticks(np.arange(len(labels_unique_y)), [label_names.get(l, f"Class {l}") for l in labels_unique_y])

for i in range(len(labels_unique_y)):
    for j in range(len(labels_unique_y)):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=10)
        
plt.colorbar(label='Số lượng mẫu')
plt.tight_layout()
plt.show()

# =============================
# 10️⃣ BIỂU ĐỒ TRỰC QUAN HÓA THUẬT TOÁN (BỔ SUNG)
# =============================
print("\n[Trực quan hóa thuật toán: Gini Gain theo độ sâu]")
# Tính Gini Gain Trung bình theo độ sâu
avg_gains = [np.mean(gains) for gains in gini_gains_data if gains]
depths = np.arange(len(avg_gains))

plt.figure(figsize=(10, 6))
plt.bar(depths, avg_gains, color='skyblue')
plt.title('Gini Gain Trung bình theo Chiều sâu Cây')
plt.xlabel('Chiều sâu (Depth)')
plt.ylabel('Average Gini Gain')
plt.xticks(depths)
plt.grid(axis='y', linestyle='--')
plt.show()

# =============================
# 💾 LƯU MODEL & SCALER
# =============================
model_path = MODEL_SAVE_PATH
with open(model_path, "wb") as f:
    pickle.dump(tree, f)
print(f"\n✅ Mô hình đã được lưu vào: {model_path}")

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1e-9

scaler_path = SCALER_SAVE_PATH
scaler_data_dict = {"mean": mean, "std": std}
with open(scaler_path, "wb") as f:
    pickle.dump(scaler_data_dict, f)
print(f"💾 Đã lưu scaler vào: {scaler_path}")