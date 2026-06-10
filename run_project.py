import os
import glob
import time
import cv2
import numpy as np

# Define class names and folders in correct order matchingpredict_class.m:
# 1 = NEUTROPHIL, 2 = MONOCYTE, 3 = ESNOPHIL, 4 = LYMPHOCYTE
CLASS_NAMES = ["NEUTROPHIL", "MONOCYTE", "ESNOPHIL", "LYMPHOCYTE"]
FOLDERS = ["./NEUTROPHIL", "./MONOCYTE", "./ESNOPHIL", "./LYMPHOCYTE"]

def compute_lbp(image):
    h, w = image.shape
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    offsets = [
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1)
    ]
    center = image[1:-1, 1:-1]
    for i, (dr, dc) in enumerate(offsets):
        neighbor = image[1+dr:h-1+dr, 1+dc:w-1+dc]
        lbp += ((neighbor >= center) << i).astype(np.uint8)
    return lbp

def create_uniform_lut():
    lut = np.zeros(256, dtype=np.uint8)
    next_label = 0
    for val in range(256):
        bits = [(val >> i) & 1 for i in range(8)]
        transitions = abs(bits[0] - bits[7]) + sum(abs(bits[i+1] - bits[i]) for i in range(7))
        if transitions <= 2:
            lut[val] = next_label
            next_label += 1
        else:
            lut[val] = 58
    return lut

LBP_LUT = create_uniform_lut()

def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1] # Saturation channel
    lbp_img = compute_lbp(sat)
    mapped_lbp = LBP_LUT[lbp_img]
    hist, _ = np.histogram(mapped_lbp, bins=np.arange(60))
    hist = hist.astype(np.float64) / hist.sum()
    return hist

def cosine_similarity(x, y):
    dot_prod = np.dot(x, y)
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)
    if norm_x == 0 or norm_y == 0:
        return 0.0
    return dot_prod / (norm_x * norm_y)

def main():
    print("=" * 60)
    print(" WBC Classification Evaluation (Python Replication of MATLAB Pipeline)")
    print("=" * 60)
    
    n_train = 250
    print(f"\nStep 1: Extracting LBP Features for Template Generation (N={n_train} per class)...")
    
    mean_features = np.zeros((4, 59))
    class_features_list = []
    
    for i, folder in enumerate(FOLDERS):
        t0 = time.time()
        # Find all .jpeg files in folder
        img_paths = sorted(glob.glob(os.path.join(folder, "*.jpeg")))
        if len(img_paths) < n_train:
            print(f"Warning: Only found {len(img_paths)} images in {folder}, expected {n_train}.")
            n_class = len(img_paths)
        else:
            n_class = n_train
            
        features = []
        for path in img_paths[:n_class]:
            feat = extract_features(path)
            if feat is not None:
                features.append(feat)
                
        features = np.array(features)
        class_features_list.append(features)
        
        # Calculate column-wise average vector (1x59)
        mean_features[i, :] = np.mean(features, axis=0)
        t1 = time.time()
        print(f" - {CLASS_NAMES[i]:<10}: Extracted features from {len(features)} images ({t1-t0:.2f} seconds)")

    print("\nStep 2: Evaluating test images & generating Confusion Matrix...")
    confusion_mat = np.zeros((4, 4), dtype=int)
    
    for i, folder in enumerate(FOLDERS):
        t0 = time.time()
        img_paths = sorted(glob.glob(os.path.join(folder, "*.jpeg")))
        
        for path in img_paths:
            feat = extract_features(path)
            if feat is None:
                continue
                
            # Predict class based on max Cosine Similarity with templates
            similarities = [cosine_similarity(feat, mean_features[j, :]) for j in range(4)]
            pred_class = np.argmax(similarities) # 0-indexed (0=NEUTRO, 1=MONO, 2=ESNO, 3=LYMPHO)
            
            # Update confusion matrix (Row: Actual, Col: Predicted)
            confusion_mat[i, pred_class] += 1
            
        t1 = time.time()
        print(f" - Evaluated {CLASS_NAMES[i]:<10} test folder in {t1-t0:.2f} seconds")

    print("\n" + "=" * 60)
    print(" RESULTS REPORT")
    print("=" * 60)
    
    print("\nConfusion Matrix:")
    print("Actual \\ Predicted | Neutrophil | Monocyte | Eosinophil | Lymphocyte | Total")
    print("-" * 75)
    for i in range(4):
        row_str = f"{CLASS_NAMES[i]:<18} | "
        for j in range(4):
            row_str += f"{confusion_mat[i, j]:^10} | "
        row_str += f"{confusion_mat[i, :].sum():^5}"
        print(row_str)
    
    print("-" * 75)
    col_sum_str = f"{'Total Predicted':<18} | "
    for j in range(4):
        col_sum_str += f"{confusion_mat[:, j].sum():^10} | "
    col_sum_str += f"{confusion_mat.sum():^5}"
    print(col_sum_str)
    
    # Calculate performance metrics
    diag = np.trace(confusion_mat)
    total_samples = confusion_mat.sum()
    overall_acc = (diag / total_samples) * 100
    
    print(f"\nOverall Classification Accuracy: {overall_acc:.2f}%")
    
    print("\nPerformance Metrics Breakdown:")
    print("-" * 88)
    print(f"{'Class':<12} | {'Custom Acc (Buggy)':<18} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Standard Acc':<12}")
    print("-" * 88)
    
    for i in range(4):
        tp = confusion_mat[i, i]
        row_sum = confusion_mat[i, :].sum()
        col_sum = confusion_mat[:, i].sum()
        fp = col_sum - tp
        fn = row_sum - tp
        tn = total_samples - (tp + fp + fn)
        
        # Flawed custom metric used in MATLAB code:
        # class_acc = (num + res)/total where res = row_sum + col_sum
        custom_acc = ((tp + row_sum + col_sum) / total_samples) * 100
        
        # Standard metrics
        precision = (tp / col_sum * 100) if col_sum > 0 else 0.0
        recall = (tp / row_sum * 100) if row_sum > 0 else 0.0
        f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        std_acc = ((tp + tn) / total_samples) * 100
        
        print(f"{CLASS_NAMES[i]:<12} | {custom_acc:>16.2f}% | {precision:>8.2f}% | {recall:>8.2f}% | {f1_score:>8.2f}% | {std_acc:>10.2f}%")
    print("-" * 88)

if __name__ == "__main__":
    main()
