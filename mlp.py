import numpy as np
import pandas as pd
import os
import sys
import pickle
from collections import Counter

# ---------------------------------------------------------
# 🔥 [GPU 가속 설정] Cupy 감지 및 설정
# ---------------------------------------------------------
try:
    import cupy as cp
    xp = cp
    print("🚀 [MLP-Boost] Cupy(GPU) 가속 활성화")
except ImportError:
    xp = np
    print("🐢 [MLP-Boost] Numpy(CPU) 모드")

try:
    from utils import extract_utterances
except ImportError:
    print("❌ [오류] 'utils.py' 파일을 찾을 수 없습니다.")
    sys.exit(1)

# 폴더 생성
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
CONFIG = {
    'vocab_size': 3000,
    'hidden_size': 128,
    'learning_rate': 0.001,
    'epochs': 100,
    'batch_size': 32,
    'seed': 42,
    'model_path': os.path.join(MODEL_DIR, 'best_mlp.npz'),
    'vocab_path': os.path.join(MODEL_DIR, 'vocab_mlp.pkl'),
    'oversample': True  # [NEW] 데이터 증강 켜기
}

# 랜덤 시드 고정
if xp == np:
    rng = np.random.default_rng(CONFIG['seed'])
else:
    cp.random.seed(CONFIG['seed'])
    rng = cp.random

# ==========================================
# 2. 데이터 전처리
# ==========================================
class TextVectorizor:
    def __init__(self, vocab_size=3000):
        self.vocab_size = vocab_size
        self.word2idx = {}

    def build_vocab(self, texts):
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)
        counter = Counter(all_words)
        most_common = counter.most_common(self.vocab_size - 1)
        self.word2idx = {word: i+1 for i, (word, _) in enumerate(most_common)}
        self.word2idx['<UNK>'] = 0

    def transform(self, texts):
        batch_size = len(texts)
        features = np.zeros((batch_size, self.vocab_size), dtype=np.float64)
        for i, text in enumerate(texts):
            words = text.lower().split()
            for w in words:
                idx = self.word2idx.get(w, 0)
                if idx < self.vocab_size:
                    features[i, idx] += 1
        return np.log1p(features)

def load_data(csv_filename, vectorizer=None, is_train=False):
    if not os.path.exists(csv_filename):
        print(f"❌ 파일 없음: {csv_filename}")
        sys.exit(1)

    df = pd.read_csv(csv_filename)
    all_texts = []
    labels = []

    for _, row in df.iterrows():
        filepath = row['filename'].replace('\\', '/')
        if not os.path.exists(filepath):
            if os.path.exists(os.path.join('.', filepath)): filepath = os.path.join('.', filepath)
            else: continue

        label = 1 if row['group'] == 'SLI' else 0
        try:
            utts = extract_utterances(filepath, ['CHI'])
            full_text = " ".join([u.clean_text for u in utts])
            if not full_text.strip(): full_text = "<UNK>"
            all_texts.append(full_text)
            labels.append(label)
        except: continue

    if is_train and vectorizer:
        vectorizer.build_vocab(all_texts)

    # [핵심 변경점] 학습 데이터일 때만 오버샘플링 적용
    if is_train and CONFIG['oversample']:
        print(f"⚖️ 오버샘플링 전: Total={len(labels)}, SLI={sum(labels)}")

        # 데이터를 리스트로 변환하여 처리
        texts_np = np.array(all_texts)
        labels_np = np.array(labels)

        # 인덱스 분리
        sli_indices = np.where(labels_np == 1)[0]
        td_indices = np.where(labels_np == 0)[0]

        # TD 개수에 맞춰 SLI 랜덤 복제
        n_td = len(td_indices)
        if len(sli_indices) > 0:
            sli_oversampled = np.random.choice(sli_indices, size=n_td, replace=True)

            # 합치기
            new_indices = np.concatenate([td_indices, sli_oversampled])
            np.random.shuffle(new_indices)

            all_texts = texts_np[new_indices].tolist()
            labels = labels_np[new_indices].tolist()
            print(f"⚖️ 오버샘플링 후: Total={len(labels)}, SLI={sum(labels)} (1:1 비율 맞춤)")

    X = vectorizer.transform(all_texts)
    y = np.array(labels, dtype=np.float64).reshape(-1, 1)
    return X, y

# ==========================================
# 3. 모델 구현
# ==========================================
def sigmoid(x): return 1 / (1 + xp.exp(-xp.clip(x, -500, 500)))
def relu(x): return xp.maximum(0, x)

class MLP:
    def __init__(self, input_size, hidden_size):
        if xp == np:
            self.W1 = rng.standard_normal((input_size, hidden_size)) * np.sqrt(2. / input_size)
            self.W2 = rng.standard_normal((hidden_size, 1)) * np.sqrt(1. / hidden_size)
        else:
            self.W1 = xp.random.randn(input_size, hidden_size) * xp.sqrt(2. / input_size)
            self.W2 = xp.random.randn(hidden_size, 1) * xp.sqrt(1. / hidden_size)
        self.b1 = xp.zeros((1, hidden_size))
        self.b2 = xp.zeros((1, 1))
        self.grads = {}

    def forward(self, X):
        self.Z1 = xp.dot(X, self.W1) + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = xp.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2)
        return self.A2

    def backward(self, X, y, y_pred):
        m = X.shape[0]
        dZ2 = y_pred - y
        self.grads['dW2'] = xp.dot(self.A1.T, dZ2) / m
        self.grads['db2'] = xp.sum(dZ2, axis=0, keepdims=True) / m
        dA1 = xp.dot(dZ2, self.W2.T)
        dZ1 = dA1 * (self.Z1 > 0)
        self.grads['dW1'] = xp.dot(X.T, dZ1) / m
        self.grads['db1'] = xp.sum(dZ1, axis=0, keepdims=True) / m

    def save_weights(self, filepath):
        if xp != np:
            W1, b1 = xp.asnumpy(self.W1), xp.asnumpy(self.b1)
            W2, b2 = xp.asnumpy(self.W2), xp.asnumpy(self.b2)
        else:
            W1, b1, W2, b2 = self.W1, self.b1, self.W2, self.b2
        np.savez(filepath, W1=W1, b1=b1, W2=W2, b2=b2)

    def load_weights(self, filepath):
        if not os.path.exists(filepath): return
        data = np.load(filepath)
        self.W1 = xp.asarray(data['W1'])
        self.b1 = xp.asarray(data['b1'])
        self.W2 = xp.asarray(data['W2'])
        self.b2 = xp.asarray(data['b2'])

class AdamOptimizer:
    def __init__(self, model, lr=0.001):
        self.lr = lr
        self.beta1, self.beta2, self.epsilon = 0.9, 0.999, 1e-8
        self.t = 0
        self.m, self.v = {}, {}
        self.keys = ['W1', 'b1', 'W2', 'b2']
        for k in self.keys:
            p = getattr(model, k)
            self.m[k], self.v[k] = xp.zeros_like(p), xp.zeros_like(p)
    def step(self, model):
        self.t += 1
        for k in self.keys:
            grad = model.grads[f'd{k}']
            p = getattr(model, k)
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grad
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (grad**2)
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (xp.sqrt(v_hat) + self.epsilon)
            setattr(model, k, p)

def compute_loss(y, y_pred):
    epsilon = 1e-15
    y_pred = xp.clip(y_pred, epsilon, 1 - epsilon)
    return -xp.mean(y * xp.log(y_pred) + (1 - y) * xp.log(1 - y_pred))

# ==========================================
# 4. 실행 (Main)
# ==========================================
if __name__ == "__main__":
    print(f"🚀 학습 시스템 가동 (Module: {xp.__name__})")

    train_file = "split/ENNI_train.csv"
    dev_file = "split/ENNI_dev.csv"
    test_file = "split/ENNI_test.csv"

    # 1. 데이터 로드 (오버샘플링 적용됨)
    vectorizer = TextVectorizor(vocab_size=CONFIG['vocab_size'])
    X_train_np, y_train_np = load_data(train_file, vectorizer, is_train=True)
    X_dev_np, y_dev_np = load_data(dev_file, vectorizer, is_train=False)
    X_test_np, y_test_np = load_data(test_file, vectorizer, is_train=False)

    # 단어장 저장
    with open(CONFIG['vocab_path'], "wb") as f:
        pickle.dump(vectorizer.word2idx, f)

    # GPU 이동
    X_train = xp.asarray(X_train_np)
    y_train = xp.asarray(y_train_np)
    X_dev = xp.asarray(X_dev_np)
    y_dev = xp.asarray(y_dev_np)
    X_test = xp.asarray(X_test_np)
    y_test = xp.asarray(y_test_np)

    model = MLP(CONFIG['vocab_size'], CONFIG['hidden_size'])
    optimizer = AdamOptimizer(model, lr=CONFIG['learning_rate'])

    best_f1 = 0.0  # [중요] Accuracy가 아닌 F1 Score를 기준으로 저장

    for epoch in range(CONFIG['epochs']):
        if xp == np: perm = rng.permutation(X_train.shape[0])
        else: perm = xp.random.permutation(X_train.shape[0])
        X_train, y_train = X_train[perm], y_train[perm]

        epoch_loss = 0
        steps = 0
        for i in range(0, X_train.shape[0], CONFIG['batch_size']):
            X_b = X_train[i:i+CONFIG['batch_size']]
            y_b = y_train[i:i+CONFIG['batch_size']]

            pred = model.forward(X_b)
            loss = compute_loss(y_b, pred)
            model.backward(X_b, y_b, pred)
            optimizer.step(model)
            epoch_loss += loss
            steps += 1

        # Validation
        dev_pred = model.forward(X_dev)
        # F1 Score 계산을 위해 CPU(Numpy)로 가져옴
        dev_pred_label = (dev_pred > 0.5).astype(int)

        if xp != np:
            y_true_cpu = xp.asnumpy(y_dev).flatten()
            y_pred_cpu = xp.asnumpy(dev_pred_label).flatten()
        else:
            y_true_cpu, y_pred_cpu = y_dev.flatten(), dev_pred_label.flatten()

        # 직접 F1 계산 (TP, FP, FN)
        tp = np.sum((y_true_cpu == 1) & (y_pred_cpu == 1))
        fp = np.sum((y_true_cpu == 0) & (y_pred_cpu == 1))
        fn = np.sum((y_true_cpu == 1) & (y_pred_cpu == 0))

        precision = tp / (tp + fp + 1e-15)
        recall = tp / (tp + fn + 1e-15)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-15)
        acc = np.mean(y_true_cpu == y_pred_cpu)

        print(f"Epoch {epoch+1:02d} | Loss: {epoch_loss/steps:.4f} | Dev F1: {f1:.4f} (Acc: {acc*100:.2f}%)")

        # [핵심] F1 점수가 오르면 저장 (Recall이 0이 아닌 모델을 찾기 위함)
        if f1 > best_f1:
            best_f1 = f1
            model.save_weights(CONFIG['model_path'])
            print(f"   ⭐️ Best F1 Model 저장됨 ({f1:.4f})")

    # 최종 테스트
    model.load_weights(CONFIG['model_path'])
    test_pred = model.forward(X_test)
    test_label = (test_pred > 0.5).astype(int)
    test_acc = xp.mean(test_label == y_test).item()

    print("-" * 60)
    print(f"🏆 Final Test Accuracy: {test_acc*100:.2f}%")
    print(f"   (이제 comprehensive.py를 실행하면 Recall이 0이 아닐 것입니다)")