import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, precision_recall_curve, average_precision_score, confusion_matrix

MODEL_DIR, RESULT_DIR = 'models', 'results'
os.makedirs(RESULT_DIR, exist_ok=True)

# 시각화 스타일
plt.style.use('default')

def sig(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def relu(x): return np.maximum(0, x)
def tanh(x): return np.tanh(x)

class MLP:
    def load(self, p):
        d = np.load(p)
        self.W1, self.b1 = d['W1'], d['b1']
        self.W2, self.b2 = d['W2'], d['b2']
        # 입력 차원 자동 감지
        self.input_dim = self.W1.shape[0]

    def forward(self, x):
        # 데이터 차원이 모델보다 작으면 패딩, 크면 자르기 (안전장치)
        if x.shape[1] < self.input_dim:
            x = np.hstack([x, np.zeros((x.shape[0], self.input_dim - x.shape[1]))])
        elif x.shape[1] > self.input_dim:
            x = x[:, :self.input_dim]

        return sig(np.dot(relu(np.dot(x, self.W1)+self.b1), self.W2)+self.b2)

class LSTM:
    def load(self, p):
        d = np.load(p)
        self.We, self.Wx, self.Wh, self.b = d['We'], d['Wx'], d['Wh'], d['b']
        # [수정] Wyc와 Wy 이름 호환성 처리
        if 'Wyc' in d: self.Wy, self.by = d['Wyc'], d['byc']
        else: self.Wy, self.by = d['Wy'], d['by']

    def forward(self, x):
        h = np.zeros((len(x), 128)); c = np.zeros_like(h)
        emb = self.We[x]
        for t in range(30):
            l = np.dot(emb[:,t], self.Wx) + np.dot(h, self.Wh) + self.b
            i,f,g,o = np.split(l, 4, 1)
            c = sig(f)*c + sig(i)*tanh(g); h = sig(o)*tanh(c)
        return sig(np.dot(h, self.Wy) + self.by)

def get_raw(f):
    from utils import extract_utterances
    if not os.path.exists(f): return []
    D=[]
    print(f"📂 데이터 로드: {f}")
    for _,r in pd.read_csv(f).iterrows():
        fp = r['filename'].replace('\\', '/')
        if not os.path.exists(fp):
            if os.path.exists(os.path.join('.', fp)): fp = os.path.join('.', fp)
            else: continue
        try:
            u = extract_utterances(fp, ['CHI']); t = " ".join([x.clean_text for x in u]) or "<UNK>"
            tw = sum(len(x.clean_text.split()) for x in u)
            D.append({'t':t, 'l':1 if r['group']=='SLI' else 0, 'f':[tw/len(u) if u else 0, len(set(t.split()))/tw if tw else 0]})
        except: continue
    return D

# [수정] target_dim 인자를 받아서 강제로 차원 맞춤
def prep_mlp(D, vp, target_dim=3000):
    with open(vp,'rb') as f: w2i=pickle.load(f)
    X = np.zeros((len(D), target_dim)) # 모델 크기에 맞춤
    for i,d in enumerate(D):
        for w in d['t'].lower().split():
            if (k:=w2i.get(w,0)) < target_dim: X[i,k]+=1
    return np.log1p(X), np.array([d['l'] for d in D])

def prep_lstm(D, vp):
    with open(vp,'rb') as f: w2i=pickle.load(f)
    # LSTM은 Embedding lookup이라 차원 오류가 덜하지만 안전하게
    X = np.zeros((len(D), 30), dtype=int)
    max_idx = len(w2i) + 1 # UNK 등 고려
    for i,d in enumerate(D):
        ws = d['t'].lower().split()[:30]
        for j,w in enumerate(ws):
            idx = w2i.get(w,1)
            X[i,j] = idx if idx < max_idx else 1
    return X, np.array([d['l'] for d in D])

# [수정] target_dim 인자 추가
def prep_ens(D, vp, target_dim=3002):
    with open(vp,'rb') as f: w2i=pickle.load(f)
    bow_dim = target_dim - 2 # Feature 2개 뺌
    X, F = np.zeros((len(D), bow_dim)), np.array([d['f'] for d in D])
    for i,d in enumerate(D):
        for w in d['t'].lower().split():
            if (k:=w2i.get(w,0)) < bow_dim: X[i,k]+=1
    return np.hstack([np.log1p(X), F]), np.array([d['l'] for d in D])

if __name__ == "__main__":
    raw = get_raw("split/ENNI_test.csv")
    if not raw: sys.exit(1)
    res = {}

    # --- 1. MLP 평가 ---
    print("\n🔹 [1] MLP 모델...")
    try:
        m = MLP(); m.load(os.path.join(MODEL_DIR, "best_mlp.npz"))
        print(f"   👉 모델 차원 감지됨: {m.input_dim}")
        # 감지된 차원으로 데이터 생성
        X, y = prep_mlp(raw, os.path.join(MODEL_DIR, "vocab_mlp.pkl"), target_dim=m.input_dim)
        res['MLP'] = (y, m.forward(X))
        print("   ✅ 성공")
    except Exception as e: print(f"   ❌ 실패: {e}")

    # --- 2. LSTM 평가 ---
    print("\n🔹 [2] LSTM 모델...")
    try:
        m = LSTM(); m.load(os.path.join(MODEL_DIR, "best_lstm.npz"))
        X, y = prep_lstm(raw, os.path.join(MODEL_DIR, "vocab_lstm.pkl"))
        res['LSTM'] = (y, m.forward(X))
        print("   ✅ 성공")
    except Exception as e: print(f"   ❌ 실패: {e}")

    # --- 3. Ensemble 평가 ---
    print("\n🔹 [3] Ensemble 모델...")
    try:
        # 첫 번째 모델을 로드해서 차원 확인
        m0 = MLP(); m0.load(os.path.join(MODEL_DIR, "ensemble_model_0.npz"))
        detected_dim = m0.input_dim
        print(f"   👉 앙상블 차원 감지됨: {detected_dim}")

        X, y = prep_ens(raw, os.path.join(MODEL_DIR, "vocab_ensemble.pkl"), target_dim=detected_dim)
        ps = []
        for i in range(5):
            m = MLP(); m.load(os.path.join(MODEL_DIR, f"ensemble_model_{i}.npz"))
            ps.append(m.forward(X))
        res['Ensemble'] = (y, np.mean(ps, 0))
        print("   ✅ 성공")
    except Exception as e: print(f"   ❌ 실패: {e}")

    if not res: sys.exit(1)

    print("\n" + "="*80)
    print(f"{'Model':<10}|{'Acc':<7}|{'Prec':<7}|{'Rec':<7}|{'Spec':<7}|{'F1':<7}|{'AUC':<7}")
    print("-"*80)
    plt.figure(figsize=(14, 6))
    colors = {'MLP': 'crimson', 'LSTM': 'gray', 'Ensemble': 'royalblue'}

    for nm, (y, p) in res.items():
        pr = (p>0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pr).ravel()
        print(f"{nm:<10}|{accuracy_score(y, pr):.4f} |{precision_score(y, pr, zero_division=0):.4f} |{recall_score(y, pr, zero_division=0):.4f} |{tn/(tn+fp) if tn+fp else 0:.4f} |{f1_score(y, pr, zero_division=0):.4f} |{auc(*roc_curve(y, p)[:2]):.4f}")

        fpr, tpr, _ = roc_curve(y, p)
        plt.subplot(1,2,1); plt.plot(fpr, tpr, label=f'{nm} (AUC={auc(fpr,tpr):.2f})', color=colors[nm], lw=2)
        pc, rc, _ = precision_recall_curve(y, p)
        plt.subplot(1,2,2); plt.plot(rc, pc, label=f'{nm} (AP={average_precision_score(y,p):.2f})', color=colors[nm], lw=2)

    plt.subplot(1,2,1); plt.plot([0,1],[0,1],'k--'); plt.legend(); plt.title('ROC Curve'); plt.grid(alpha=0.3)
    plt.subplot(1,2,2); plt.legend(); plt.title('PR Curve'); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(RESULT_DIR, 'all_models_evaluation.png'), dpi=300)
    plt.show()