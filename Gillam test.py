import numpy as np
import pandas as pd
import os
import sys
import shutil
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# ==========================================
# 1. 파일 배치 및 설정
# ==========================================
MODEL_DIR = 'models'
SPLIT_DIR = 'split'
os.makedirs(SPLIT_DIR, exist_ok=True)

# 업로드된 파일들을 split 폴더로 이동
uploaded_files = ["gillam_train.csv", "gillam_dev.csv", "gillam_test.csv"]
for f in uploaded_files:
    if os.path.exists(f):
        shutil.move(f, os.path.join(SPLIT_DIR, f))
        print(f"✅ 파일 이동 완료: {f} -> {SPLIT_DIR}/")

TEST_FILE = os.path.join(SPLIT_DIR, "gillam_test.csv")

# ==========================================
# 2. 모델 클래스 정의 (불러오기용)
# ==========================================
def sig(x): return 1/(1+np.exp(-np.clip(x,-500,500)))
def relu(x): return np.maximum(0, x)
def tanh(x): return np.tanh(x)

class MLP:
    def load(self, p):
        d = np.load(p)
        self.W1, self.b1 = d['W1'], d['b1']
        self.W2, self.b2 = d['W2'], d['b2']
        self.input_dim = self.W1.shape[0]
    def forward(self, x):
        if x.shape[1] < self.input_dim:
            x = np.hstack([x, np.zeros((x.shape[0], self.input_dim - x.shape[1]))])
        elif x.shape[1] > self.input_dim:
            x = x[:, :self.input_dim]
        return sig(np.dot(relu(np.dot(x, self.W1)+self.b1), self.W2)+self.b2)

class LSTM:
    def load(self, p):
        d = np.load(p)
        self.We, self.Wx, self.Wh, self.b = d['We'], d['Wx'], d['Wh'], d['b']
        self.Wy, self.by = (d['Wyc'], d['byc']) if 'Wyc' in d else (d['Wy'], d['by'])
    def forward(self, x):
        h = np.zeros((len(x), 128)); c = np.zeros_like(h)
        emb = self.We[x]
        for t in range(30):
            l = np.dot(emb[:,t], self.Wx) + np.dot(h, self.Wh) + self.b
            i,f,g,o = np.split(l, 4, 1)
            c = sig(f)*c + sig(i)*tanh(g); h = sig(o)*tanh(c)
        return sig(np.dot(h, self.Wy) + self.by)

# ==========================================
# 3. 데이터 로드 및 전처리
# ==========================================
def get_raw(f):
    try: from utils import extract_utterances
    except: print("❌ utils.py가 필요합니다."); sys.exit(1)

    if not os.path.exists(f): return []
    D=[]
    print(f"📂 Gillam 데이터 로드 중: {f}")
    df = pd.read_csv(f)

    missing_cha = 0
    for _,r in df.iterrows():
        fp = r['filename'].replace('\\', '/')
        # 경로 보정 (현재 폴더에 Gillam 폴더가 있는지 확인)
        if not os.path.exists(fp):
            if os.path.exists(os.path.join('.', fp)): fp = os.path.join('.', fp)
            else:
                missing_cha += 1
                continue
        try:
            u = extract_utterances(fp, ['CHI']); t = " ".join([x.clean_text for x in u]) or "<UNK>"
            tw = sum(len(x.clean_text.split()) for x in u)
            mlu = tw/len(u) if u else 0
            ttr = len(set(t.split()))/tw if tw else 0
            D.append({'t':t, 'l':1 if r['group']=='SLI' else 0, 'f':[mlu, ttr]})
        except: continue

    if missing_cha > 0:
        print(f"⚠️ 경고: {missing_cha}개의 .cha 파일을 찾을 수 없습니다. 'Gillam' 폴더가 있는지 확인하세요.")

    return D

def prep_mlp(D, vp, target_dim=3000):
    with open(vp,'rb') as f: w2i=pickle.load(f)
    X = np.zeros((len(D), target_dim))
    unk_cnt = 0; total = 0
    for i,d in enumerate(D):
        for w in d['t'].lower().split():
            total += 1
            if (k:=w2i.get(w,0)) < target_dim: X[i,k]+=1
            if k==0: unk_cnt+=1
    print(f"   👉 OOV(모르는 단어) 비율: {unk_cnt/total*100:.1f}%")
    return np.log1p(X), np.array([d['l'] for d in D])

def prep_lstm(D, vp):
    with open(vp,'rb') as f: w2i=pickle.load(f)
    X = np.zeros((len(D), 30), dtype=int)
    for i,d in enumerate(D):
        ws = d['t'].lower().split()[:30]
        for j,w in enumerate(ws):
            idx = w2i.get(w,1)
            X[i,j] = idx if idx < len(w2i) else 1
    return X, np.array([d['l'] for d in D])

def prep_ens(D, vp, target_dim=3002):
    with open(vp,'rb') as f: w2i=pickle.load(f)
    bow_dim = target_dim - 2
    X, F = np.zeros((len(D), bow_dim)), np.array([d['f'] for d in D])
    for i,d in enumerate(D):
        for w in d['t'].lower().split():
            if (k:=w2i.get(w,0)) < bow_dim: X[i,k]+=1
    return np.hstack([np.log1p(X), F]), np.array([d['l'] for d in D])

# ==========================================
# 4. 평가 실행
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(TEST_FILE):
        print("❌ Gillam 테스트 파일이 없습니다.")
        sys.exit(1)

    raw = get_raw(TEST_FILE)
    if not raw:
        print("❌ 로드된 데이터가 없습니다. (Gillam 폴더 누락 가능성)")
        sys.exit(1)

    print("\n🌍 Cross-Corpus Evaluation (ENNI Models -> Gillam Data)")
    print("="*70)
    print(f"{'Model':<10} | {'Acc':<7} | {'Recall':<7} | {'Prec':<7} | {'F1':<7} | {'AUC':<7}")
    print("-" * 70)

    # 1. MLP
    try:
        m = MLP(); m.load(os.path.join(MODEL_DIR, "best_mlp.npz"))
        X, y = prep_mlp(raw, os.path.join(MODEL_DIR, "vocab_mlp.pkl"), target_dim=m.input_dim)
        p = m.forward(X); pr = (p>0.5).astype(int)
        print(f"{'MLP':<10} | {accuracy_score(y,pr):.4f}  | {recall_score(y,pr):.4f}  | {precision_score(y,pr,zero_division=0):.4f}  | {f1_score(y,pr):.4f}  | {roc_auc_score(y,p):.4f}")
    except Exception as e: print(f"MLP Error: {e}")

    # 2. LSTM
    try:
        m = LSTM(); m.load(os.path.join(MODEL_DIR, "best_lstm.npz"))
        X, y = prep_lstm(raw, os.path.join(MODEL_DIR, "vocab_lstm.pkl"))
        p = m.forward(X); pr = (p>0.5).astype(int)
        print(f"{'LSTM':<10} | {accuracy_score(y,pr):.4f}  | {recall_score(y,pr):.4f}  | {precision_score(y,pr,zero_division=0):.4f}  | {f1_score(y,pr):.4f}  | {roc_auc_score(y,p):.4f}")
    except Exception as e: print(f"LSTM Error: {e}")

    # 3. Ensemble
    try:
        m0 = MLP(); m0.load(os.path.join(MODEL_DIR, "ensemble_model_0.npz"))
        X, y = prep_ens(raw, os.path.join(MODEL_DIR, "vocab_ensemble.pkl"), target_dim=m0.input_dim)
        ps = []
        for i in range(5):
            if os.path.exists(p:=os.path.join(MODEL_DIR, f"ensemble_model_{i}.npz")):
                m = MLP(); m.load(p); ps.append(m.forward(X))

        if ps:
            p = np.mean(ps, 0); pr = (p>0.5).astype(int)
            print(f"{'Ensemble':<10} | {accuracy_score(y,pr):.4f}  | {recall_score(y,pr):.4f}  | {precision_score(y,pr,zero_division=0):.4f}  | {f1_score(y,pr):.4f}  | {roc_auc_score(y,p):.4f}")
    except Exception as e: print(f"Ensemble Error: {e}")