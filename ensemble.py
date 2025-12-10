import numpy as np
import pandas as pd
import os, sys, pickle
from collections import Counter

try: import cupy as cp; xp=cp; print("🚀 [Ensemble-Boost] GPU 가속")
except: xp=np; print("🐢 [Ensemble-Boost] CPU 모드")
try: from utils import extract_utterances
except: sys.exit(1)

MODEL_DIR = 'models'; os.makedirs(MODEL_DIR, exist_ok=True)

# [수정] oversample 옵션 추가
CONFIG = {'vs':3000, 'hs':64, 'lr':0.001, 'eps':100, 'bs':32, 'n':5, 'oversample':True}

class AdvVec:
    def __init__(self, vs=3000): self.vs, self.w2i = vs, {}
    def build(self, t):
        w=[]
        for x in t: w.extend(x.lower().split())
        c = Counter(w).most_common(self.vs-1)
        self.w2i = {wd:i+1 for i,(wd,_) in enumerate(c)}
        self.w2i['<UNK>']=0
    def trans(self, t, f):
        b = np.zeros((len(t), self.vs))
        for i,x in enumerate(t):
            for w in x.lower().split():
                if (idx:=self.w2i.get(w,0)) < self.vs: b[i,idx]+=1
        return np.hstack([np.log1p(b), np.array(f)])

def feats(u):
    tw = sum(len(x.clean_text.split()) for x in u)
    if not u: return [0.0, 0.0]
    return [tw/len(u), len(set(" ".join([x.clean_text for x in u]).split()))/tw if tw else 0]

def load(f, v=None, is_train=False):
    if not os.path.exists(f): return None, None
    df = pd.read_csv(f); T, F, L = [], [], []
    for _, r in df.iterrows():
        fp = r['filename'].replace('\\', '/')
        if not os.path.exists(fp):
            if os.path.exists(os.path.join('.', fp)): fp = os.path.join('.', fp)
            else: continue
        try:
            utts = extract_utterances(fp, ['CHI'])
            T.append(" ".join([u.clean_text for u in utts]) or "<UNK>")
            F.append(feats(utts)); L.append(1 if r['group']=='SLI' else 0)
        except: continue

    if is_train:
        v.build(T)
        # [NEW] 텍스트와 특징(Feature)을 동시에 오버샘플링
        if CONFIG['oversample']:
            print(f"⚖️ Ens 증강 전: Total={len(L)}, SLI={sum(L)}")
            T_np, F_np, L_np = np.array(T), np.array(F), np.array(L)
            sli_idx = np.where(L_np==1)[0]; td_idx = np.where(L_np==0)[0]

            if len(sli_idx) > 0:
                sli_over = np.random.choice(sli_idx, size=len(td_idx), replace=True)
                new_idx = np.concatenate([td_idx, sli_over])
                np.random.shuffle(new_idx)

                T = T_np[new_idx].tolist()
                F = F_np[new_idx].tolist()
                L = L_np[new_idx].tolist()
                print(f"⚖️ Ens 증강 후: Total={len(L)}, SLI={sum(L)}")

    return v.trans(T, F), np.array(L).reshape(-1, 1)

def relu(x): return xp.maximum(0, x)
def sig(x): return 1/(1+xp.exp(-xp.clip(x,-500,500)))

class MLP:
    def __init__(self, ins, hs, s):
        r = xp.random.RandomState(s) if xp!=np else np.random.default_rng(s)
        self.W1 = r.randn(ins, hs)*np.sqrt(2./ins) if xp!=np else r.standard_normal((ins, hs))*np.sqrt(2./ins)
        self.W2 = r.randn(hs, 1)*np.sqrt(1./hs) if xp!=np else r.standard_normal((hs, 1))*np.sqrt(1./hs)
        self.b1, self.b2 = xp.zeros((1, hs)), xp.zeros((1, 1))
    def forward(self, x):
        self.A1 = relu(xp.dot(x, self.W1) + self.b1)
        return sig(xp.dot(self.A1, self.W2) + self.b2)
    def backward(self, x, y, p):
        m = x.shape[0]; dZ2 = p-y
        dW2 = xp.dot(self.A1.T, dZ2)/m; db2 = xp.sum(dZ2, 0, keepdims=True)/m
        dZ1 = xp.dot(dZ2, self.W2.T)*(self.A1>0)
        dW1 = xp.dot(x.T, dZ1)/m; db1 = xp.sum(dZ1, 0, keepdims=True)/m
        for pa, gr in [(self.W1,dW1),(self.b1,db1),(self.W2,dW2),(self.b2,db2)]: pa -= CONFIG['lr'] * gr

if __name__ == "__main__":
    vec = AdvVec(CONFIG['vs'])
    Xtr, ytr = load("split/ENNI_train.csv", vec, True)
    Xdev, ydev = load("split/ENNI_dev.csv", vec); Xte, yte = load("split/ENNI_test.csv", vec)
    with open(os.path.join(MODEL_DIR, "vocab_ensemble.pkl"), "wb") as f: pickle.dump(vec.w2i, f)

    Xtr, ytr = xp.asarray(Xtr), xp.asarray(ytr)
    Xdev, ydev = xp.asarray(Xdev), xp.asarray(ydev)
    Xte, yte = xp.asarray(Xte), xp.asarray(yte)

    mods = []
    print(f"✅ Input Dim: {Xtr.shape[1]}")

    for i in range(CONFIG['n']):
        m = MLP(Xtr.shape[1], CONFIG['hs'], 42+i)
        best_f1 = 0; best_w = None

        for e in range(CONFIG['eps']):
            perm = xp.random.permutation(len(Xtr)) if xp!=np else np.random.permutation(len(Xtr))
            Xt, yt = Xtr[perm], ytr[perm]
            for b in range(0, len(Xt), CONFIG['bs']):
                Xb, yb = Xt[b:b+CONFIG['bs']], yt[b:b+CONFIG['bs']]
                m.backward(Xb, yb, m.forward(Xb))

            # Validation F1 Calculation
            pred = (m.forward(Xdev)>0.5).astype(int)
            tp = xp.sum((ydev==1) & (pred==1))
            fp = xp.sum((ydev==0) & (pred==1))
            fn = xp.sum((ydev==1) & (pred==0))
            f1 = (2*tp) / (2*tp + fp + fn + 1e-15)
            if hasattr(f1, 'item'): f1 = f1.item()

            if f1 > best_f1:
                best_f1 = f1
                # Cupy array일 때 .copy() 필수
                best_w = (m.W1.copy(), m.b1.copy(), m.W2.copy(), m.b2.copy())

        if best_w: # 한 번이라도 갱신되었으면
            m.W1, m.b1, m.W2, m.b2 = best_w
        mods.append(m)
        print(f"Model {i+1} Best F1: {best_f1:.4f}")

        # Save
        path = os.path.join(MODEL_DIR, f"ensemble_model_{i}.npz")
        d = {k: (xp.asnumpy(v) if xp!=np else v) for k,v in
             {'W1':m.W1, 'b1':m.b1, 'W2':m.W2, 'b2':m.b2}.items()}
        np.savez(path, **d)

    # Final Test Check
    p = sum([m.forward(Xte) for m in mods])/len(mods)
    print(f"\n🚀 Ensemble Test Acc: {xp.mean((p>0.5)==yte).item()*100:.2f}%")