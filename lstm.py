import numpy as np
import pandas as pd
import os, sys, pickle
from collections import Counter

try: import cupy as cp; xp=cp; print("🚀 [LSTM-Boost] GPU 가속")
except: xp=np; print("🐢 [LSTM-Boost] CPU 모드")
try: from utils import extract_utterances
except: sys.exit(1)

MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

CONFIG = {
    'vocab_size': 3000, 'embed_dim': 64, 'hidden_size': 128, 'seq_len': 30,
    'learning_rate': 0.01, 'epochs': 100, 'batch_size': 32, 'seed': 42,
    'model_path': os.path.join(MODEL_DIR,'best_lstm.npz'),
    'vocab_path': os.path.join(MODEL_DIR,'vocab_lstm.pkl'),
    'oversample': True
}

if xp == np: rng = np.random.default_rng(CONFIG['seed'])
else: cp.random.seed(CONFIG['seed']); rng = cp.random

class SeqVectorizer:
    def __init__(self, vs=3000, sl=30): self.vs, self.sl = vs, sl
    def build(self, texts):
        w = []
        for t in texts: w.extend(t.lower().split())
        cnt = Counter(w).most_common(self.vs - 1)
        self.w2i = {wd: i+2 for i,(wd,_) in enumerate(cnt)}
        self.w2i['<PAD>'], self.w2i['<UNK>'] = 0, 1
    def transform(self, texts):
        seqs = np.zeros((len(texts), self.sl), dtype=np.int32)
        for i, t in enumerate(texts):
            wl = t.lower().split()[:self.sl]
            for j, wd in enumerate(wl):
                idx = self.w2i.get(wd, 1)
                seqs[i, j] = idx if idx < self.vs else 1
        return seqs

def load_seq(f, vec=None, is_train=False):
    if not os.path.exists(f): return None, None
    df = pd.read_csv(f)
    texts, labels = [], []
    for _, r in df.iterrows():
        fp = r['filename'].replace('\\', '/')
        if not os.path.exists(fp):
            if os.path.exists(os.path.join('.', fp)): fp = os.path.join('.', fp)
            else: continue
        try:
            utts = extract_utterances(fp, ['CHI'])
            txt = " ".join([u.clean_text for u in utts])
            texts.append(txt if txt.strip() else "<UNK>")
            labels.append(1 if r['group']=='SLI' else 0)
        except: continue

    if is_train:
        vec.build(texts)
        if CONFIG['oversample']:
            print(f"⚖️ LSTM 증강 전: Total={len(labels)}, SLI={sum(labels)}")
            T_np, L_np = np.array(texts), np.array(labels)
            sli_idx = np.where(L_np == 1)[0]
            td_idx = np.where(L_np == 0)[0]

            if len(sli_idx) > 0:
                sli_over = np.random.choice(sli_idx, size=len(td_idx), replace=True)
                new_idx = np.concatenate([td_idx, sli_over])
                np.random.shuffle(new_idx)
                texts = T_np[new_idx].tolist()
                labels = L_np[new_idx].tolist()
                print(f"⚖️ LSTM 증강 후: Total={len(labels)}, SLI={sum(labels)}")

    return vec.transform(texts), np.array(labels).reshape(-1, 1)

def sig(x): return 1/(1+xp.exp(-xp.clip(x,-100,100)))
def tanh(x): return xp.tanh(x)

class LSTMModel:
    def __init__(self, vs, ed, hs):
        # [수정] 여기가 빠져 있었습니다!
        self.hs = hs
        self.ed = ed

        # 초기화 (Xavier)
        if xp==np:
            self.We = np.random.randn(vs, ed)*0.01
            self.Wx = np.random.randn(ed, 4*hs)/np.sqrt(ed)
            self.Wh = np.random.randn(hs, 4*hs)/np.sqrt(hs)
            self.b  = np.zeros(4*hs)
            self.Wyc = np.random.randn(hs, 1)/np.sqrt(hs); self.byc = np.zeros((1,1))
        else:
            self.We = xp.random.randn(vs, ed)*0.01
            self.Wx = xp.random.randn(ed, 4*hs)/xp.sqrt(ed)
            self.Wh = xp.random.randn(hs, 4*hs)/xp.sqrt(hs)
            self.b  = xp.zeros(4*hs)
            self.Wyc = xp.random.randn(hs, 1)/xp.sqrt(hs); self.byc = xp.zeros((1,1))

    def forward(self, x):
        self.x = x; bs, sl = x.shape
        self.emb = self.We[x]
        h = xp.zeros((bs, self.hs)); c = xp.zeros((bs, self.hs))
        self.cache = {'h': xp.zeros((bs, sl+1, self.hs)), 'c': xp.zeros((bs, sl+1, self.hs)), 'g': xp.zeros((bs, sl, 4*self.hs))}
        for t in range(sl):
            xt = self.emb[:, t, :]
            lin = xp.dot(xt, self.Wx) + xp.dot(h, self.Wh) + self.b
            self.cache['g'][:,t] = lin
            i,f,g,o = xp.split(lin, 4, 1)
            c = sig(f)*c + sig(i)*tanh(g)
            h = sig(o)*tanh(c)
            self.cache['h'][:,t+1], self.cache['c'][:,t+1] = h, c
        return sig(xp.dot(h, self.Wyc) + self.byc)

    def backward(self, y, p):
        bs, sl = self.x.shape
        dy = (p-y)/bs
        self.dWyc = xp.dot(self.cache['h'][:,sl].T, dy); self.dbyc = xp.sum(dy, 0, keepdims=True)
        dh = xp.dot(dy, self.Wyc.T); dc = xp.zeros_like(dh)

        self.dWx, self.dWh, self.db = 0,0,0
        self.dWe = xp.zeros_like(self.We)

        for t in reversed(range(sl)):
            i,f,g,o = xp.split(self.cache['g'][:,t], 4, 1)
            i,f,g,o = sig(i), sig(f), tanh(g), sig(o)
            ct, prev_c = tanh(self.cache['c'][:,t+1]), self.cache['c'][:,t]
            do = dh*ct*o*(1-o)
            dc += dh*o*(1-ct**2)
            dg, di, df = dc*i*(1-g**2), dc*g*i*(1-i), dc*prev_c*f*(1-f)

            dG = xp.hstack((di,df,dg,do))
            self.dWx += xp.dot(self.emb[:,t].T, dG)
            self.dWh += xp.dot(self.cache['h'][:,t].T, dG)
            self.db  += xp.sum(dG, 0)

            dx = xp.dot(dG, self.Wx.T)
            dh = xp.dot(dG, self.Wh.T)
            dc = dc*f

            xp.add.at(self.dWe, self.x[:,t], dx)

    def step(self, lr):
        for p, g in [(self.We, self.dWe), (self.Wx, self.dWx), (self.Wh, self.dWh),
                     (self.b, self.db), (self.Wyc, self.dWyc), (self.byc, self.dbyc)]:
            p -= lr * xp.clip(g, -5, 5)

    def save(self, p):
        d = {k: (xp.asnumpy(v) if xp!=np else v) for k,v in
             {'We':self.We,'Wx':self.Wx,'Wh':self.Wh,'b':self.b,'Wyc':self.Wyc,'byc':self.byc}.items()}
        np.savez(p, **d)

if __name__ == "__main__":
    vec = SeqVectorizer(CONFIG['vocab_size'], CONFIG['seq_len'])
    X_tr_n, y_tr_n = load_seq("split/ENNI_train.csv", vec, True)
    X_dev_n, y_dev_n = load_seq("split/ENNI_dev.csv", vec, False)
    X_te_n, y_te_n = load_seq("split/ENNI_test.csv", vec, False)

    with open(CONFIG['vocab_path'], "wb") as f: pickle.dump(vec.w2i, f)

    X_tr, y_tr = xp.asarray(X_tr_n), xp.asarray(y_tr_n)
    X_dev, y_dev = xp.asarray(X_dev_n), xp.asarray(y_dev_n)
    X_te, y_te = xp.asarray(X_te_n), xp.asarray(y_te_n)

    model = LSTMModel(CONFIG['vocab_size']+2, CONFIG['embed_dim'], CONFIG['hidden_size'])
    best_f1 = 0.0

    for ep in range(CONFIG['epochs']):
        perm = xp.random.permutation(len(X_tr)) if xp!=np else np.random.permutation(len(X_tr))
        X_tr, y_tr = X_tr[perm], y_tr[perm]

        loss_sum = 0
        for i in range(0, len(X_tr), CONFIG['batch_size']):
            X_b, y_b = X_tr[i:i+CONFIG['batch_size']], y_tr[i:i+CONFIG['batch_size']]
            pred = model.forward(X_b)
            model.backward(y_b, pred)
            model.step(CONFIG['learning_rate'])
            loss_sum += -xp.mean(y_b*xp.log(pred+1e-15)+(1-y_b)*xp.log(1-pred+1e-15))

        dev_pred = model.forward(X_dev)
        pred_lbl = (dev_pred > 0.5).astype(int)

        tp = xp.sum((y_dev==1) & (pred_lbl==1))
        fp = xp.sum((y_dev==0) & (pred_lbl==1))
        fn = xp.sum((y_dev==1) & (pred_lbl==0))
        f1 = (2*tp) / (2*tp + fp + fn + 1e-15)
        if hasattr(f1, 'item'): f1 = f1.item()

        print(f"Epoch {ep+1:02d} | Loss: {loss_sum:.4f} | Dev F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            model.save(CONFIG['model_path'])
            print(f"   ⭐️ Best F1 Model Saved ({f1:.4f})")

    d = np.load(CONFIG['model_path'])
    model.We = xp.asarray(d['We']); model.Wx = xp.asarray(d['Wx']); model.Wh = xp.asarray(d['Wh'])
    model.b = xp.asarray(d['b']); model.Wyc = xp.asarray(d['Wyc']); model.byc = xp.asarray(d['byc'])

    test_acc = xp.mean((model.forward(X_te)>0.5)==y_te).item()
    print(f"\n🏆 Final Test Accuracy: {test_acc*100:.2f}%")