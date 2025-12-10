import matplotlib.pyplot as plt, numpy as np, pandas as pd, os, pickle

MODEL_DIR, RESULT_DIR = 'models', 'results'
os.makedirs(RESULT_DIR, exist_ok=True)

def plot_imbalance():
    c = pd.read_csv("split/ENNI_train.csv")['group'].value_counts()
    plt.figure(figsize=(6,6))
    plt.pie([c.get('TD',0), c.get('SLI',0)], labels=['TD','SLI'], autopct='%1.1f%%', colors=['skyblue','salmon'])
    plt.title("Class Imbalance")
    plt.savefig(os.path.join(RESULT_DIR, 'data_imbalance.png'), dpi=300)

def plot_importance():
    try:
        with open(os.path.join(MODEL_DIR, "vocab_mlp.pkl"),'rb') as f: v = pickle.load(f)
        w = np.load(os.path.join(MODEL_DIR, "best_mlp.npz"))['W1']
        imp = np.sum(np.abs(w), 1)
        idx = np.argsort(imp)[-15:]
        i2w = {i:k for k,i in v.items()}
        plt.figure(figsize=(10,6))
        plt.barh(range(15), imp[idx], color='mediumpurple')
        plt.yticks(range(15), [i2w.get(i,'UNK') for i in idx])
        plt.title("Top 15 Important Words (MLP)")
        plt.savefig(os.path.join(RESULT_DIR, 'word_importance.png'), dpi=300)
    except: pass

def plot_comp():
    # 수동 입력 (로그 기반)
    m = ['MLP', 'LSTM', 'Ensemble']
    acc = [91.67, 80.00, 80.00]
    plt.figure(figsize=(6,5))
    b = plt.bar(m, acc, color=['crimson','gray','gray'])
    plt.axhline(80, color='k', linestyle='--', label='Baseline')
    plt.ylim(0, 100); plt.title("Final Accuracy")
    for r in b: plt.text(r.get_x()+r.get_width()/2, r.get_height(), f"{r.get_height()}%", ha='center', va='bottom')
    plt.savefig(os.path.join(RESULT_DIR, 'final_performance.png'), dpi=300)

if __name__ == "__main__":
    plot_imbalance(); plot_importance(); plot_comp()
    print("✅ All Visualizations Saved!")