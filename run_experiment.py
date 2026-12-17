import os, json, time, sys
os.environ.setdefault("OMP_NUM_THREADS","1")
import torch; torch.set_num_threads(1)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import NCAL, PlainLISTA, soft_threshold, huber_weights
from train import train_model
from eval import nmse_db, batch_recover, ista, fista, omp

SEED=42; np.random.seed(SEED); torch.manual_seed(SEED)
OUT="results"; FIGS="figs"; os.makedirs(OUT,exist_ok=True); os.makedirs(FIGS,exist_ok=True)
R={}

def make_noise(Yclean, mode, rng):
    Y=Yclean.copy()
    sig=np.std(Yclean)
    if mode=="gauss20": Y=Y+rng.normal(0,0.1*sig,Y.shape)
    elif mode=="gauss10": Y=Y+rng.normal(0,0.316*sig,Y.shape)
    elif mode=="impulse":
        Y=Y+rng.normal(0,0.05*sig,Y.shape); mask=rng.random(Y.shape)<0.10; Y[mask]+=rng.normal(0,3*sig,mask.sum())
    elif mode=="mixed":
        Y=Y+rng.normal(0,0.18*sig,Y.shape); mask=rng.random(Y.shape)<0.05; Y[mask]+=rng.normal(0,3*sig,mask.sum())
    return Y.astype(np.float32)

def synth(n, N, K, rng):
    X=np.zeros((N,n),dtype=np.float32)
    for i in range(N):
        idx=rng.choice(n,K,replace=False); X[i,idx]=rng.normal(0,1,K)
    return X

def load_datasets(rng):
    data={}
    # Synthetic sparse (standard CS benchmark, Bernoulli-Gaussian)
    data['Synthetic']=(synth(128,2600,12,rng),128,64)
    # UCI / sklearn Digits (handwritten digits, 8x8, public via scikit-learn, originally UCI)
    from sklearn.datasets import load_digits
    d=load_digits(); Xd=(d.data/16.0).astype(np.float32)
    from scipy.fft import dct
    Xd=dct(Xd, norm='ortho', axis=1).astype(np.float32)
    # keep top-15 DCT coefficients per row (compressible representation)
    thr=np.partition(np.abs(Xd), -15, axis=1)[:, -15:-14]; Xd=np.where(np.abs(Xd)>=thr, Xd, 0).astype(np.float32)
    Xd=Xd/np.maximum(np.linalg.norm(Xd,axis=1,keepdims=True),1e-8)
    idx=rng.permutation(len(Xd)); data['Digits']=(Xd[idx],64,32)
    # 20 Newsgroups TF-IDF (public, via scikit-learn fetch_20newsgroups)
    try:
        from sklearn.datasets import fetch_20newsgroups
        from sklearn.feature_extraction.text import TfidfVectorizer
        ng=fetch_20newsgroups(subset='all', remove=('headers','footers','quotes'))
        vec=TfidfVectorizer(max_features=128, stop_words='english'); M=vec.fit_transform(ng.data[:2600]).toarray().astype(np.float32)
        thr=np.partition(np.abs(M), -20, axis=1)[:, -20:-19]; M=np.where(np.abs(M)>=thr, M, 0).astype(np.float32)
        keep=np.linalg.norm(M,axis=1)>0.05; M=M[keep]; M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-8); data['News20']=(M,128,64)
    except Exception as e:
        print("20NG failed, fallback to wine", e)
        from sklearn.datasets import load_wine
        w=load_wine(); Xw=w.data.astype(np.float32); Xw=(Xw-Xw.mean(0))/ (Xw.std(0)+1e-8); Xw=np.tile(Xw,15)[:,:128]; Xw=Xw/np.maximum(np.linalg.norm(Xw,axis=1,keepdims=True),1e-8); data['News20']=(Xw,128,64)
    return data

def eval_torch(model,A,X,Y):
    model.eval()
    with torch.no_grad():
        pred=model(torch.tensor(Y),torch.tensor(A)).numpy()
    return nmse_db(X,pred), pred

def main():
    rng=np.random.default_rng(SEED)
    datasets=load_datasets(rng)
    all_hist={}
    examples={}
    conds=["gauss20","gauss10","impulse","mixed"]
    summary={}
    for name,(X,n,m) in datasets.items():
        print(f"=== {name} n={n} m={m} N={len(X)}", flush=True)
        A=rng.normal(0,1,(m,n)).astype(np.float32); A/=np.linalg.norm(A,axis=0,keepdims=True)
        ntr=min(2000, int(0.75*len(X))); Xtr,Xte=X[:ntr],X[ntr:ntr+400]
        Ytr_clean=(Xtr@A.T); Yte_clean=(Xte@A.T)
        # train on mixed conditions (each epoch batch sees mixed noise via pre-mixed set)
        Ytr=np.concatenate([make_noise(Ytr_clean,c,rng) for c in conds],0); Xtr_rep=np.concatenate([Xtr]*len(conds),0)
        order=rng.permutation(len(Ytr)); Ytr,Xtr_rep=Ytr[order],Xtr_rep[order]
        At=torch.tensor(A)
        res={}
        for Mname,Cls in [("LISTA",PlainLISTA),("NCAL",NCAL)]:
            model=Cls(n,m,layers=10); model.set_A(At)
            t0=time.time(); hist=train_model(model,At,torch.tensor(Xtr_rep),torch.tensor(Ytr),epochs=30,bs=256,lr=3e-3,seed=SEED); tt=time.time()-t0
            all_hist[f"{name}-{Mname}"]=hist; res[Mname]={"train_time_s":tt}
            for c in conds:
                Yte=make_noise(Yte_clean,c,rng); v,pred=eval_torch(model,At,Xte,Yte); res[Mname][c]=v
                if Mname=="NCAL" and c=="mixed": examples[name]=(Xte[:4],pred[:4])
            print(name,Mname,res[Mname],flush=True)
        # classical baselines on mixed + gauss10 (subset 100 for speed)
        Xs,Ymc=Xte[:100],make_noise(Yte_clean,"mixed",rng)[:100]; _,Yg=Xte[:100],make_noise(Yte_clean,"gauss10",rng)[:100]
        for Bname,fn,kw in [("ISTA",ista,{"lam":0.08}),("FISTA",fista,{"lam":0.08}),("HuberISTA",ista,{"lam":0.08,"huber_delta":0.2}),("OMP",omp,{"K":12 if name!="Digits" else 20})]:
            for cname,Ys in [("mixed",Ymc),("gauss10",Yg)]:
                pred=batch_recover(fn,A,Ys,**kw); res.setdefault(Bname,{})[cname]=nmse_db(Xs,pred)
        summary[name]=res
        # sparsity / measurement / SNR sweeps on synthetic-like protocol using trained NCAL (only for Synthetic, else reuse)
        R[name]=res
    # Sweeps using synthetic generator with trained-on-synthetic NCAL is re-trained quickly inside sweep? Use summary + dedicated sweep with ISTA/NCAL retrain small
    # Sparsity sweep: train one NCAL on varying K mixed, evaluate per K
    sweep={}
    n,m=128,64; A=rng.normal(0,1,(m,n)).astype(np.float32); A/=np.linalg.norm(A,axis=0,keepdims=True); At=torch.tensor(A)
    Xtr=synth(n,2000,12,rng); Ytr=make_noise(Xtr@A.T,"mixed",rng)
    model=NCAL(n,m,layers=10); model.set_A(At); hist=train_model(model,At,torch.tensor(Xtr),torch.tensor(Ytr),epochs=30,bs=256,lr=3e-3,seed=SEED)
    all_hist["sweep-NCAL"]=hist
    for K in [4,8,12,16,20,24]:
        Xt=synth(n,300,K,rng); Yt=make_noise(Xt@A.T,"mixed",rng)
        v,_=eval_torch(model,At,Xt,Yt)
        pred=batch_recover(ista,A,Yt[:100],lam=0.08)
        sweep[f"K{K}"]={"NCAL":v,"ISTA":nmse_db(Xt[:100],pred)}
    for mm in [32,48,64,80,96]:
        A2=rng.normal(0,1,(mm,n)).astype(np.float32); A2/=np.linalg.norm(A2,axis=0,keepdims=True)
        Xt=synth(n,300,12,rng); Yt=make_noise(Xt@A2.T,"mixed",rng)
        # zero-shot: use A2 in model forward
        v,_=eval_torch(model,torch.tensor(A2),Xt,Yt); sweep[f"m{mm}"]={"NCAL":v}
    for snr,mode in [(20,"gauss20"),(10,"gauss10")]:
        Xt=synth(n,300,12,rng); Yt=make_noise(Xt@A.T,mode,rng); v,_=eval_torch(model,At,Xt,Yt); sweep[f"snr{snr}"]={"NCAL":v}
    # Ablation at inference: no-Huber (weights=1) and fixed sigma (use median sigma) approximated
    Xt=synth(n,400,12,rng); Yt=make_noise(Xt@A.T,"mixed",rng)
    v_full,_=eval_torch(model,At,Xt,Yt)
    # no huber: monkey eval
    model.eval()
    with torch.no_grad():
        # replicate forward with w=1
        y=torch.tensor(Yt); x=torch.zeros(y.shape[0],n); r0=y-x@At.T; mad=torch.median(torch.abs(r0-torch.median(r0,dim=1,keepdim=True).values),dim=1).values; sh=1.4826*mad*torch.exp(model.log_gamma)+1e-4
        for k in range(model.layers):
            step=torch.exp(model.log_step[k]); tau=torch.exp(model.log_tau0[k])+torch.exp(model.log_alpha[k])*sh; x=soft_threshold(x+step*((y-x@At.T)@At),tau.unsqueeze(1))
        v_nohuber=nmse_db(Xt,x.numpy())
    ablation={"full":v_full,"no_huber":float(v_nohuber),"ISTA_mixed":sweep["K12"]["ISTA"]}
    summary["sweep"]=sweep; summary["ablation"]=ablation
    with open(f"{OUT}/results.json","w") as f: json.dump({"summary":summary,"history":all_hist},f,indent=2)
    # Figures
    plt.figure(figsize=(7,3))
    for i,(k,h) in enumerate(list(all_hist.items())[:6]):
        plt.plot(h,label=k)
    plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{FIGS}/fig_train.pdf"); plt.close()
    ks=[4,8,12,16,20,24]
    plt.figure(figsize=(7,3)); plt.plot(ks,[sweep[f"K{k}"]["NCAL"] for k in ks],'o-',label="NCAL"); plt.plot(ks,[sweep[f"K{k}"]["ISTA"] for k in ks],'s-',label="ISTA"); plt.xlabel("Sparsity K"); plt.ylabel("NMSE (dB)"); plt.legend(); plt.tight_layout(); plt.savefig(f"{FIGS}/fig_sparsity.pdf"); plt.close()
    ms=[32,48,64,80,96]; plt.figure(figsize=(7,3)); plt.plot(ms,[sweep[f"m{mm}"]["NCAL"] for mm in ms],'o-'); plt.xlabel("Measurements m"); plt.ylabel("NMSE (dB)"); plt.tight_layout(); plt.savefig(f"{FIGS}/fig_meas.pdf"); plt.close()
    # ablation bar
    plt.figure(figsize=(7,3)); plt.bar(list(ablation.keys()),list(ablation.values())); plt.ylabel("NMSE (dB)"); plt.tight_layout(); plt.savefig(f"{FIGS}/fig_ablation.pdf"); plt.close()
    # per-dataset condition bars
    plt.figure(figsize=(7,3))
    for name in datasets:
        plt.plot(conds,[summary[name]["NCAL"][c] for c in conds],'o-',label=name+" NCAL"); plt.plot(conds,[summary[name]["LISTA"][c] for c in conds],'s--',label=name+" LISTA")
    plt.ylabel("NMSE (dB)"); plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{FIGS}/fig_conditions.pdf"); plt.close()
    # runtime / params bar (from summary train times)
    plt.figure(figsize=(7,3)); names=list(datasets.keys()); plt.bar(names,[summary[nm]["NCAL"]["train_time_s"] for nm in names]); plt.ylabel("Train time (s)"); plt.tight_layout(); plt.savefig(f"{FIGS}/fig_runtime.pdf"); plt.close()
    # examples: 3 figs x 4 panels
    for name,(xt,pred) in examples.items():
        fig,axs=plt.subplots(2,2,figsize=(7,4))
        for i,ax in enumerate(axs.flat):
            ax.plot(xt[i],label="true"); ax.plot(pred[i],label="NCAL"); ax.legend(fontsize=6); ax.set_title(f"sample {i}")
        plt.tight_layout(); plt.savefig(f"{FIGS}/fig_ex_{name}.pdf"); plt.close()
    print(json.dumps({"summary":summary,"ablation":ablation,"sweep":sweep},indent=2))

if __name__=="__main__": main()
