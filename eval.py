"""Classical baselines and evaluation metrics."""
import numpy as np

def nmse_db(x, xh):
    x = np.asarray(x); xh = np.asarray(xh)
    return float(10*np.log10(np.mean(np.sum((x-xh)**2,axis=1)/np.maximum(np.sum(x**2,axis=1),1e-12))+1e-12))

def soft(z, t): return np.sign(z)*np.maximum(np.abs(z)-t,0)

def ista(A, y, iters=200, lam=0.05, huber_delta=None):
    m,n = A.shape; x = np.zeros(n); L = np.linalg.norm(A,2)**2
    for _ in range(iters):
        r = y - A@x
        if huber_delta is not None:
            w = np.minimum(1.0, huber_delta/np.maximum(np.abs(r),1e-8)); g = A.T@(w*r)
        else: g = A.T@r
        x = soft(x + g/L, lam/L)
    return x

def fista(A, y, iters=200, lam=0.05):
    m,n=A.shape; x=np.zeros(n); z=x.copy(); t=1.0; L=np.linalg.norm(A,2)**2
    for _ in range(iters):
        g=A.T@(y-A@z); xn=soft(z+g/L, lam/L); tn=(1+np.sqrt(1+4*t*t))/2; z=xn+((t-1)/tn)*(xn-x); x,t=xn,tn
    return x

def omp(A, y, K):
    m,n=A.shape; x=np.zeros(n); r=y.copy(); S=[]
    An=A/np.maximum(np.linalg.norm(A,axis=0),1e-12)
    for _ in range(K):
        j=int(np.argmax(np.abs(An.T@r)))
        if j in S: break
        S.append(j); coef,_ ,_,_=np.linalg.lstsq(A[:,S],y,rcond=None); r=y-A[:,S]@coef
    if S:
        coef,_,_,_=np.linalg.lstsq(A[:,S],y,rcond=None); x[S]=coef
    return x

def batch_recover(fn, A, Y, **kw):
    return np.stack([fn(A, Y[i], **kw) for i in range(Y.shape[0])])
