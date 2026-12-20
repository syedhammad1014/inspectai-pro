"""Industrial defect inspection: synthetic training data, real ML model, real metrics.
Features are extracted from images (colour, texture, edges, defect blobs) and a
RandomForest classifies PASS / DEFECT. Works offline, no API key."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def make_image(rng, defect):
    img = rng.normal(180, 28, (64,64,3)).clip(0,255)
    # product body
    img[10:54,10:54] += rng.normal(20,5)
    if defect:
        for _ in range(rng.integers(1,5)):
            y,x = rng.integers(12,52,2); r=int(rng.integers(2,7))
            yy,xx=np.ogrid[:64,:64]; mask=(yy-y)**2+(xx-x)**2<=r*r
            img[mask]=rng.normal(85,35,3)  # dark defect blob / crack / stain
    if not defect and rng.random()<0.35:
        y,x=rng.integers(12,52,2); img[max(0,y-2):y+3,max(0,x-2):x+3]=rng.normal(100,30,3)
    return img.clip(0,255).astype(np.uint8)

def features(img):
    a=img.astype(float); gray=a.mean(2)
    dark=(gray<90).mean(); very_dark=(gray<60).mean()
    gx=np.abs(np.diff(gray,axis=1)).mean(); gy=np.abs(np.diff(gray,axis=0)).mean()
    return [a[:,:,0].mean(),a[:,:,1].mean(),a[:,:,2].mean(),a.std(),gray.std(),
            dark,very_dark,gx,gy,gray.min(),np.percentile(gray,5),np.percentile(gray,95)]

def dataset(n=2000, seed=42):
    rng=np.random.default_rng(seed); X=[];y=[]
    for i in range(n):
        d=i%2; X.append(features(make_image(rng,d))); y.append(d)
    return np.array(X),np.array(y)

def train():
    X,y=dataset(); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    m=RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=-1).fit(Xtr,ytr)
    p=m.predict(Xte); prob=m.predict_proba(Xte)[:,1]
    metrics={"samples":len(y),"train":len(ytr),"test":len(yte),
      "accuracy":round(float(accuracy_score(yte,p)),4),
      "precision":round(float(precision_score(yte,p)),4),
      "recall":round(float(recall_score(yte,p)),4),
      "f1":round(float(f1_score(yte,p)),4),
      "roc_auc":round(float(roc_auc_score(yte,prob)),4),
      "confusion_matrix":confusion_matrix(yte,p).tolist()}
    return m,metrics

_model=None; _metrics=None
def get_model():
    global _model,_metrics
    if _model is None: _model,_metrics=train()
    return _model,_metrics

def inspect_array(img):
    m,_=get_model(); prob=float(m.predict_proba([features(img)])[0][1])
    return {"result":"DEFECT" if prob>=0.5 else "PASS","defect_probability":round(prob,4),
            "confidence":round(max(prob,1-prob),4),
            "action":"Reject item and alert quality team" if prob>=0.5 else "Item approved for packaging"}
