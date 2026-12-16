import json, time, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

KLASE=["NORMALNO","ZEMLJOSPOJ","KRATAK_SPOJ","PREKID"]
OSNOVNE=["Va","Vb","Vc","Ia","Ib","Ic","f","P","Q"]
IZVEDENE=["V_neravnoteza_%","I_neravnoteza_%","cos_phi"]
FEATURES=OSNOVNE+IZVEDENE
PRAVILA={
 "NORMALNO":dict(Va=(220,3),Vb=(220,3),Vc=(220,3),Ia=(10,1),Ib=(10,1),Ic=(10,1),f=(50.0,0.05),P=(6600,200),Q=(1500,100)),
 "ZEMLJOSPOJ":dict(Va=(80,10),Vb=(235,5),Vc=(235,5),Ia=(45,8),Ib=(10,1),Ic=(10,1),f=(49.8,0.1),P=(5200,300),Q=(2800,200)),
 "KRATAK_SPOJ":dict(Va=(110,15),Vb=(110,15),Vc=(220,3),Ia=(150,20),Ib=(150,20),Ic=(10,1),f=(49.5,0.2),P=(3000,500),Q=(5000,400)),
 "PREKID":dict(Va=(220,3),Vb=(220,3),Vc=(240,5),Ia=(0.5,0.2),Ib=(10,1),Ic=(10,1),f=(50.0,0.05),P=(4200,200),Q=(1500,100))}
UC=[0.55,0.20,0.15,0.10]
def dodaj(t):
    t=t.copy();V=t[["Va","Vb","Vc"]];I=t[["Ia","Ib","Ic"]]
    t["V_neravnoteza_%"]=V.std(axis=1,ddof=0)/(V.mean(axis=1)+1e-9)*100
    t["I_neravnoteza_%"]=I.std(axis=1,ddof=0)/(I.mean(axis=1)+1e-9)*100
    t["cos_phi"]=t["P"]/np.sqrt(t["P"]**2+t["Q"]**2+1e-9);return t
def gen(n=1200,sf=1.0,seed=None):
    rng=np.random.default_rng(seed);r=[]
    for _ in range(n):
        s=rng.choice(KLASE,p=UC)
        d={k:rng.normal(m,sd*sf) for k,(m,sd) in PRAVILA[s].items()};d["stanje"]=s;r.append(d)
    t=pd.DataFrame(r);t[["Ia","Ib","Ic"]]=t[["Ia","Ib","Ic"]].abs();return dodaj(t)
RF=lambda n,**k:RandomForestClassifier(n_estimators=n,max_depth=12,class_weight="balanced",random_state=42,n_jobs=2,**k)
SVM=lambda:make_pipeline(StandardScaler(),SVC(class_weight="balanced"))
import os; os.makedirs("slike_eksperimenti", exist_ok=True)
R={}
df=gen(1200,5,7);X=df[FEATURES];y=df["stanje"]

# E1 ponovljena CV
rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=1)
mods={"RF 1 stablo":RF(1),"RF 10 stabala":RF(10),"RF 200 stabala":RF(200),"SVM":SVM()}
R["E1"]={}
for k,m in mods.items():
    s=cross_val_score(m,X,y,cv=rskf)*100
    R["E1"][k]=[float(s.mean()),float(s.std()),float(s.min()),float(s.max())]
    print("E1",k,R["E1"][k],flush=True)
fig,ax=plt.subplots(figsize=(8,4.2))
ks=list(R["E1"]);mu=[R["E1"][k][0] for k in ks];sd=[R["E1"][k][1] for k in ks]
ax.bar(ks,mu,yerr=sd,capsize=6,color=["#AEC6CF","#7FB3D5","#2E75B6","#e67e22"])
for i,(a,b) in enumerate(zip(mu,sd)):ax.text(i,a+b+0.4,f"{a:.1f}%",ha="center",fontweight="bold")
ax.set_ylim(min(mu)-6,101);ax.set_ylabel("tačnost [%]");ax.set_title("Ponovljena unakrsna validacija (5x5), srednja vrednost ± std",fontweight="bold",fontsize=10)
plt.tight_layout();plt.savefig("slike_eksperimenti/fig_e1.png",dpi=200);plt.close()

# E2 sum
fs=[1,2,3,4,5,6,8,10];R["E2"]={"f":fs,"RF":[],"SVM":[],"RF1":[]}
skf=StratifiedKFold(5,shuffle=True,random_state=1)
for f in fs:
    d=gen(1200,f,7);Xf=d[FEATURES];yf=d["stanje"]
    R["E2"]["RF"].append(float(cross_val_score(RF(200),Xf,yf,cv=skf).mean()*100))
    R["E2"]["SVM"].append(float(cross_val_score(SVM(),Xf,yf,cv=skf).mean()*100))
    R["E2"]["RF1"].append(float(cross_val_score(RF(1),Xf,yf,cv=skf).mean()*100))
    print("E2",f,R["E2"]["RF"][-1],R["E2"]["SVM"][-1],R["E2"]["RF1"][-1],flush=True)
fig,ax=plt.subplots(figsize=(8,4.2))
ax.plot(fs,R["E2"]["RF"],"o-",label="RF 200 stabala",color="#2E75B6",lw=2.5)
ax.plot(fs,R["E2"]["SVM"],"s-",label="SVM",color="#e67e22",lw=2.5)
ax.plot(fs,R["E2"]["RF1"],"^-",label="RF 1 stablo",color="#7f8c8d",lw=2.5)
ax.set_xlabel("faktor šuma");ax.set_ylabel("tačnost (5-fold CV) [%]");ax.grid(alpha=.3);ax.legend()
ax.set_title("Tačnost u zavisnosti od nivoa šuma",fontweight="bold")
plt.tight_layout();plt.savefig("slike_eksperimenti/fig_e2.png",dpi=200);plt.close()

# E3 broj stabala
ns=[1,2,5,10,20,50,100,200,500];R["E3"]={"n":ns,"acc":[],"t":[]}
for n in ns:
    s=cross_val_score(RF(n),X,y,cv=skf)*100
    t0=time.time();RF(n).fit(X,y);t=time.time()-t0
    R["E3"]["acc"].append(float(s.mean()));R["E3"]["t"].append(float(t));print("E3",n,s.mean(),t,flush=True)
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].plot(ns,R["E3"]["acc"],"o-",color="#2E75B6",lw=2.5);ax[0].set_xscale("log");ax[0].grid(alpha=.3)
ax[0].set_xlabel("broj stabala");ax[0].set_ylabel("tačnost (5-fold CV) [%]");ax[0].set_title("Tačnost naspram broja stabala",fontweight="bold")
ax[1].plot(ns,R["E3"]["t"],"s-",color="#e67e22",lw=2.5);ax[1].set_xscale("log");ax[1].grid(alpha=.3)
ax[1].set_xlabel("broj stabala");ax[1].set_ylabel("vreme učenja [s]");ax[1].set_title("Vreme učenja naspram broja stabala",fontweight="bold")
plt.tight_layout();plt.savefig("slike_eksperimenti/fig_e3.png",dpi=200);plt.close()

# E4 dubina
ds=[1,2,3,5,8,12,None];R["E4"]={"d":[str(d) for d in ds],"acc":[]}
for d in ds:
    m=RandomForestClassifier(n_estimators=200,max_depth=d,class_weight="balanced",random_state=42,n_jobs=2)
    R["E4"]["acc"].append(float(cross_val_score(m,X,y,cv=skf).mean()*100));print("E4",d,R["E4"]["acc"][-1],flush=True)
fig,ax=plt.subplots(figsize=(8,4.2))
ax.bar([("bez ogr." if d is None else str(d)) for d in ds],R["E4"]["acc"],color="#2E75B6")
for i,a in enumerate(R["E4"]["acc"]):ax.text(i,a+.3,f"{a:.1f}",ha="center",fontweight="bold")
ax.set_ylim(min(R["E4"]["acc"])-5,101);ax.set_xlabel("najveća dubina stabla");ax.set_ylabel("tačnost (5-fold CV) [%]")
ax.set_title("Uticaj dubine stabala (zašumljeni podaci)",fontweight="bold")
plt.tight_layout();plt.savefig("slike_eksperimenti/fig_e4.png",dpi=200);plt.close()

# E5 kriva učenja (5 različitih skupova, fiksni test od 400 iz drugog seed-a)
sizes=[40,80,160,320,640,1200];R["E5"]={"n":sizes,"RF":[],"SVM":[]}
te=gen(400,5,999);Xte=te[FEATURES];yte=te["stanje"]
for n in sizes:
    a=[];b=[]
    for sd in range(5):
        tr=gen(n,5,100+sd)
        a.append(accuracy_score(yte,RF(200).fit(tr[FEATURES],tr["stanje"]).predict(Xte)))
        b.append(accuracy_score(yte,SVM().fit(tr[FEATURES],tr["stanje"]).predict(Xte)))
    R["E5"]["RF"].append(float(np.mean(a)*100));R["E5"]["SVM"].append(float(np.mean(b)*100));print("E5",n,R["E5"]["RF"][-1],R["E5"]["SVM"][-1],flush=True)
fig,ax=plt.subplots(figsize=(8,4.2))
ax.plot(sizes,R["E5"]["RF"],"o-",label="RF 200 stabala",color="#2E75B6",lw=2.5)
ax.plot(sizes,R["E5"]["SVM"],"s-",label="SVM",color="#e67e22",lw=2.5)
ax.set_xscale("log");ax.grid(alpha=.3);ax.legend();ax.set_xlabel("broj trening merenja");ax.set_ylabel("tačnost na novom test skupu [%]")
ax.set_title("Kriva učenja (zašumljeni podaci, prosek 5 skupova)",fontweight="bold")
plt.tight_layout();plt.savefig("slike_eksperimenti/fig_e5.png",dpi=200);plt.close()

# E6 matrica konfuzije i važnost na šumnim
Xtr,Xt,ytr,yt=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
m=RF(200).fit(Xtr,ytr);p=m.predict(Xt)
cm=confusion_matrix(yt,p,labels=KLASE);R["E6"]={"cm":cm.tolist(),"acc":float(accuracy_score(yt,p)*100),
 "rep":classification_report(yt,p,output_dict=True,digits=3),
 "imp":dict(zip(FEATURES,[float(v) for v in m.feature_importances_]))}
print("E6",R["E6"]["acc"],cm,flush=True)
from sklearn.metrics import ConfusionMatrixDisplay
fig,ax=plt.subplots(1,2,figsize=(14,5.2))
ConfusionMatrixDisplay.from_predictions(yt,p,labels=KLASE,ax=ax[0],cmap="Blues",colorbar=False,xticks_rotation=20)
ax[0].set_title("Matrica konfuzije, zašumljeni podaci",fontweight="bold");ax[0].set_xlabel("Model je rekao");ax[0].set_ylabel("Stvarno stanje")
v=pd.Series(R["E6"]["imp"]).sort_values()
ax[1].barh(v.index,v.values,color=["#2E75B6" if i>=len(v)-3 else "#AEC6CF" for i in range(len(v))])
ax[1].set_title("Važnost karakteristika, zašumljeni podaci",fontweight="bold");ax[1].set_xlabel("važnost")
plt.tight_layout();plt.savefig("slike_eksperimenti/fig_e6.png",dpi=200);plt.close()
json.dump(R,open("rezultati_eksperimenata.json","w"),indent=1,ensure_ascii=False)
print("DONE")
