#!/usr/bin/env python3
"""Validate smelt-ml GeoXGBoost vs Grekousis geoxgboost at alpha_geo=1 AND 0.5.
Trains once (alpha_wt=1, spatial_weights=False, required), then predicts the
test set at fixed alpha_wt=1.0 (pure local) and fixed alpha_wt=0.5 (blend),
so both configs come from one training run. Same split/params as
validate_geoxgboost.py."""
import numpy as np, pandas as pd, time, json, os
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from geoxgboost import gxgb, predict_gxgb

HERE=os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(HERE,"..","..","data","king_county_1k.csv"))
target_col="log_price"; coord_cols=["lat","long"]
feat=[c for c in df.columns if c not in [target_col]+coord_cols]
X,y,coords=df[feat],df[target_col],df[coord_cols]
idx=np.arange(len(df)); tr,te=train_test_split(idx,test_size=0.2,random_state=42)
Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]
ctr,cte=coords.iloc[tr],coords.iloc[te]
BW,NE,MD,LR,LAM,SEED=30,100,6,0.3,1.0,42
gp=dict(n_estimators=NE,max_depth=MD,learning_rate=LR,reg_lambda=LAM,reg_alpha=0,random_state=SEED,n_jobs=1,verbosity=0)

print("Training gxgb (alpha_wt=1, spatial_weights=False)...",flush=True)
t0=time.time()
res=gxgb(X=Xtr.reset_index(drop=True),y=ytr.reset_index(drop=True),
    Coords=ctr.reset_index(drop=True),params=gp,bw=BW,Kernel="Adaptive",
    alpha_wt_type="varying",alpha_wt=1,test_size=0.2,seed=SEED,n_splits=5,path_save=False)
train_time=time.time()-t0
print(f"train_time={train_time:.1f}s",flush=True)

def predict_at(alpha):
    tr_=predict_gxgb(DataPredict=Xte.reset_index(drop=True),
        CoordsPredict=cte.reset_index(drop=True),Coords=ctr.reset_index(drop=True),
        Output_GXGB_LocalModel=res,alpha_wt=alpha,alpha_wt_type="fixed",path_save=False)
    if isinstance(tr_,pd.DataFrame): p=tr_.iloc[:,-1].values
    elif isinstance(tr_,dict): p=(tr_["Prediction"].iloc[:,-1].values if "Prediction" in tr_ else np.array(list(tr_.values())[0]))
    else: p=np.array(tr_)
    p=np.asarray(p,dtype=float).ravel()
    return p, float(np.sqrt(mean_squared_error(yte,p))), float(r2_score(yte,p))

out={"train_time_s":round(train_time,2),"bandwidth":BW,"n_estimators":NE,"seed":SEED}
for a,tag in [(1.0,"a1"),(0.5,"a05")]:
    p,rm,r2=predict_at(a)
    np.savetxt(os.path.join(HERE,f"geoxgb_test_preds_{tag}.csv"),p,fmt="%.6f")
    out[tag]={"alpha_geo":a,"rmse":round(rm,4),"r2":round(r2,4)}
    print(f"alpha_geo={a}: RMSE={rm:.4f} R2={r2:.4f}",flush=True)

json.dump(out,open(os.path.join(HERE,"geoxgb_validation_blend.json"),"w"),indent=2)
print("DONE",json.dumps(out),flush=True)
