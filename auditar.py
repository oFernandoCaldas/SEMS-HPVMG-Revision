"""python auditar.py TRAINING_REPO EXTERNAL_REPO OUTPUT_DIR
Uses archived solar zenith. Does not modify original files. Load only trusted joblib files.
"""
import sys,json,hashlib,platform,warnings
from pathlib import Path
import pandas as pd,numpy as np,joblib,sklearn,xgboost,scipy
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
P,E,O=map(lambda x:Path(x).resolve(),sys.argv[1:]); O.mkdir(exist_ok=True,parents=True)
c=json.loads((P/'config.json').read_text());R=P/'resultados'/c['run_id'];schema=json.loads((R/'schema_modelos_finais_v3.json').read_text());sys.path.insert(0,str(P)); F=c['features']
def read(p):
 d=pd.read_csv(p);d.index=pd.to_datetime(d.pop('timestamp'),utc=True).dt.tz_convert(c['timezone']);return d
A=read(R/'auditoria_horaria.csv'); B=read(E/'resultados_v3/previsoes_horarias_v3.csv'); M=read(P/'dados/open_meteo_convertido.csv')
base=B.meteo_valida_V3&B.solar_V3&B.geracao_positiva&B.persistencia_positiva&B.baseline_disponivel
old=base&B.GHI.ne(0);new=base&B.GHI_V3.gt(0);assert old.equals(B.elegivel_V3)
assert not (P/'dados/qualidade_geracao.csv').exists();assert A.status.dropna().isin(['zero_virtual_ghi_original_zero','']).all()
T=A.y.gt(0)&A.meteo_valida&A.zenite.le(90)&A.GHI.gt(0)
prev=M.GHI.reindex(A.index-pd.Timedelta(hours=23)).to_numpy();Q=T&A.persistencia.gt(0)&(prev>0)&A.baseline_disponivel_21h
rows=[]
for label,d,x,y,col in [('training',A,A.E,T,'y'),('main_paired',A,A.M,Q,'y'),('external_paired',B,old,new,'SystemProduction')]:
 add=y&~x;rem=x&~y;rows.append(dict(population=label,original=int(x.sum()),aligned=int(y.sum()),added=int(add.sum()),removed=int(rem.sum()),energy_added_kWh=d.loc[add,col].sum(),energy_removed_kWh=d.loc[rem,col].sum(),original_energy_kWh=d.loc[x,col].sum()));d.loc[add|rem].assign(original_eligible=x,aligned_eligible=y).to_csv(O/f'changed_{label}.csv')
pd.DataFrame(rows).to_csv(O/'eligibility.csv',index=False);print(pd.DataFrame(rows),flush=True)
z=B[B.ghi_zero_virtual];night=z[z.zenite_V3>90];day=z[z.zenite_V3<=90];res=dict(total=len(z),night=len(night),day=len(day),min_kWh=night.SystemProduction.min(),max_kWh=night.SystemProduction.max(),mean_kWh=night.SystemProduction.mean(),median_kWh=night.SystemProduction.median(),night_PV_zero=int(night.PV_kWh.eq(0).sum()),all_PV_zero=int(z.PV_kWh.eq(0).sum()),day_aligned_positive=int(day.GHI_V3.gt(0).sum()));(O/'residual.json').write_text(json.dumps(res,indent=2));z.to_csv(O/'residual_records.csv');print(res,flush=True)
X=B[['GHI_V3','AirTemperature','WindSpeed']].rename(columns={'GHI_V3':'GHI'})[F];scores=[];predictions=B.loc[old|new,['SystemProduction','persistencia','GHI','GHI_V3']].copy();predictions['original_eligible']=old;predictions['aligned_eligible']=new

def record(name,variant,pred):
 for label,mask in [('original',old),('aligned',new),('added_only',new&~old)]:
  y,p,b=map(np.asarray,[B.loc[mask,'SystemProduction'],pred.loc[mask],B.loc[mask,'persistencia']]);rm=np.sqrt(np.mean((p-y)**2));rb=np.sqrt(np.mean((b-y)**2));scores.append(dict(model=name,variant=variant,population=label,n=len(y),mean_kWh=y.mean(),RMSE_kWh=rm,MAE_kWh=np.mean(abs(p-y)),nRMSE_pct=100*rm/y.mean(),skill_pct=100*(1-rm/rb),bias_pct=100*(p.sum()/y.sum()-1),observed_kWh=y.sum(),predicted_kWh=p.sum()))
record('Persistence','baseline',B.persistencia);loaded={};checks=[]
for name in ['KRR','MLP','SVR','XGBoost']:
 f=E/'modelos_v3'/f'{name}.joblib';h=schema['models'][name]['sha256'];assert hashlib.sha256(f.read_bytes()).hexdigest()==h;assert hashlib.sha256((P/schema['models'][name]['file']).read_bytes()).hexdigest()==h
 model=joblib.load(f);loaded[name]=model;pred=pd.Series(model.predict(X.loc[old|new]),index=X.index[old|new]);delta=float(abs(pred.loc[old]-B.loc[old,name+'_V3']).max());checks.append(dict(model=name,max_abs_difference_kWh=delta));assert delta<1e-5;predictions[name+'_V3']=pred;record(name,'V3_frozen',pred)
pd.DataFrame(checks).to_csv(O/'reproduction.csv',index=False)
# Same expanding chronological folds as final V3 search; only estimator count varied.
day=pd.to_datetime(A.dia,utc=True);days=pd.DatetimeIndex(day.unique()).sort_values();chunks=np.array_split(np.arange(len(days)),4);rows=[]
for n in [1,5,10,20,30,40,50,60,100]:
 for k in range(1,4):
  tr=A.loc[day.isin(days[np.concatenate(chunks[:k])])];va=A.loc[day.isin(days[chunks[k]])];model=clone(loaded['XGBoost']).set_params(regressor__regressor__modelo__n_estimators=n)
  with threadpool_limits(limits=1):model.fit(tr.loc[tr.E,F],tr.loc[tr.E,'y']);p=model.predict(va.loc[va.M,F])
  rows.append(dict(n_estimators=n,fold=k,n_train=int(tr.E.sum()),n_validation=int(va.M.sum()),RMSE_kWh=np.sqrt(np.mean((p-va.loc[va.M,'y'])**2))))
bound=pd.DataFrame(rows);bound.to_csv(O/'xgb_boundary_folds.csv',index=False);bound.groupby('n_estimators').RMSE_kWh.mean().rename('mean_fold_RMSE_kWh').to_csv(O/'xgb_boundary_summary.csv');print(bound.groupby('n_estimators').RMSE_kWh.mean(),flush=True)
# Fixed-parameter refits on each training mask: supplementary, not a new primary evaluation.
refits=[]
for name,original in loaded.items():
 for label,mask in [('original_refit',A.E),('aligned_refit',T)]:
  for cap in (c['mlp_orcamentos_iteracoes'] if name=='MLP' else [None]):
   model=clone(original)
   if cap is not None:model.set_params(regressor__regressor__modelo__max_iter=cap)
   with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always');model.fit(A.loc[mask,F],A.loc[mask,'y'])
   conv=any(issubclass(w.category,ConvergenceWarning) for w in ws);refits.append(dict(model=name,variant=label,n_train=int(mask.sum()),max_iter=cap,convergence_warning=conv,warnings='; '.join(str(w.message) for w in ws)))
   if not conv:break
  if conv:continue
  pred=pd.Series(model.predict(X.loc[old|new]),index=X.index[old|new]);predictions[name+'_'+label]=pred;record(name,label,pred)
pd.DataFrame(refits).to_csv(O/'refit_diagnostics.csv',index=False);pd.DataFrame(scores).to_csv(O/'external_sensitivity.csv',index=False);predictions.to_csv(O/'external_predictions.csv');print(pd.DataFrame(scores).to_string(index=False),flush=True)
for name in ['MLP','XGBoost']:
 b=pd.read_csv(R/'FINAL'/name/'busca.csv');pars=b.parametros.map(json.loads);b['architecture_or_depth']=pars.map(lambda x:str(x['hidden_layer_sizes']) if name=='MLP' else str(x['max_depth']));b['n_estimators']=pars.map(lambda x:x.get('n_estimators'));b.to_csv(O/f'{name}_search_archive.csv',index=False)
rows=[]
for label,file in [('LOMO',R/'metricas_lomo_agrupadas.csv'),('chronological',R/'metricas_cronologicas.csv'),('external',E/'resultados_v3/metricas_gerais_v3.csv')]:
 for _,r in pd.read_csv(file).iterrows():
  mean=r.get('energia_medida_recorte_kWh',r.get('real_kWh'))/r.n;rows.append(dict(protocol=label,model=r.modelo,n=int(r.n),mean_kWh=mean,RMSE_kWh=r.RMSE_kWh,nRMSE_pct=100*r.RMSE_kWh/mean))
pd.DataFrame(rows).to_csv(O/'nrmse.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
(O/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,scipy=scipy.__version__,joblib=joblib.__version__,source_sha256={str(f.relative_to(P if f.is_relative_to(P) else E)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [R/'auditoria_horaria.csv',E/'resultados_v3/previsoes_horarias_v3.csv',P/'dados/open_meteo_convertido.csv',P/'config.json',R/'schema_modelos_finais_v3.json']}),indent=2))
