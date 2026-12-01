"""Лабораторная работа 3 — вариант 4. Python 3, запуск python main.py."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import csv,json,zipfile,xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor,plot_tree
from sklearn.ensemble import RandomForestRegressor,BaggingRegressor,GradientBoostingRegressor
from sklearn.model_selection import ParameterGrid
import torch
from torch import nn
SEED=42; torch.set_num_threads(1); np.random.seed(SEED)
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True); (OUT/'plots_5_1').mkdir(exist_ok=True)
F=list('abcde'); LABEL=['Train','Validation','Test']; plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
def load_data():
 ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
 with zipfile.ZipFile(ROOT/'data'/'Lab3_Dataset.xlsx') as z:
  rows=ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('s:sheetData/s:row',ns)
  s=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]; assert s[int(rows[0].find("s:c[@r='S1']/s:v",ns).text)]=='Вариант 4'
  data=[]
  for r in rows[2:]:
   c={x.attrib['r']:x.findtext('s:v',namespaces=ns) for x in r}; n=r.attrib['r']; data.append([float(c[x+n]) for x in 'STUVWX'])
 a=np.array(data); assert np.isfinite(a).all(); return a

def split(a,h):
 t=np.arange(len(a)-h); X=a[t,:5]; Y=np.stack([a[t+k,5] for k in range(1,h+1)],1)
 return X,Y,t,[t+h<700,(t+1>=700)&(t+h<850),t+1>=850]
def met(y,p):
 y=y.ravel(); p=p.ravel(); e=y-p; return [float(abs(e).mean()),float((e**2).mean()),float(np.corrcoef(y,p)[0,1]) if p.std()>1e-10 else None]
def save(fig,name):
 fig.tight_layout(); fig.savefig(OUT/name,dpi=125,bbox_inches='tight'); plt.close(fig)
def graph(name,mode,h,t,y,p,m):
 fig,axs=plt.subplots(2,1,figsize=(10,5),sharex=True)
 for i,mask in enumerate(m):
  for k in ([0] if h==1 else [0,h-1]):
   x=t[mask]+k+1; label=LABEL[i]+('' if h==1 else f' h={k+1}')
   axs[0].plot(x,y[mask,k],color=['#2369a1','#16836d','#854b9b'][i],lw=1,label=label+' факт'); axs[0].plot(x,p[mask,k],color=['#e48a22','#ca4b53','#84532b'][i],lw=1,ls='--' if k==0 else ':',label=label+' прогноз'); axs[1].plot(x,y[mask,k]-p[mask,k],lw=1,label=label)
 for ax in axs:
  for b in [700,850]: ax.axvline(b,color='gray',ls='--',lw=.8)
 axs[0].set(title=f'{name} | {mode} | {h} шаг(ов)',ylabel='y'); axs[1].set(xlabel='Индекс целевого наблюдения',ylabel='y − прогноз'); axs[1].axhline(0,color='gray',lw=.8)
 for ax in axs: ax.legend(ncol=3,fontsize=7)
 save(fig,f'plots_5_1/{name}_{mode}_{h}.png')
class Net(nn.Module):
 def __init__(self,kind,h,width,act,depth):
  super().__init__(); A={'identity':nn.Identity,'tanh':nn.Tanh,'leaky_relu':nn.LeakyReLU,'silu':nn.SiLU,'relu':nn.ReLU}[act]; self.kind=kind
  if kind=='Perceptron': self.net=nn.Sequential(nn.Linear(5,h),A())
  elif kind=='MLP':
   layers=[]; d=5
   for _ in range(depth): layers += [nn.Linear(d,width),A()]; d=width
   self.net=nn.Sequential(*layers,nn.Linear(d,h))
  else:
   self.entry=nn.Linear(5,width); self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(width,width),A(),nn.Linear(width,width)) for _ in range(depth)]); self.act=A(); self.head=nn.Linear(width,h); self.skip=nn.Linear(5,h)
 def forward(self,x):
  if self.kind!='ResNet': return self.net(x)
  z=self.act(self.entry(x))
  for b in self.blocks: z=z+.5*b(z)
  return self.head(z)+self.skip(x)
def neural(kind,h,X,Y,m):
 if kind=='Perceptron': configs=[(5,a,1,lr,l,o) for a in ['identity','tanh','leaky_relu'] for lr,l,o in [(.01,'MSE','Adam'),(.005,'MAE','AdamW')]]
 elif kind=='MLP': configs=[(32,'tanh',2,.003,'MSE','Adam'),(64,'silu',2,.003,'MSE','Adam'),(48,'leaky_relu',3,.002,'MAE','AdamW'),(32,'relu',1,.003,'MSE','Adam')]
 else: configs=[(32,'silu',2,.002,'MSE','Adam'),(48,'leaky_relu',3,.001,'MAE','AdamW'),(32,'tanh',3,.003,'MSE','Adam')]
 tx=torch.tensor(X,dtype=torch.float32); ty=torch.tensor(Y,dtype=torch.float32); tr,va,_=m; xt=tx[tr]; yt=ty[tr]; xv=tx[va]; yv=ty[va]; best=None; attempts=[]
 for w,a,d,lr,l,o in configs:
  torch.manual_seed(SEED); model=Net(kind,h,w,a,d); optim=(torch.optim.Adam if o=='Adam' else torch.optim.AdamW)(model.parameters(),lr=lr); loss=nn.MSELoss() if l=='MSE' else nn.L1Loss(); hist=[]; bs=float('inf'); state=None
  for epoch in range(1,181):
   model.train()
   for ix in torch.randperm(len(xt)).split(128):
    optim.zero_grad(); v=loss(model(xt[ix]),yt[ix]); v.backward(); optim.step()
   model.eval()
   with torch.no_grad():
    p=model(xt); q=model(xv); score=float((q-yv).abs().mean()); hist.append([epoch,float(loss(p,yt)),float(loss(q,yv)),float((p-yt).abs().mean()),score])
   if score<bs: bs=score; state={k:v.detach().clone() for k,v in model.state_dict().items()}; ep=epoch
  params=dict(width=w,activation=a,depth=d,lr=lr,loss=l,optimizer=o,epochs=ep,batch=128); attempts.append([params,bs])
  if best is None or bs<best[0]: model.load_state_dict(state); best=(bs,model,params,hist)
 _,model,params,hist=best
 with torch.no_grad(): p=model(tx).numpy()
 return p,params,hist,sum(x.numel() for x in model.parameters()),attempts

def main():
 a=load_data(); X,Y,t,m=split(a,1); tr,va,te=m; corr=np.corrcoef(np.c_[X[tr],Y[tr]].T); f=int(np.argmax(abs(corr[:5,5])))
 fig,ax=plt.subplots(figsize=(10,4)); ax.plot(a); ax.legend(F+['y'],ncol=6); ax.set(xlabel='Индекс t',ylabel='Значение',title='Вариант 4: исходные данные'); save(fig,'01_all_features_and_target.png')
 fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(6),F+['y(t+1)']); ax.set_yticks(range(6),F+['y(t+1)']);
 for i in range(6):
  for j in range(6): ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr[i,j])>.75 else 'black')
 fig.colorbar(im,ax=ax); ax.set_title('Корреляции Пирсона (train)'); save(fig,'02_correlation_matrix.png')
 print('Корреляции (train):\n',np.round(corr,4),flush=True)
 rows=[]; details={'shape':list(a.shape),'corr':corr.tolist(),'feature':F[f],'splits':{},'parameters':{},'tuning':{},'coefficients':{},'horizon_metrics':[],'min':a.min(0).tolist(),'max':a.max(0).tolist()}; pred={}; histories={}; approx={}
 specs={ 'KNN':(KNeighborsRegressor,dict(n_neighbors=[1,3,5,10,20],weights=['uniform','distance'],p=[1,2])), 'SVR':(SVR,dict(C=[1,10,100],epsilon=[.01,.1,.5],gamma=['scale',.01,.1],kernel=['rbf','linear'])), 'DecisionTree':(DecisionTreeRegressor,dict(max_depth=[3,5,8,None],min_samples_leaf=[1,3,8],random_state=[42])), 'RandomForest':(RandomForestRegressor,dict(n_estimators=[50,100],max_depth=[5,10,None],min_samples_leaf=[1,4],random_state=[42],n_jobs=[1])), 'Bagging':(BaggingRegressor,dict(n_estimators=[30,80],max_samples=[.7,1.],random_state=[42],n_jobs=[1])), 'GradientBoosting':(GradientBoostingRegressor,dict(n_estimators=[50,100,200],max_depth=[1,2,3],learning_rate=[.05,.1],random_state=[42])) }
 def record(name,mode,h,Y,P,t,m,params,n=None):
  key=f'{name}_{mode}_{h}'; rows.append([name,h,mode,*met(Y[m[2]],P[m[2]]),*met(Y[m[1]],P[m[1]]),n,json.dumps(params,ensure_ascii=False)]); details['parameters'][key]=params; pred[key]=(t,Y,P,m); graph(name,mode,h,t,Y,P,m)
  if h==7:
   for k in range(h): details['horizon_metrics'].append([name,mode,k+1,*met(Y[m[2],k],P[m[2],k])])
 for h in [1,7]:
  X,Y,t,m=split(a,h); tr,va,te=m; details['splits'][str(h)]=[int(x.sum()) for x in m]
  for mode in ['raw','scaled']:
   sx=StandardScaler().fit(X[tr]); sy=StandardScaler().fit(Y[tr]); xx=sx.transform(X) if mode=='scaled' else X; yy=sy.transform(Y) if mode=='scaled' else Y
   def inv(p):
    p=np.asarray(p).reshape(-1,h); return sy.inverse_transform(p) if mode=='scaled' else p
   if h==1:
    for name,cols in [('LinearPair',[f]),('LinearMultiple',list(range(5)))]:
     model=LinearRegression().fit(xx[tr][:,cols],yy[tr,0]); p=inv(model.predict(xx[:,cols])); record(name,mode,h,Y,p,t,m,{'features':[F[i] for i in cols]}); details['coefficients'][name+'_'+mode]={'intercept':float(model.intercept_),'coef':model.coef_.tolist()}; approx[name,mode]=p
    cand=[]
    for degree in [2,3]:
     poly=PolynomialFeatures(degree=degree); Z=poly.fit_transform(xx); fun=lambda z,*b: np.asarray(z).T@np.array(b); jac=lambda z,*b: np.asarray(z).T
     beta,_=curve_fit(fun,Z[tr].T,yy[tr,0],p0=np.zeros(Z.shape[1]),jac=jac,method='trf',max_nfev=500); p=inv(fun(Z.T,*beta)); cand.append((met(Y[va],p[va])[0],degree,p,beta,poly))
    _,degree,p,beta,poly=min(cand,key=lambda q:q[0]); record('Nonlinear',mode,h,Y,p,t,m,{'degree':degree,'terms':len(beta)}); details['coefficients']['Nonlinear_'+mode]={'terms':poly.get_feature_names_out(F).tolist(),'coef':beta.tolist()}; approx['Nonlinear',mode]=p; details['tuning']['Nonlinear_'+mode]=[[v[1],v[0]] for v in cand]
    for name,(cls,grid) in specs.items():
     best=None; attempts=[]
     for params in ParameterGrid(grid):
      if name=='SVR' and params['kernel']=='linear' and params['gamma']!='scale': continue
      model=cls(**params).fit(xx[tr],yy[tr,0]); score=met(Y[va],inv(model.predict(xx[va])))[0]; attempts.append([params,score]);
      if best is None or score<best[0]: best=score,model,params
     _,model,params=best; record(name,mode,h,Y,inv(model.predict(xx)),t,m,params); details['tuning'][name+'_'+mode]=attempts
     if mode=='scaled' and name=='DecisionTree':
      tree=model; fig,ax=plt.subplots(figsize=(13,5)); plot_tree(tree,max_depth=3,feature_names=F,filled=True,rounded=True,fontsize=7,ax=ax); ax.set_title(name+': дерево, первые 3 уровня'); save(fig,'04_decision_tree_dendrogram.png')
     print(name,mode,rows[-1][3:6],flush=True)
   for kind in ['Perceptron','MLP','ResNet']:
    p,params,hist,n,attempts=neural(kind,h,xx,yy,m); record(kind,mode,h,Y,inv(p),t,m,params,n); histories[kind,mode,h]=hist; details['tuning'][f'{kind}_{mode}_{h}']=attempts; print(kind,mode,h,rows[-1][3:6],flush=True)
 for h in [1,7]:
  for mode in ['scaled']:
   fig,axs=plt.subplots(1,2,figsize=(12,4.7))
   for i,kind in enumerate(['Perceptron','MLP','ResNet']):
    z=np.array(histories[kind,mode,h]); params=details['parameters'][f'{kind}_{mode}_{h}']
    for j,c in enumerate([(1,2),(3,4)]):
     ax=axs[j]; color=['#e48a22','#2369a1','#16836d'][i]; name=kind+(' ('+params['loss']+')' if j==0 else ''); ax.plot(z[:,0],z[:,c[0]],color=color,label=name+' Train'); ax.plot(z[:,0],z[:,c[1]],color=color,ls='--',label=name+' Val'); ax.set_yscale('log'); ax.set_title('Функция потерь' if j==0 else 'MAE'); ax.set_xlabel('Эпоха'); ax.legend(fontsize=7)
   save(fig, '05_nn_learning_curves_1step.png' if h==1 else '06_nn_learning_curves_7step.png')
 with open(OUT/'metrics.csv','w',encoding='utf-8-sig',newline='') as fobj:
  w=csv.writer(fobj); w.writerow(['Method','Horizon','Scaling','MAE test','MSE test','R test','MAE val','MSE val','R val','NN parameters','Hyperparameters']); w.writerows(rows)
 (OUT/'details.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
 with open(OUT/'predictions.csv','w',encoding='utf-8-sig',newline='') as fobj:
  w=csv.writer(fobj); w.writerow(['model','scaling','horizon','split','origin_t','step','target_t','actual','prediction','residual'])
  for k,(t,y,p,m) in pred.items():
   model,mode,h=k.split('_')
   for label,mask in zip(LABEL,m):
    for i in np.flatnonzero(mask):
     for j in range(int(h)): w.writerow([model,mode,h,label,int(t[i]),j+1,int(t[i]+j+1),y[i,j],p[i,j],y[i,j]-p[i,j]])
 from visualization import render_summary
 render_summary(OUT)
 try:
  from export_xlsx import export
  export(OUT)
 except ImportError: print('Для экспорта Excel установите зависимости из requirements.txt и запустите export_xlsx.py')
 print('\nИтоговые метрики на test:')
 for r in rows: print(r[0],r[1],r[2],*[round(v,4) if v is not None else '—' for v in r[3:6]])
 print('DONE',flush=True)
if __name__=='__main__': main()
