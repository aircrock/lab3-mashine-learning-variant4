"""Сводные рисунки 07–09 для отчёта, на основе сохранённых прогнозов."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
MODELS=['LinearPair','LinearMultiple','Nonlinear','KNN','SVR','DecisionTree','RandomForest','Bagging','GradientBoosting','Perceptron','MLP','ResNet']
LABELS=['Парная регрессия','Множественная регрессия','Нелинейная регрессия','KNN','SVR','Decision Tree','Random Forest','Bagging','Gradient Boosting','Персептрон','MLP','ResNet-MLP']
SPLITS=['Train','Validation','Test']; C=['#2369a1','#16836d','#854b9b']; P=['#e48a22','#ca4b53','#84532b']
def render_summary(out):
 out=Path(out)
 with (out/'predictions.csv').open(encoding='utf-8-sig') as f: rows=[r for r in csv.DictReader(f) if r['scaling']=='scaled']
 # П. 5.2: парная модель в координатах признака e, многомерные — вдоль временной траектории входов.
 from main import load_data
 a=load_data(); fig,axs=plt.subplots(1,3,figsize=(12,4.6))
 for ax,m,title in zip(axs,['LinearPair','LinearMultiple','Nonlinear'],LABELS[:3]):
  q=sorted([r for r in rows if r['model']==m and r['horizon']=='1'],key=lambda r:int(r['target_t']))
  def coord(r):return a[int(r['origin_t']),4] if m=='LinearPair' else int(r['target_t'])
  ax.scatter([coord(r) for r in q],[float(r['actual']) for r in q],s=7,color=C[0],label='Исходные данные',alpha=.6)
  for split,ls,c,label in [('Train','-','#16836d','Аппроксимация (Train)'),('Validation','--','#e48a22','Прогноз (Val/Test)'),('Test','--','#e48a22',None)]:
   z=sorted([r for r in q if r['split']==split],key=coord)
   ax.plot([coord(r) for r in z],[float(r['prediction']) for r in z],color=c,ls=ls,lw=1.6,label=label)
  ax.set(xlabel='Признак e' if m=='LinearPair' else 'Индекс наблюдения',ylabel='y(t+1)',title=title); ax.legend(fontsize=7);ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(out/'03_regression_approx_curves.png',dpi=180);plt.close(fig)
 for residual,name in [(False,'07_template_predictions_all_methods.png'),(True,'08_template_residuals_all_methods.png')]:
  fig,axs=plt.subplots(4,3,figsize=(12,11),sharex=True)
  for ax,m,title in zip(axs.flat,MODELS,LABELS):
   q=[r for r in rows if r['model']==m and r['horizon']=='1']
   for k,s in enumerate(SPLITS):
    z=[r for r in q if r['split']==s]; x=[int(r['target_t']) for r in z]
    if residual: ax.plot(x,[float(r['residual']) for r in z],color=P[k],lw=.95)
    else:
     ax.plot(x,[float(r['actual']) for r in z],color=C[k],lw=1.15); ax.plot(x,[float(r['prediction']) for r in z],color=P[k],ls='--',lw=1.15)
   for b in [700,850]:ax.axvline(b,ls='--',color='gray',lw=.8)
   if residual:ax.axhline(0,color='gray',lw=.7)
   ax.set_title(title,fontsize=11); ax.tick_params(labelsize=8);ax.grid(alpha=.2);ax.set_xlim(0,1000)
   for x,s in [(350,'Train'),(775,'Val'),(925,'Test')]:ax.text(x,.98,s,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8)
  handles=[]
  for k,s in enumerate(SPLITS):
   if not residual:handles.append(Line2D([0],[0],color=C[k],label=s+' факт'))
   handles.append(Line2D([0],[0],color=P[k],ls='-' if residual else '--',label=s+(' ошибка' if residual else ' прогноз')))
  fig.legend(handles=handles,loc='upper center',ncol=3,fontsize=10,bbox_to_anchor=(.5,.985)); fig.suptitle('Остатки y − ŷ' if residual else 'Реальные и прогнозные значения — вариант 4',fontsize=14,y=1.0);fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out/name,dpi=180,bbox_inches='tight');plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5.2)); q=[r for r in rows if r['horizon']=='7' and r['split']=='Test']; origins=sorted({int(r['origin_t']) for r in q});
 for j,idx in enumerate([15,65,115]):
  t=origins[idx]; color=C[j]
  for model,ls,mk in [('MLP','--','s'),('ResNet',':','^')]:
   z=sorted([r for r in q if int(r['origin_t'])==t and r['model']==model],key=lambda r:int(r['step']))
   if model=='MLP':ax.plot(range(1,8),[float(r['actual']) for r in z],color=color,lw=2,marker='o',label=f'Факт (test #{idx})')
   ax.plot(range(1,8),[float(r['prediction']) for r in z],color=color,ls=ls,marker=mk,label=f'{model} (test #{idx})')
 ax.set(title='Прогноз на 7 шагов вперёд — тестовая выборка',xlabel='Горизонт прогноза',ylabel='y(t+k)',xticks=range(1,8));ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=3);fig.tight_layout();fig.savefig(out/'09_multistep_7steps_forecast.png',dpi=180);plt.close(fig)
if __name__=='__main__':render_summary(Path(__file__).resolve().parent/'results')
