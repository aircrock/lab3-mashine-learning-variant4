"""Экспорт рассчитанных метрик и параметров в Excel."""
from pathlib import Path
import csv,json

def export(out):
 import xlsxwriter
 out=Path(out); raw=list(csv.reader(open(out/'metrics.csv',encoding='utf-8-sig'))); d=json.loads((out/'details.json').read_text(encoding='utf-8')); wb=xlsxwriter.Workbook(str(out/'results_Comparison.xlsx'))
 headfmt=wb.add_format({'bold':True,'bg_color':'#244668','font_color':'#FFFFFF','text_wrap':True,'valign':'vcenter'}); numfmt=wb.add_format({'num_format':'0.0000'})
 def sheet(name,head,rows,widths,nums=None):
  s=wb.add_worksheet(name); s.write_row(0,0,head,headfmt); s.set_row(0,30)
  for i,w in enumerate(widths): s.set_column(i,i,w)
  for i,r in enumerate(rows,1):
   for j,v in enumerate(r):
    if v is not None: s.write(i,j,v,numfmt if nums and j in nums else None)
  s.freeze_panes(1,0); s.autofilter(0,0,len(rows),len(head)-1); return s
 def num(s): return float(s) if s else None
 rows=[[r[0],int(r[1]),r[2],*[num(x) for x in r[3:9]],int(r[9]) if r[9] else None,r[10]] for r in raw[1:]]
 sheet('Все эксперименты',['Метод','Горизонт','Масштаб','MAE test','MSE test','R test','MAE val','MSE val','R val','Параметры NN','Гиперпараметры'],rows,[23,12,13,14,14,12,14,14,12,15,65],list(range(3,9)))
 for h in [1,7]:
  names=list(dict.fromkeys(r[0] for r in rows if r[1]==h)); comp=[]
  for name in names:
   r=next(r for r in rows if r[:3]==[name,h,'raw']); s=next(r for r in rows if r[:3]==[name,h,'scaled']); comp.append([name,*r[3:6],*s[3:6],r[9],s[9]])
  sheet(f'Сравнение {h} шаг',['Метод','MAE raw','MSE raw','R raw','MAE scaled','MSE scaled','R scaled','NN raw','NN scaled'],comp,[24,14,14,12,14,14,12,13,13],list(range(1,7)))
 sheet('Горизонты 1–7',['Метод','Масштаб','Шаг','MAE test','MSE test','R test'],d['horizon_metrics'],[22,14,12,15,15,12],[3,4,5])
 sheet('Корреляции',['Признак','a','b','c','d','e','y(t+1)'],[[x,*r] for x,r in zip(['a','b','c','d','e','y(t+1)'],d['corr'])],[18]+[13]*6,list(range(1,7)))
 sheet('Методика',['Параметр','Значение'],[['Источник','Lab3_Dataset.xlsx, вариант 4, S:X'],['Пример','https://github.com/Absult56/ML_lab3'],['Разбиение','Хронологически 70/15/15, без пересечения целевых окон'],['1 шаг (train/val/test)',str(d['splits']['1'])],['7 шагов (train/val/test)',str(d['splits']['7'])],['raw','Обучение в исходных единицах'],['scaled','StandardScaler только train, обратное преобразование y'],['R','Корреляция Пирсона; пусто, если прогноз постоянен'],['7 шагов','Метрики по всем 7 выходам совместно; отдельно на листе Горизонты'],['Подбор','Минимум MAE validation; для scaled NN — MAE в стандартизированных единицах'],['SEED','42']],[31,105])
 wb.close()
if __name__=='__main__': export(Path(__file__).resolve().parent/'results')
