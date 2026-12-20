"""Draw the published comparison directly from saved, unmodified results.
Requires reportlab; no search or experimental data are rerun here.
"""
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'
pdfmetrics.registerFont(TTFont('Serif', FONT))
rows = json.loads((ROOT / 'results/extended/summary.json').read_text())
levels = [.005, .015, .03, .05]
series = [('shortest', 'Кратчайший', (0,0,0), []),
          ('weighted', 'Вес риска', (.1,.3,.75), [4,3]),
          ('weighted_tuned', 'Вес риска после настройки', (.1,.3,.75), []),
          ('chance', 'Ограничение риска пути', (.75,.15,.1), [5,2,1,2]),
          ('cvar_tuned', 'Локальный риск после настройки', (.1,.45,.2), [])]
(ROOT/'figures').mkdir(exist_ok=True)
c=canvas.Canvas(str(ROOT/'figures/success.pdf'),pagesize=(290,260),invariant=1)
c.setTitle('Успешность на 90 отложенных картах')
c.setFont('Serif',8)
left,bottom,w,h=32,100,242,140
for v in range(0,101,20):
 y=bottom+h*v/100
 c.setStrokeColorRGB(.85,.85,.85);c.setLineWidth(.3);c.line(left,y,left+w,y)
 c.setFillColorRGB(0,0,0);c.drawRightString(left-5,y-3,str(v))
c.setStrokeColorRGB(0,0,0);c.line(left,bottom,left+w,bottom);c.line(left,bottom,left,bottom+h)
c.drawString(5,248,'S, %');c.drawRightString(285,79,'σₙ, м')
for v in levels:
 x=left+w*v/.05;c.line(x,bottom,x,bottom-3);c.drawCentredString(x,bottom-13,str(v).replace('.',','))
for j,(method,label,color,dash) in enumerate(series):
 pts=[(left+w*v/.05,bottom+h*next(r['success'] for r in rows if r['sigma']==v and r['method']==method)) for v in levels]
 c.setStrokeColorRGB(*color);c.setLineWidth(1.2);c.setDash(dash)
 p=c.beginPath();p.moveTo(*pts[0])
 for pt in pts[1:]:p.lineTo(*pt)
 c.drawPath(p)
 c.setDash([]);c.setFillColorRGB(*color)
 for x,y in pts:c.circle(x,y,1.8,stroke=0,fill=1)
 yy=66-j*12;c.setDash(dash);c.line(16,yy,37,yy);c.setDash([])
 c.setFillColorRGB(0,0,0);c.drawString(43,yy-3,label)
c.save()
