import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from PIL import Image, ImageTk
import argparse
import random

base=Path(__file__).resolve().parents[1]/'data'
parser=argparse.ArgumentParser()
parser.add_argument('--images',default=str(base))
args=parser.parse_args()
files=sorted(p for p in Path(args.images).rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png') and p.parent.name=='images' and p.parent.parent.name in ('train','val'))
new_files=[p for p in files if p.name.startswith('tnf_')]
old_files=[p for p in files if not p.name.startswith('tnf_')]
random.Random(42).shuffle(new_files)
random.Random(42).shuffle(old_files)
files=new_files+old_files
print(f'ПР4 The North Face: {len(files)} фото, новых {len(new_files)}. Папка: {base}')
if not files: raise SystemExit('No images')
classes=(base/'classes.txt').read_text(encoding='utf8').splitlines()
review=base/'reviewed'; review.mkdir(exist_ok=True)
root=tk.Tk()
root.title('ПР4 — логотип The North Face')
root.geometry('1100x780')
root.minsize(700,500)
state={'index':0,'boxes':[],'dirty':False,'start':None,'scale':1,'ox':0,'oy':0,'photo':None,'im':None}
colors=['#35e58b','#ffb347','#59b8ff']
top=ttk.Frame(root,padding=8); top.pack(fill='x')
status=ttk.Label(top); status.pack(side='left')
ttk.Label(top,text='Enter — сохранить и далее   •   ПКМ — удалить рамку').pack(side='right')
body=ttk.Frame(root); body.pack(fill='both',expand=True)
canvas=tk.Canvas(body,background='#22252b',highlightthickness=0)
canvas.pack(side='left',fill='both',expand=True)
side=ttk.Frame(body,padding=10); side.pack(side='right',fill='y')
ttk.Label(side,text='Класс новой рамки').pack(anchor='w')
cls=tk.IntVar(value=0)
for i,name in enumerate(classes):
    ttk.Radiobutton(side,text=f'{i}  {name}',variable=cls,value=i).pack(anchor='w')
ttk.Label(side,text='Рамки на фото').pack(anchor='w',pady=(15,4))
boxlist=tk.Listbox(side,width=24,height=15,exportselection=False)
boxlist.pack(fill='both',expand=True)
bottom=ttk.Frame(root,padding=8); bottom.pack(fill='x')

def labelpath():
    f=files[state['index']]
    return f.parent.parent/'labels'/(f.stem+'.txt')
def load(index):
    state['index']=index
    f=files[index]
    with Image.open(f) as im: state['im']=im.convert('RGB')
    src=labelpath()
    boxes=[]
    if src.exists():
        for line in src.read_text(encoding='utf8').splitlines():
            if not line.strip(): continue
            c,x,y,w,h=map(float,line.split())
            boxes.append([int(c),max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)])
    state.update(boxes=boxes,dirty=False,start=None)
    draw()
def refresh_list():
    boxlist.delete(0,'end')
    for j,b in enumerate(state['boxes']):
        boxlist.insert('end',f'{j+1}. {classes[b[0]]}')
def draw():
    if state['im'] is None: return
    canvas.delete('all')
    im=state['im']; w,h=im.size
    cw,ch=max(1,canvas.winfo_width()),max(1,canvas.winfo_height())
    scale=min(cw/w,ch/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    ox,oy=(cw-nw)/2,(ch-nh)/2
    state.update(scale=scale,ox=ox,oy=oy)
    photo=ImageTk.PhotoImage(im.resize((nw,nh),Image.Resampling.LANCZOS))
    state['photo']=photo
    canvas.create_image(ox,oy,anchor='nw',image=photo)
    for c,x1,y1,x2,y2 in state['boxes']:
        a,b,d,e=ox+x1*nw,oy+y1*nh,ox+x2*nw,oy+y2*nh
        color=colors[c%len(colors)]
        canvas.create_rectangle(a,b,d,e,outline=color,width=3)
        canvas.create_text(a+3,max(oy+8,b-8),text=classes[c],anchor='w',fill=color,font=('Segoe UI',10,'bold'))
    refresh_list()
    count=len(list(review.glob('*.txt')))
    status.configure(text=f"{state['index']+1}/{len(files)}  {files[state['index']].name}  •  Проверено {count}/{len(files)}" + ('  *' if state['dirty'] else ''))
def point(x,y):
    w,h=state['im'].size
    sc=state['scale']
    return max(0,min(1,(x-state['ox'])/(w*sc))),max(0,min(1,(y-state['oy'])/(h*sc)))
def down(e):
    state['start']=point(e.x,e.y)
def motion(e):
    if state['start'] is None: return
    canvas.delete('preview')
    x,y=state['start']; u,v=point(e.x,e.y)
    w,h=state['im'].size; sc=state['scale']; ox,oy=state['ox'],state['oy']
    canvas.create_rectangle(ox+x*w*sc,oy+y*h*sc,ox+u*w*sc,oy+v*h*sc,outline='yellow',width=2,tags='preview')
def up(e):
    if state['start'] is None: return
    x,y=state['start']; u,v=point(e.x,e.y)
    if abs(x-u)>.003 and abs(y-v)>.003:
        state['boxes'].append([cls.get(),min(x,u),min(y,v),max(x,u),max(y,v)])
        state['dirty']=True
    state['start']=None
    draw()
def remove_at(e):
    x,y=point(e.x,e.y)
    hits=[j for j,b in enumerate(state['boxes']) if b[1]<=x<=b[3] and b[2]<=y<=b[4]]
    if hits:
        j=min(hits,key=lambda j:(state['boxes'][j][3]-state['boxes'][j][1])*(state['boxes'][j][4]-state['boxes'][j][2]))
        state['boxes'].pop(j); state['dirty']=True; draw()
def remove_selected():
    sel=boxlist.curselection()
    if sel:
        state['boxes'].pop(sel[0]); state['dirty']=True; draw()
def save():
    lines=[f'{c} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}' for c,x1,y1,x2,y2 in state['boxes']]
    labelpath().write_text('\n'.join(lines),encoding='utf8')
    (review/(files[state['index']].stem+'.txt')).write_text('reviewed',encoding='utf8')
    state['dirty']=False
    draw()
def go(delta,save_first=False):
    if save_first: save()
    elif state['dirty']:
        ans=messagebox.askyesnocancel('Изменения','Сохранить изменения?')
        if ans is None: return
        if ans: save()
    target=max(0,min(len(files)-1,state['index']+delta))
    if target!=state['index']: load(target)
def save_next(event=None):
    if state['index']==len(files)-1: save()
    else: go(1,True)
def close():
    if state['dirty']:
        ans=messagebox.askyesnocancel('Изменения','Сохранить изменения?')
        if ans is None: return
        if ans: save()
    root.destroy()
ttk.Button(side,text='Удалить выбранную',command=remove_selected).pack(fill='x',pady=6)
ttk.Button(bottom,text='← Назад',command=lambda:go(-1)).pack(side='left')
ttk.Button(bottom,text='Сохранить',command=save).pack(side='left',padx=8)
ttk.Button(bottom,text='Сохранить и далее ↵',command=save_next).pack(side='right')
canvas.bind('<ButtonPress-1>',down)
canvas.bind('<B1-Motion>',motion)
canvas.bind('<ButtonRelease-1>',up)
canvas.bind('<Button-3>',remove_at)
canvas.bind('<Configure>',lambda e:draw())
root.bind('<Return>',save_next)
root.bind('<Left>',lambda e:go(-1))
root.bind('<Right>',lambda e:go(1))
for i in range(len(classes)): root.bind(str(i),lambda e,i=i:cls.set(i))
root.protocol('WM_DELETE_WINDOW',close)
load(0)
root.mainloop()
