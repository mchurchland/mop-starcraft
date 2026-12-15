"""Render saved full-policy samples; no scripted movement."""
from pathlib import Path
import json, subprocess, math
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
W,H=1200,560
fonts={}
def font(s,b=False):
    key=s,b
    if key not in fonts:
        suffix='Bold' if b else 'Regular'
        fonts[key]=ImageFont.truetype('/usr/share/fonts/liberation-sans-fonts/LiberationSans-'+suffix+'.ttf',s)
    return fonts[key]
colors=['#fbac71','#46d3c2','#9bafff']
def label(d,x,y,t,s=17,c='#eaf1f6',b=False):
    d.text((x,y),t,font=font(s,b),fill=c)
def pos(i,step,r):
    if step<0: return [(4,6),(8,4),(8,8)][i]
    p=r['tracks'][i]
    if p is None: return None
    x,y=p[step]
    return [(1+x,5+y),(8+x,4-y),(8+x,8+y)][i]
def frame(runs,f):
    im=Image.new('RGB',(W,H),'#101b26');d=ImageDraw.Draw(im)
    n=runs[0]['n']
    label(d,26,17,'Who stays at the gate?',35,b=True)
    label(d,28,62,f'Two partners  /  {n} × {n} cells each  /  same starting state and random seed in all panels',20,'#bfd0da')
    u=min(20,max(-1,(f-22)/6-1))
    last=math.floor(u);mix=u-last
    for col,r in enumerate(runs):
        x0=19+col*393
        d.rounded_rectangle((x0,103,x0+377,491),14,fill='#192a39')
        label(d,x0+16,116,['Personal MOP','Mixed MOP','Collective MOP'][col],24,b=True)
        label(d,x0+16,150,f"λ = {r['weight']:.1f}     P(take gate) = {100*r['p']:.2f}%",17,'#b9cad6')
        k=18
        def pt(x,y):return (x0+63+x*k,193+y*k)
        def tile(x,y,fill):
            a,b=pt(x,y); d.rectangle((a-8,b-8,a+8,b+8),fill=fill)
        for x in range(1,4):
            for y in range(5,8):tile(x,y,'#445c6a')
        tile(4,6,'#455e70');tile(5,6,'#9e643d')
        for x in range(n):
            for y in range(n):
                tile(8+x,4-y,'#315557');tile(8+x,8+y,'#424c66')
        a,b=pt(5,6)
        for yy in (4,8):
            ax,ay=pt(7.4,yy)
            d.line((a+9,b,x0+174,b,x0+174,ay,ax,ay),fill='#75909f',width=1)
        for i in range(3):
            p=pos(i,last,r);q=pos(i,min(20,last+1),r)
            if p is None:continue
            if last==-1 and q is None:q=(5,6) if i==0 else p
            if q is None:q=p
            a,b=pt(p[0]+mix*(q[0]-p[0]),p[1]+mix*(q[1]-p[1]))
            d.ellipse((a-7,b-7,a+7,b+7),fill=colors[i],outline='white',width=1)
        if last<0: msg='Fork: enter refuge or trigger gate'
        else:msg='Gate taken  ·  two partners survive' if r['save'] else 'Retreated  ·  focal agent survives'
        label(d,x0+14,437,msg,19,b=True)
        label(d,x0+14,465,'Decision pending' if last<0 else f'Post-decision step {last} / 20',15,'#a3bac9')
    label(d,27,510,'Orange: focal agent     Green / blue: partners     Brown tile: one-use gate     Lines: gate connections',17,'#c0cfd9')
    return im
def main():
    for runs in json.loads((D/'video-trajectories.json').read_text()):
        n=runs[0]['n']; out=D/f'room-{n}x{n}.mp4'
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','15','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for f in range(168):proc.stdin.write(frame(runs,f).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError(out)
if __name__=='__main__':main()
