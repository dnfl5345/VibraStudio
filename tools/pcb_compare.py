r"""Compare shots of pcb_shot.py: drive frequency, displacement amplitude, P08/P01/P07 amplitudes (means of 5 s pieces).

  .venv312\Scripts\python.exe tools\pcb_compare.py D:\PCB_test\20261231\B0 B0_f10=10.74 B0_f10_b=10.3

Each argument after the folder is NAME=approximate drive frequency in Hz. Channel names P08_X, P01_Z, P07_X are those of the
2026-12-31 channel map.
"""
import os,sys,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from vibrastudio.shaker.resonance import tone
amp=lambda s,f_,q: abs(tone(s[None,:],f_,q)[0])
folder=sys.argv[1]
for name,f0 in [(n.split('=')[0],float(n.split('=')[1])) for n in sys.argv[2:]]:
    z=np.load(os.path.join(folder,name+'.cl3000.npz')); d=z['disp_mm'].astype(float)*1e3; fs=float(z['fs'])
    a=np.load(os.path.join(folder,name+'.npz')); x=np.nan_to_num(a['data'].astype(float)); afs=float(a['fs']); ch=[str(c) for c in a['channels']]
    k8,k1,k7=ch.index('P08_X'),ch.index('P01_Z'),ch.index('P07_X')
    T=5.0; rows=[]
    for i in range(int(min(d.size/fs,x.shape[1]/afs)//T)):
        xs=x[:,int(i*T*afs):int((i+1)*T*afs)]; seg=d[int(i*T*fs):int((i+1)*T*fs)]
        fine=np.linspace(f0-0.8,f0+0.8,321); ff=fine[np.argmax([amp(xs[k8],afs,q) for q in fine])]
        rows.append((ff,amp(seg,fs,ff),amp(xs[k8],afs,ff),amp(xs[k1],afs,ff),amp(xs[k7],afs,ff),np.abs(xs[k8]).max()))
    r=np.array(rows); m=r.mean(axis=0); w2=(2*np.pi*m[0])**2
    tab_um=m[3]*9.80665/w2*1e6
    print(f"{name}: f {m[0]:.2f} Hz (5 s pieces {r[:,0].min():.2f}-{r[:,0].max():.2f}) disp {m[1]:.2f} um ({r[:,1].min():.2f}-{r[:,1].max():.2f}) P08 {m[2]:.3f} g ({r[:,2].min():.3f}-{r[:,2].max():.3f}) P01 {m[3]:.3f} g P07 {m[4]:.3f} g | table disp {tab_um:.0f} um | disp/table {100*m[1]/tab_um:.3f} % | disp/P08 {m[1]/m[2]:.2f} um/g | P08 peak {r[:,5].max():.1f} g | disp nan {int(np.isnan(d).sum())} range {np.ptp(d):.1f} um")
