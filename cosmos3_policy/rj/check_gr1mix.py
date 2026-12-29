"""rj19: read both mixed indexes through the training loader: balance shares, one window of every group, action-loss flag, normalized ranges"""
import sys,os,json,numpy as np,torch; sys.path.insert(0,os.getcwd())
from cosmos_framework.data.generator.action.datasets.openarm_render_dataset import OpenArmRenderDataset as D
I="/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/"
for n,b in(("oa_v5sq20gr1","uniform,gr1=0.33"),("oa_v5sq20gr1rv","uniform,gr1=0.3,realv=0.1")):
    d=D(I+n+".json",critical_phase=True,task_balance=b); print("==",n,"windows",len(d)); E=d._episodes; G={}
    for i,e in enumerate(E): G.setdefault(e.get("task","sim"),[]).append(i)
    for g,ix in G.items():
        r=np.random.default_rng(0); lo=[];hi=[]
        for i in r.choice(ix,3): k=int(d._win_offsets[i]+r.integers(0,d._win_offsets[i+1]-d._win_offsets[i])); s=d[k]; a=s["action"]; lo.append(float(a.min())); hi.append(float(a.max())); assert torch.isfinite(a).all()
        print(g,len(ix),"episodes | video",tuple(s["video"].shape),"render",tuple(s["render_video"].shape),"action",tuple(a.shape),"range %.2f..%.2f"%(min(lo),max(hi)),"| action loss off",int(s["rj_act_loss_off"]),"| mode",s["mode"],"|",s["ai_caption"])
