"""rj21 12-29 (user "저걸로 한번 학습돌려볼까", "데이터가 2종류니깐 각각"): sim + the 42 own 12-15 failed rollouts (real rgb) + the sim
twins of 34 of them (same robot motion, actions and robot render; rgb = MuJoCo reconstruction of the scene).
  phys  = object moved by contact physics | track = object pose set in every frame from the real video
"domain": 1 real rollout that has a twin, 0 twin, none elsewhere.   python rj/mk_r2s_index.py <phys|track>"""
import json,sys,os,numpy as np
V='/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index'; m=sys.argv[1]; T=os.path.expanduser('~/openarm_sim_data/r2s_1215/')+m; src=f'{V}/oa_v5sq20s1215io'
d=json.load(open(src+'.json')); z=np.load(src+'_hand.npz'); print({k:z[k].shape for k in z.files}); keys=z['keys'].tolist(); off=z['offsets']; tr=z['trace']; row={k:i for i,k in enumerate(keys)}
nr=len(d['roots']); mp={}; ad=[]; nk=[]; nt=[]
for i in range(nr):
    s=os.path.basename(d['roots'][i]['data'])
    if os.path.isdir(f'{T}/{s}/lerobot'): mp[i]=len(d['roots']); d['roots'].append(dict(name=f'twin_{m}_{s}',data=f'{T}/{s}/lerobot',render=d['roots'][i]['render'],cropped=False))
for e in d['episodes']:
    if e['root'] in mp:
        p=f"{d['roots'][mp[e['root']]]['data']}/videos/chunk-000/{d['rgb_key']}/episode_{e['episode_index']:06d}.mp4"
        if not os.path.exists(p): continue
        e['domain']=1; t=dict(e,root=mp[e['root']],domain=0,task='twin_'+e['session'][-6:]); ad.append(t); i=row[f"{e['root']}:{e['episode_index']}"]; nk.append(f"{t['root']}:{e['episode_index']}"); nt.append(tr[off[i]:off[i+1]])
assert len(ad)==34,len(ad)
d['episodes']+=ad; d['n_train']=sum(e['split']=='train' for e in d['episodes']); d.pop('train_frames',None); d['note']=f'rj21 12-29: {src} + {len(ad)} sim twins ({m}); domain 1 real / 0 twin'
o=f'{V}/oa_v5sq20r2s1215{m}'; json.dump(d,open(o+'.json','w'))
no=np.concatenate([off,off[-1]+np.cumsum([len(x) for x in nt])]); np.savez(o+'_hand.npz',**{**{k:z[k] for k in z.files},'keys':np.array(keys+nk),'offsets':no,'trace':np.concatenate([tr,*nt])}); print(o,len(d['episodes']),'episodes',len(d['roots']),'roots')
