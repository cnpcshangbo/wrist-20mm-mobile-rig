"""Protocol and strictly masked non-holdout camera matches."""
from pathlib import Path
from types import SimpleNamespace
import sys, json, time, os, pickle
import numpy as np, cv2, pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from val_common import PSEUDO, masks, ORCA
import route_a_wrist_map_pnp as ra
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
here=Path(__file__).resolve().parent
def dump(obj,path):
    def conv(x):
        if isinstance(x,(np.ndarray,np.generic)): return x.tolist()
        raise TypeError(type(x))
    Path(path).write_text(json.dumps(obj,default=conv,indent=2,allow_nan=False)+'\n')

def raw(ep,g):
    cfg=ra.EP_CFG[ep]
    col=f'observation.gripper_{g}.pose_world'
    d=pq.read_table(ra.PARQUET,columns=[col,'pose_source']).slice(cfg['off'],cfg['n'])
    return np.stack(d[col].to_numpy()),np.stack(d['pose_source'].to_numpy())[:,int(g=='B')]

def load(ep,g,phase):
    val=phase=='val'
    assert phase in ('val','real') and (not val or ep=='ep1')
    cfg=ra.EP_CFG[ep]; n=cfg['n']; base=Path(cfg['dir'])
    t=pq.read_table(base/'trajectories/left_hand.parquet')['t_rel_s'].to_numpy()
    pose,ps=raw(ep,g)
    real,hold,ok=masks(ep,cfg,ps,val)
    pose[~ok]=np.nan
    p=pose[:,:3].copy()
    R=np.full((n,3,3),np.nan)
    R[ok]=Rot.from_quat(pose[ok,3:7]).as_matrix()
    windows=PSEUDO[ep] if val else cfg['hold']
    assert all(ok[a-1] and ok[b] and not ok[a:b].any() for a,b in windows)
    assert np.isnan(p[~ok]).all() and np.isnan(R[~ok]).all()
    assert not (real & ok).any()
    K,D=ra.load_calib_640(g)
    im=pq.read_table(base/f'imu/{ra.IMU_KEY[g]}.parquet')
    u=im['t_rel_s'].to_numpy()
    gyro,acc=[np.column_stack([im[key+'_'+ax].to_numpy() for ax in 'xyz']) for key in ('gyro','accel')]
    assert np.all(np.diff(u)>0)
    return SimpleNamespace(ep=ep,g=g,phase=phase,cfg=cfg,n=n,t=t,dt=float(np.median(np.diff(t))),
        p=p,R=R,ok=ok,real=real,hold=hold,windows=windows,K=K,D=D,u=u,gyro=gyro,acc=acc)

def frames(d):
    return ra.load_video_gray(d.g,d.cfg['off'],d.n)

def match(d,video):
    mask=np.zeros((400,640),np.uint8); mask[:,:ra.MASK_X[d.g]]=255
    sift=cv2.SIFT_create(nfeatures=1200); bf=cv2.BFMatcher(cv2.NORM_L2)
    cache={}
    def feat(i):
        assert d.ok[i]
        if i not in cache:
            kp,f=sift.detectAndCompute(video[i],mask)
            cache[i]=(ra.undistort_kb_rays(np.array([k.pt for k in kp]).reshape(-1,2),d.K,d.D),f)
        return cache[i]
    pairs=[]
    offset=4 if d.ep=='ep1' else 2
    starts=sorted(set(range(0,d.n-12,15)) | set(range(2,d.n-12,offset)))
    for i in starts:
        j=i+10
        if not d.ok[i:j+1].all() or np.linalg.norm(d.p[j]-d.p[i])<0.03: continue
        r,f=feat(i); s,h=feat(j)
        if min(len(r),len(s))<30: continue
        good=[(m.queryIdx,m.trainIdx) for m,b in bf.knnMatch(f,h,k=2) if m.distance<0.72*b.distance]
        if len(good)<25: continue
        x,y=np.array(good).T
        a,b=r[x],s[y]; z=(a[:,2]>.25)&(b[:,2]>.25)
        if z.sum()<25: continue
        a,b=a[z],b[z]
        q,v=a[:,:2]/a[:,2:],b[:,:2]/b[:,2:]
        try:
            E,m=cv2.findEssentialMat(q,v,np.eye(3),cv2.RANSAC,.999,.003)
            if E is None or m is None or m.sum()<20: continue
            nn,r21,_,_=cv2.recoverPose(E,q,v,np.eye(3),mask=m)
        except cv2.error: continue
        if nn<20: continue
        pairs.append((i,j,a[m.ravel()>0],b[m.ravel()>0],r21.T))
    return pairs

def handeye(d,pairs):
    # Refit the old 15-stride Sampson extrinsics on each split independently.
    sel=[p for p in pairs if p[0]%15==0]
    if len(sel)<10: sel=pairs
    wc,wg=[],[]
    for i,j,a,b,r in sel:
        w=Rot.from_matrix(d.R[i].T@d.R[j]).as_rotvec()
        if np.linalg.norm(w)>np.deg2rad(4):
            wc.append(Rot.from_matrix(r).as_rotvec());wg.append(w)
    R0=Rot.align_vectors(wg,wc)[0].as_matrix()
    def fun(x):
        rgc=R0@Rot.from_rotvec(x[:3]).as_matrix()
        out=[]
        for i,j,u,v,_ in sel:
            R21=rgc.T@d.R[j].T@d.R[i]@rgc
            t=rgc.T@d.R[j].T@(d.p[i]-d.p[j]+(d.R[i]-d.R[j])@x[3:])
            t/=max(1.e-5,np.linalg.norm(t))
            E=np.cross(t,R21.T).T
            eu=u@E.T; ev=v@E
            out.append(d.K[0,0]*(eu*v).sum(1)/np.maximum(np.sqrt((eu[:,:2]**2+ev[:,:2]**2).sum(1)),1e-6))
        return np.concatenate(out)
    fit=least_squares(fun,np.zeros(6),loss='huber',f_scale=1.,max_nfev=200)
    return dict(Rgc=R0@Rot.from_rotvec(fit.x[:3]).as_matrix(),tgc=fit.x[3:],npairs=len(sel),med=np.median(abs(fit.fun)))
def prepare(d,video,out):
    pairs=match(d,video)
    print(d.ep,d.g,'pairs',len(pairs),'matches',sum(len(a) for i,j,a,b,r in pairs),flush=True)
    if d.ep=='ep1':
        ext=handeye(d,pairs); print('handeye',ext,flush=True)
        dump(ext,out/f'handeye_{d.g}.json')
    with (out/f'pairs_{d.ep}_{d.g}.pkl').open('wb') as f: pickle.dump(pairs,f)
    return pairs

if __name__=='__main__':
    out=here/'val';out.mkdir(exist_ok=True)
    d=load('ep1',sys.argv[1],'val')
    prepare(d,frames(d),out)
