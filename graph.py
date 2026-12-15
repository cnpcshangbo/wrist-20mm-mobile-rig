"""Non-holdout visual-inertial BA with global clocks, lever, biases and optional gains / hand-eye.
Sparse Gauss-Newton in mm, mrad, ms. Explicit two-view points in world metres.
"""
from inputs_c import *
from inertial import *
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from dataclasses import dataclass,asdict

# Opposite episode only. Arm 3 M2 estimates are from real non-holdout samples.
prior={'ep1_A':[39.00622650190971,-14.262181918206364,40.99993583550228],
       'ep1_B':[31.254962733986105,48.945994091640536,31.28976527856914],
       'ep2_A':[44.599680469115135,-18.933018753803434,41.01598268695312],
       'ep2_B':[22.496161565851757,47.32738583074833,32.94717108477259]}
@dataclass
class Config:
    free:bool=True
    refine:bool=False
    gains:bool=False
    accel:float=.18
    gyro:float=.0007
    pos:float=.40
    rot:float=1.0
    pixel:float=1.3
    lever:float=8.
    clock:float=10.
    niter:int=14
    fixed_clock:bool=False
ng=26
names=['cam_ms','imu_ms','lx_mm','ly_mm','lz_mm']+[f'{v}_{i}' for v in ['rgi_mrad','bg_mrad_s','ba','gravity','gain_ppt','tgc_mm','rgc_mrad'] for i in 'xyz']

def rowblocks(n,cols,vals):
    # Vectorized Jacobian of independent factors in their own local variables.
    m,r=vals.shape[:2]
    idx=np.broadcast_to(cols[:,None,:],vals.shape).copy()
    M=sp.csr_matrix((vals.ravel(),idx.ravel(),np.arange(m*r+1)*vals.shape[-1]),shape=(m*r,n))
    M.eliminate_zeros()
    return M

def loss(e,c):
    u=(e*e).sum(-1)
    if c is None: return .5*u.sum(),np.ones_like(u)
    return .5*c*c*np.log1p(u/(c*c)).sum(),1/np.sqrt(1+u/(c*c))

class Graph:
    def __init__(self,d,pairs,ext,config):
        self.d=d; self.cfg=config
        self.E=np.array(ext['Rgc']); self.h=np.array(ext['tgc'])
        self.k=k=valid_steps(d); self.a=a=np.where(np.diff(k)==1)[0]+1
        self.I=np.flatnonzero(d.ok); self.number=np.full(d.n,-1,int);self.number[self.I]=np.arange(len(self.I))
        self.np=6*len(self.I)
        self.g0,bg=initialize(d,k)
        self.mu=np.zeros(ng); self.mu[2:5]=prior[d.ep+'_'+d.g]
        self.sig=np.r_[[config.clock]*2,[config.lever]*3,[100.]*3,[60.]*3,[.6]*3,[20.]*3,[20.]*3,[12.]*3,[14.]*3]
        self.free=np.ones(ng,bool)
        if not config.free: self.free[2:5]=False
        if not config.gains: self.free[17:20]=False
        if not config.refine: self.free[20:26]=False
        if config.fixed_clock: self.free[:2]=False
        self.start=self.mu.copy(); self.start[8:11]=bg*1e3
        D,A,B,C,F=integrate(d,k,0,bg,np.ones(3))
        t=k[a];r=d.R[t]@self.g0
        q=d.p+mv(d.R,self.mu[2:5]*.001)
        z=(q[t-1]-2*q[t]+q[t+1])/d.dt**2
        za=mv(r,A[a]+C[a-1])
        self.sgn=min([1.,-1.],key=lambda s: np.median(np.linalg.norm(z-s*za-np.median(z-s*za,0),axis=1)))
        self.start[14:17]=np.median(z-self.sgn*za,0)
        self.psig=np.tile([config.pos]*3+[config.rot]*3,len(self.I))
        self.setup_points(pairs)
        self.n=self.np+3*len(self.X)+ng
        self.start=np.r_[self.start,np.zeros(self.n-ng)]
        self.pcols=ng+self.number[:,None]*6+np.arange(6)
        self.prior_sig=np.r_[self.sig,self.psig]
        self.hist=[]

    def setup_points(self,pairs):
        d=self.d; obs=[]; pts=[]
        for i,j,u,v,_ in pairs:
            if not i or not d.ok[i-1:j+2].all(): continue
            ri=d.R[i]@self.E; rj=d.R[j]@self.E
            ci=d.p[i]+d.R[i]@self.h; cj=d.p[j]+d.R[j]@self.h
            x=u@ri.T;y=v@rj.T
            dot=(x*y).sum(1);delta=cj-ci
            q=(x@delta-dot*(y@delta))/np.maximum(1.-dot**2,1e-9)
            s=q*dot-y@delta
            P=.5*(ci+cj+q[:,None]*x+s[:,None]*y)
            t1=(P-ci)@ri; t2=(P-cj)@rj
            z=np.minimum(t1[:,2],t2[:,2])
            uv=np.stack([u[:,:2]/u[:,2:],v[:,:2]/v[:,2:]],1)
            pr=np.stack([t1[:,:2]/t1[:,2:],t2[:,:2]/t2[:,2:]],1)
            keep=(dot<np.cos(np.deg2rad(1.5)))&(z>.14)&(np.maximum(q,s)<6)&(np.linalg.norm(uv-pr,axis=2).max(1)*d.K[0,0]<8.)
            ids=np.flatnonzero(keep)
            if len(ids)>40: ids=ids[np.linspace(0,len(ids)-1,40).astype(int)]
            for l in ids:
                pts.append(P[l]);obs.extend([(i,uv[l,0]),(j,uv[l,1])])
        self.X=np.array(pts)
        self.f=np.array([o[0] for o in obs]);self.uv=np.array([o[1] for o in obs])
        assert len(pts)>=10 and d.ok[self.f].all()
        self.fu,self.fmap=np.unique(self.f,return_inverse=True)
        f=self.fu
        self.velp=(d.p[f+1]-d.p[f-1])*.5
        self.curvp=(d.p[f+1]+d.p[f-1])*.5-d.p[f]
        rm=log(d.R[f-1]@tr(d.R[f])); rp=log(d.R[f+1]@tr(d.R[f]))
        self.velr=.5*(rp-rm);self.curvr=.5*(rp+rm)
        self.pix=np.array([d.K[0,0],d.K[1,1]])
        self.pi=np.repeat(np.arange(len(self.X)),2)
    def unpack(self,x):
        d=self.d
        corr=np.zeros((d.n,6));corr[self.I]=x[ng:ng+self.np].reshape(-1,6)*.001
        R=exp(corr[:,3:])@d.R
        return d.p+corr[:,:3],R,corr,self.X+x[ng+self.np:].reshape(-1,3)*.001
    def calib(self,x):
        return (self.g0@exp(x[5:8]*.001),x[8:11]*.001,x[11:14],x[14:17],1+x[17:20]*.001,
                self.h+x[20:23]*.001,self.E@exp(x[23:26]*.001))
    def imu(self,x,p,R,integ=None):
        d=self.d;k=self.k;a=self.a;t=k[a]
        r,bg,ba,gw,gain,h,e=self.calib(x)
        if integ is None: integ=integrate(d,k,x[1],bg,gain)
        D,A,B,C,F=integ
        dg=r@D@r.T
        v=mv(r,self.sgn*(A[a]+C[a-1])-mv(B[a]+F[a-1],ba))
        G=log(tr(R[k]@dg)@R[k+1])
        l=x[2:5]*.001
        y=p+mv(R,l)
        ac=(y[t-1]-2*y[t]+y[t+1])/d.dt**2-mv(R[t],v)-gw
        return G,ac,integ,v
    def cam(self,x,corr):
        d=self.d;f=self.fu;u=x[0]*.001/d.dt
        weights=np.array([.5*u*(u-1),1-u*u,.5*u*(u+1)])
        adj=sum(weights[j]*corr[f+j-1] for j in range(3))
        P=d.p[f]+u*(self.velp+u*self.curvp)+adj[:,:3]
        R=exp(adj[:,3:])@exp(u*(self.velr+u*self.curvr))@d.R[f]
        h,e=self.calib(x)[-2:]
        return P+mv(R,h),R@e,P,weights
    def vision(self,x,corr,X):
        C,Q,P,weights=self.cam(x,corr)
        A=tr(Q)[self.fmap]
        Y=mv(A,X[self.pi]-C[self.fmap])
        z=np.maximum(Y[:,2:],.05); pred=Y[:,:2]/z
        return self.pix*(pred-self.uv),A,P[self.fmap],pred,z,weights
    def evaluate(self,x,jac=True):
        d=self.d; cfg=self.cfg
        p,R,corr,X=self.unpack(x)
        G,ac,integ,v=self.imu(x,p,R)
        V,A,P,pred,z,weights=self.vision(x,corr,X)
        k=self.k;t=k[self.a]; f=self.f
        # Cauchy IRLS, one weight per vector. The image pair shares its robust weight.
        rg=G/cfg.gyro; ra=ac/cfg.accel; rv=V/cfg.pixel
        cg,wg=loss(rg,3.0); ca,wa=loss(ra,3.0); cv,wv=loss(rv.reshape(-1,4),2.5)
        rp=(x[:ng+self.np]-np.r_[self.mu,np.zeros(self.np)])/self.prior_sig
        cost=.5*rp@rp+cg+ca+cv
        if not jac: return cost
        # Derivatives of inertial preintegration w.r.t. clock, bias and scale use
        # fresh quadrature. Geometric columns reuse the integrals.
        gcols=np.r_[1:20][self.free[1:20]]
        jg=np.zeros((*G.shape,len(gcols)));ja=np.zeros((*ac.shape,len(gcols)))
        for col,i in enumerate(gcols):
            delta=.001 if i==1 else (.00001 if 11<=i<17 else .0001)
            xn=x.copy(); xn[i]+=delta
            gi,ai,_,_=self.imu(xn,p,R,None if i in [1,8,9,10,17,18,19] else integ)
            jg[:,:,col]=(gi-G)/delta; ja[:,:,col]=(ai-ac)/delta
        def bc(cols,n): return np.broadcast_to(cols,(n,len(cols)))
        # World-left angular corrections, first-order SO(3) lift near zero.
        rot=tr(R[k+1])*.001
        Jg=rowblocks(self.n,np.c_[bc(gcols,len(k)),self.pcols[k,3:],self.pcols[k+1,3:]],
                     np.concatenate([jg,-rot,rot],2))
        L=mv(R,x[2:5]*.001)
        I=np.broadcast_to(np.eye(3),(len(t),3,3))
        blocks=[ja]
        for j,h in [(-1,1),(0,-2),(1,1)]:
            jr=-skew(L[t+j])*h/d.dt**2
            if j==0: jr+=skew(mv(R[t],v))
            blocks.append(.001*np.concatenate([I*h/d.dt**2,jr],2))
        Ja=rowblocks(self.n,np.c_[bc(gcols,len(t)),self.pcols[t-1],self.pcols[t],self.pcols[t+1]],
                     np.concatenate(blocks,2))
        vcols=[i for i in (0,20,21,22,23,24,25) if self.free[i]]
        Jv0=np.empty((len(f),2,len(vcols)))
        for col,i in enumerate(vcols):
            xp=x.copy();xp[i]+=.0001
            Jv0[:,:,col]=(self.vision(xp,corr,X)[0]-V)/.0001
        Jx=.001*(self.pix/z)[:,:,None]*(A[:,:2]-pred[:,:,None]*A[:,2:])
        Jp=np.concatenate([-Jx,Jx@skew(X[self.pi]-P)],2)
        cols=np.c_[bc(vcols,len(f)),self.pcols[f-1],self.pcols[f],self.pcols[f+1],
                   ng+self.np+self.pi[:,None]*3+np.arange(3)]
        Jv=rowblocks(self.n,cols,np.concatenate([Jv0]+[w*Jp for w in weights]+[Jx],2))
        Jp0=sp.diags(1/self.prior_sig,shape=(len(rp),self.n),format='csr')
        J=sp.vstack([Jp0,Jg,Ja,Jv],format='csr')
        w=np.r_[np.ones(len(rp)),np.repeat(wg/cfg.gyro,3),np.repeat(wa/cfg.accel,3),np.repeat(wv/cfg.pixel,4)]
        residual=np.r_[rp,G.ravel(),ac.ravel(),V.ravel()]*w
        J.data*=np.repeat(w,np.diff(J.indptr))
        J.sort_indices()
        return cost,J,residual,dict(gyro_mrad=np.median(np.linalg.norm(G,axis=1))*1000,
            accel=np.median(np.linalg.norm(ac,axis=1)),px=np.median(np.linalg.norm(V,axis=1)),loss=[cg,ca,cv,.5*rp@rp])

    def solve(self,start=None,fixed=None,niter=None,verbose=True):
        x=self.start.copy() if start is None else start.copy()
        active=np.r_[self.free,np.ones(self.n-ng,bool)]
        for i,val in (fixed or {}).items():
            x[i]=val; active[i]=False
        lam=.0001
        for itr in range(niter or self.cfg.niter):
            cost,J,r,stat=self.evaluate(x)
            if verbose: print(itr,round(cost,3),np.round(x[:5],4),np.round(x[17:23],3),flush=True)
            self.hist.append([cost,x[:ng].tolist()])
            H=(J.T@J).tocsc();g=J.T@r
            accepted=False
            for _ in range(6):
                dx=-normal(H,g,self.np,active,lam)
                for rate in (1.,.5,.25,.125):
                    xn=x+rate*dx
                    if max(abs(xn[:2]))>15:continue
                    costnew=self.evaluate(xn,False)
                    if costnew<cost:
                        x=xn;lam=max(1e-9,lam*.25);accepted=True;break
                if accepted:break
                lam*=10
            if not accepted or cost-costnew<1e-7*cost:break
        return x

    def result(self,x):
        cost,J,r,stat=self.evaluate(x)
        active=np.r_[self.free,np.ones(self.n-ng,bool)]
        H=(J.T@J).tocsc()
        S=normal(H,J.T@r,self.np,active,0.,info=True)
        ids=np.flatnonzero(self.free)
        C=np.zeros((ng,ng));C[np.ix_(ids,ids)]=np.linalg.inv(S)
        sd=np.sqrt(np.maximum(0,C.diagonal()))
        raw=H[:ng,:ng].toarray().diagonal()
        rgi,bg,ba,gw,gain,tgc,Rgc=self.calib(x)
        return dict(config=asdict(self.cfg),key=self.d.ep+'_'+self.d.g,cost=cost,stats=stat,
            ngyro=len(self.k),nacc=len(self.a),npoints=len(self.X),nknots=len(self.I),sgn=self.sgn,
            names=names,x=x[:ng],prior=self.mu[:5],sigma=self.sig,sd=sd,cov=C,info=S,active=ids,
            raw=raw,tc=x[0],ti=x[1],tgi=x[2:5]*.001,Rgi=rgi,bg=bg,ba=ba,gw=gw,gain=gain,
            tgc=tgc,Rgc=Rgc,trace=self.hist)

def normal(H,g,np_,active,lam,info=False):
    # Exact elimination of 3D landmarks, then sparse factorization of the pose block.
    n0=ng+np_
    if lam: H=H+sp.diags(lam*np.maximum(H.diagonal(),1e-5))
    B=H[:n0,n0:].tocsr()
    ll=H[n0:,n0:].tocsr()
    n=ll.shape[0]//3
    hh=ll.tobsr(blocksize=(3,3))
    assert len(hh.data)==n
    inv=np.linalg.inv(hh.data+np.eye(3)*1e-12)
    D=sp.bsr_matrix((inv,np.arange(n),np.arange(n+1)),shape=ll.shape)
    BD=B@D
    K=(H[:n0,:n0]-BD@B.T).tocsc()
    b=g[:n0]-BD@g[n0:]
    gi=np.flatnonzero(active[:ng]); pi=np.arange(ng,n0)
    lu=splu(K[ng:,ng:],permc_spec='MMD_AT_PLUS_A')
    U=K[ng:,:ng][:,gi].toarray()
    Y=lu.solve(U)
    S=K[:ng,:ng].toarray()[np.ix_(gi,gi)]-U.T@Y
    if info:return (S+S.T)*.5
    v=lu.solve(b[ng:])
    out=np.zeros(len(g));out[gi]=np.linalg.solve(S,b[gi]-U.T@v)
    out[ng:n0]=v-Y@out[gi]
    out[n0:]=D@(g[n0:]-B.T@out[:n0])
    return out

def make_graph(d,out,cfg):
    pairs=pickle.load(open(out/f'pairs_{d.ep}_{d.g}.pkl','rb'))
    ext=json.loads((out/f'handeye_{d.g}.json').read_text())
    return Graph(d,pairs,ext,cfg)

def fit(d,out,tag,cfg):
    tic=time.time()
    G=make_graph(d,out,cfg)
    x=G.solve()
    meta=G.result(x)
    stem=out/f'{tag}_{d.ep}_{d.g}'
    dump(meta,stem.with_suffix('.json'));np.save(stem.with_suffix('.npy'),x)
    print(tag,d.ep,d.g,'time',time.time()-tic,'sd',np.round(meta['sd'][:5],3),'res',meta['stats'],'ba',meta['ba'],'gw',meta['gw'],'bg',meta['bg'],flush=True)
    return meta
tests={'clocks':Config(free=False),'joint':Config(),'gain':Config(gains=True),'full':Config(gains=True,refine=True),'rig':Config(refine=True)}
if __name__=='__main__':
    d=load('ep1',sys.argv[1],'val')
    for tag in sys.argv[2:]:
        fit(d,here/'val',tag,tests[tag])
