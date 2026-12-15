"""Apply frozen calibration to unseen gaps. No score function here."""
from inputs_c import *
from inertial import log,exp,mv,tr
import route_e_spherical_viba as pre
import route_e_v2 as init
import route_f_precision_viba as rf
import route_f_refine as shift
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def prepare_bridge(d,m):
    Rgi,bg,gain,Rgc,tgc,tgi,ba,gw=[np.array(m[k]) for k in 'Rgi bg gain Rgc tgc tgi ba gw'.split()]
    tc=m['tc']; tau=tc+m['ti']
    p,R=shift.shift_nonhold_poses(d.p,d.R,d.t,d.ok,tc)
    assert np.isnan(p[~d.ok]).all() and np.isnan(R[~d.ok]).all()
    gyro=d.gyro*gain
    steps=Rgi@ra.integrate_gyro_steps(d.u,gyro,d.t+tau*.001,bias=bg)@Rgi.T
    Rb=R.copy()
    for a,b in d.windows:
        fwd=[R[a-1]]
        for k in range(a-1,b): fwd.append(fwd[-1]@steps[k])
        end=log(fwd[-1].T@R[b])
        Rb[a:b]=np.array(fwd[1:-1])@exp(np.arange(1,b-a+1)[:,None]/(b-a+1)*end)
    av,Bv,_,_=pre.preintegrate_accel_body_triangular(d.u,gyro,d.acc,d.t,tau,bg,Rgi)
    # Any invalid pose-source rows outside a gap stay ineligible as anchors.
    c=p+mv(R,tgc)
    return SimpleNamespace(p=p,R=R,c=c,U=Rb@Rgc,dc=Rgc.T@steps@Rgc,tc=tc,Rgc=Rgc,tgc=tgc,
        l=tgc-tgi,ba=ba,gw=gw,sgn=m['sgn'],av=av,Bv=Bv)

def span(d,a,b):
    blocked=d.hold.copy();blocked[a:b]=False
    ws=max(0,a-120);we=min(d.n,b+120)
    before=np.where(blocked[:a])[0];after=np.where(blocked[b:])[0]
    if len(before):ws=max(ws,before[-1]+1)
    if len(after): we=min(we,b+after[0])
    assert not blocked[ws:we].any()
    if d.phase=='val':assert not d.real[ws:we].any()
    return int(ws),int(we)

def extract(d,h,a,b,video):
    ws,we=span(d,a,b)
    trk=rf.build_exact_orca_tracks_uv(video,ws,we,d.K,d.D,ra.MASK_X[d.g],h.U,
                        gyro_klt_fixed=True,dR_cam_gyro=h.dc)
    simple=[[(o[0],o[4],o[5],o[3],None) for o in t] for t in trk]
    pnp=init.init_cpu_pnp_smooth(simple,a,b,d.ok,h.c,h.U,d.K,d.D)
    return (trk,pnp)

def estimate(d,h,a,b,obs,w=20000,variant='base',diag=None):
    ws,we=span(d,a,b)
    trk,pnp=obs
    opt=rf.solve_route_f
    kw={}
    if variant!='base' or diag is not None:
        from refinement import solver
        opt,kw=solver(variant,diag)
    c,U,npts,nobs,med,dg,dbg=opt(trk,a,b,ws,we,d.ok,h.c,h.U,h.dc,h.av,h.Bv,h.Rgc,
        h.sgn,h.ba,h.gw,h.l,d.dt,d.K,d.D,c_init_150=pnp,
        proj_mode='pinhole',w_acc_imu=w,huber_acc_mps2=2.,use_rot_grav_jac=True,
        use_delta_bg=True,cauchy_scale=1.,progressive_stage0=True,w_dg_sigma=1.,**kw)
    p=h.p.copy();R=h.R.copy()
    R[a:b]=U@h.Rgc.T;p[a:b]=c-mv(R[a:b],h.tgc)
    pe,Re=shift.shift_holdout_readout(p,R,d.t,a,b,h.tc)
    assert np.isfinite(pe).all() and np.isfinite(Re).all() and pe.shape==(150,3)
    speed=np.linalg.norm(np.diff(np.vstack([d.p[a-1],pe,d.p[b]]),axis=0),axis=1)/np.diff(d.t[a-1:b+1])
    return dict(p=pe,R=Re,npts=npts,nobs=nobs,med=med,dg=dg,dbg=dbg,peak=speed.max(),tele=(speed>3).sum(),ws=ws,we=we)

def key(d,a):
    return f'{d.ep}_{d.g}_{a:04d}'
def worker(arg):
    arm,a,b=arg; d,h,v=jobs[arm]
    t=time.time();cv2.setNumThreads(1);cv2.setRNGSeed(0)
    stem=key(d,a)
    cache=dest/(tag+'_'+stem+'.pkl')
    if d.phase=='val' and cache.exists():obs=pickle.load(cache.open('rb'))
    else:
        obs=extract(d,h,a,b,v)
        if d.phase=='val':
            with cache.open('wb') as fd: pickle.dump(obs,fd,protocol=5)
    print('tracked',tag,stem,len(obs[0]),round(time.time()-t,1),flush=True)
    for variant,w in choices:
        path=dest/f'{tag}_{variant}_{w}_{stem}.npz'
        assert not path.exists(),path
        r=estimate(d,h,a,b,obs,w,variant)
        np.savez(path,**r)
        print('predicted',tag,variant,w,stem,r['npts'],round(r['med'],2),round(time.time()-t,1),flush=True)

def run(out,jobmap,name,settings,nproc=8):
    global jobs,dest,choices,tag
    jobs=jobmap;dest=out;choices=settings;tag=name
    args=[(k,a,b) for k,(d,_,_) in jobs.items() for a,b in d.windows]
    with ProcessPoolExecutor(max_workers=nproc,mp_context=mp.get_context('fork')) as pool:
        list(pool.map(worker,args))
