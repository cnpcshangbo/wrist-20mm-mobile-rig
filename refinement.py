"""Construct local variants of the reference Schur solver without patching the source module."""
import inspect
import route_f_precision_viba as rf

# (gyro sigma in degrees per interval, switch to 6DoF at stage, acceleration ramp, boundary sigma m/s²)
variants={'base':(.15,3,False,0.),'gyro':(.05,3,False,0.),
          'early':(.05,1,False,0.),'ramp':(.05,1,True,0.),
          'edge':(.05,1,True,.45),'loose':(.15,1,True,.45),
          'tight':(.025,1,True,.45),'firm':(.0125,1,True,.45),'plain':(.025,1,False,0.)}
def solver(variant,diag=None):
    sigma,switch,ramp,edge=variants[variant]
    src=inspect.getsource(rf.solve_route_f)
    def edit(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    edit('np.radians(0.15)',f'np.radians({sigma})')
    if switch==1:
        for scale in ('2.5','1.8'):
            edit('dof=3, n_iter=15, cauchy_px='+scale+')','dof=6, n_iter=15, cauchy_px='+scale+')')
    if ramp:
        edit('if progressive_stage0:', 'w_final=w_acc_imu\n    w_acc_imu=w_final*.2\n    if progressive_stage0:')
        for thresh,frac in [('12.0',.6),('5.5',1.)]:
            key='X, oc, op, ox, oy, ouv = triangulate_balanced(c, R_C, max_px_init='+thresh+','
            edit(key,'w_acc_imu=w_final*'+str(frac)+'\n    '+key)
    if edge:
        edit('for t in range(L):\n            li = a0 + t','''for t in range(-1,L+1):
            if t==-1 and not is_anchor[a-2]: continue
            if t==L and not is_anchor[b_end+1]: continue
            li = a0 + t''')
        edit('wa2 = (w_acc_imu * w_acc_imu) * hub',f'''wa2 = (w_acc_imu * w_acc_imu) * hub
            if t in (-1,L): wa2 = hub/({edge}*dt2)**2''')
        edit('blocks.append((t * dof, -2.0 * np.eye(3)))','if 0<=t<L: blocks.append((t * dof, -2.0 * np.eye(3)))')
        edit('blocks.append((t * 6 + 3, R_cur[li] @ re1.skew_mat(v_cam)))','if 0<=t<L: blocks.append((t * 6 + 3, R_cur[li] @ re1.skew_mat(v_cam)))')
    if diag is not None:
        edit('return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, delta_g, delta_bg',
             '''capture.update(c=c,R=R_C,X=X,oc=oc,op=op,ox=ox,oy=oy,dg=delta_g,dbg=delta_bg)
    return c[a0:a0 + L], R_C[a0:a0 + L], len(X), len(oc), med_px, delta_g, delta_bg''')
    scope=dict(vars(rf),capture=diag)
    exec(compile(src,'<local '+variant+'>','exec'),scope)
    return scope['solve_route_f'],{}
