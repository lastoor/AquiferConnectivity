import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad
from aligned import _cell, point_time
from reference import integrals, coefficients, hinge_center

rng=np.random.default_rng(103318)
maxerr=0.; failures=0
for case in range(60):
    h=.25
    y,z=rng.uniform(-h,.0,2)  # origin lies inside the rectangle
    heights=rng.normal(.2,.15,4)
    A=rng.uniform(.05,.45)
    lam=float([0.,.1,1.,3.,12.][case%5])
    out=_cell((np.inf,0.,0.),y,z,h,*heights,A,lam)
    v=np.array([[y,z],[y+h,z],[y,z+h],[y+h,z+h]])
    truth=np.inf
    # Smooth convex linear radial extension outside a radius well beyond
    # the finite-slope optimizer; avoid NaNs at optimizer trial points.
    rc = A/np.sqrt(lam)*np.sqrt(1-1e-7) if lam else np.inf
    def conic(d):
        dr=np.linalg.norm(d)
        r=min(dr,rc)
        rem=max(1.e-26,A*A-lam*r*r)
        val=r*r/(A+np.sqrt(rem))
        if dr>rc: val+=(dr-rc)*rc/np.sqrt(rem)
        return val
    for ids in ([0,1,2],[3,2,1]):
        a,b=v[ids],heights[ids]
        def f(t):
            w=np.r_[t,1-sum(t)]
            return float(conic(w@a)+w@b)
        def jac(t):
            d=np.r_[t,1-sum(t)]@a
            dr=np.linalg.norm(d)
            if dr>rc: d=d*(rc/dr)
            rem=max(1.e-26,A*A-lam*np.dot(d,d))
            return ((a[:2]-a[2])@d)/np.sqrt(rem)+(b[:2]-b[2])
        def cone(t): return A*A-lam*np.linalg.norm(np.r_[t,1-sum(t)]@a)**2
        def cone_jac(t): return -2*lam*(a[:2]-a[2])@(np.r_[t,1-sum(t)]@a)
        knots=np.linspace(0,1,81)
        sg=np.array([[j,k] for j in knots for k in knots if j+k<=1])
        sd=np.column_stack((sg,1-sg.sum(axis=1)))@a
        search=sg[A*A-lam*np.sum(sd**2,axis=1)>1e-12]
        if not len(search):
            # A triangle may not intersect the admissible disk.
            continue
        start=min(search,key=f)
        opt=minimize(f,start,jac=jac,method='SLSQP',bounds=[(0,1)]*2,
            constraints=[{'type':'ineq','fun':lambda t:1-sum(t),'jac':lambda _: -np.ones(2)},
               {'type':'ineq','fun':cone,'jac':cone_jac}],
            options={'ftol':3e-13,'maxiter':220})
        if opt.x.min()>=-1e-8 and sum(opt.x)<=1+1e-8 and cone(opt.x)>=-1.e-10:
            if cone(opt.x)<0:
                lo,hi=0.,1.
                for _ in range(60):
                    mid=(lo+hi)/2
                    if cone(start+mid*(opt.x-start))>=0: lo=mid
                    else: hi=mid
                opt.x=start+lo*(opt.x-start)
            truth=min(truth,f(opt.x))
    assert np.isfinite(truth),(case,A,lam,out,v,heights)
    err=abs(out[0]-truth);maxerr=max(maxerr,err)
    
    assert err<2e-7,(case,err,out,truth)
maxbase=0;maxwidth=0;maxcost=0
for name in ('critical','strong'):
    for x in np.linspace(0,.95,20):
        A,S,d=integrals(name,x)
        b=quad(lambda s:1/sum(coefficients(name,s)),x,1,epsabs=1e-13)[0]
        w=quad(lambda s:coefficients(name,s)[1],x,1,epsabs=1e-13)[0]
        maxbase=max(maxbase,abs(A-b)); maxwidth=max(maxwidth,abs(S-w))
        for k in (.2,.7):
            rho=k*S/np.sqrt(1+d)
            cost=point_time(rho,A,S,d)
            def f(s):
                W,a=coefficients(name,s)
                vel=a*rho/S
                return (1/(W+a)+vel*vel/(a+np.sqrt(a*a-d*vel*vel)))
            got=quad(f,x,1,epsabs=1e-13)[0]
            maxcost=max(maxcost,abs(cost-got))
assert max(maxbase,maxwidth,maxcost)<3e-13
v=quad(lambda s:np.sqrt(2)*(1+s)-(1+s)*np.hypot(1,1/(1+s)),0,1,epsabs=1e-13)[0]
assert abs(2+v-hinge_center())<2e-14
print('60 independent constrained optimizer cases. Max triangle cost discrepancy:',maxerr)
print('40 independent coefficient integral pairs plus 80 flight integrations; peak time discrepancy:',maxcost)
print('Varying wind, nonconstant hinge center exact quadrature:',2+v)
