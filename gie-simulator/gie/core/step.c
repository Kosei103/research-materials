#include <stdint.h>
#include <math.h>
/* Identical sample order and Euler-Cromer update to sim44. Noise is generated
 * by NumPy outside C; no private RNG or fast-math/reassociation is used. */
void gie_step(int64_t n, const double *noise, const double *v, double *x,
              double *record, double *forward) {
    const double h=v[0], wm=v[1], gamma=v[2], c=v[3], gf=v[4], wf=v[5];
    const double thermal=v[6], ba=v[7], ct=v[8], st=v[9], kq=v[10], kp=v[11];
    double q=x[0], p=x[1], j=x[2], iprev=x[3], qf=x[4], pf=x[5];
    for (int64_t i=0; i<n; i++) {
        const double ep=noise[3*i], ex=noise[3*i+1], ey=noise[3*i+2];
        const double fb=-(gf*wf/c)*iprev+(gf*wf*wf/c)*j;
        p=p+(-wm*q-gamma*p+fb)*h+thermal*ep-ba*ex;
        q=q+wm*p*h;
        const double current=c*q+(-ct*ex+st*ey)/sqrt(h);
        j=j+h*(current-wf*j);
        const double innovation=current-c*qf;
        const double qnext=qf+h*(wm*pf+kq*innovation);
        pf=pf+h*(-wm*qf-gamma*pf+kp*innovation+fb);
        qf=qnext;
        iprev=current;
        record[i]=current;
        forward[2*i]=qf;
        forward[2*i+1]=pf;
    }
    x[0]=q; x[1]=p; x[2]=j; x[3]=iprev; x[4]=qf; x[5]=pf;
}
