/* Discrete shooting objective and adjoint for the diagnostic reference. */
#include <math.h>
#include <stdlib.h>

typedef struct { double p, v; } state;

static state add(state x, double scale, state y) {
    return (state){x.p + scale*y.p, x.v + scale*y.v};
}

static state field(state x, double u, double mu) {
    return (state){x.v, mu*(1-x.p*x.p)*x.v - x.p + u};
}

static state step(state x, double u, double dt, double mu) {
    state a=field(x,u,mu);
    state b=field(add(x,dt/2,a),u,mu);
    state c=field(add(x,dt/2,b),u,mu);
    state d=field(add(x,dt,c),u,mu);
    return add(x,dt/6,(state){a.p+2*b.p+2*c.p+d.p,a.v+2*b.v+2*c.v+d.v});
}

double reference_cost(int n, const double *v, const double *initial,
                      double dt, double mu, const double *gain, double *g,
                      double *states, double *actions) {
    state x = {initial[0],initial[1]};
    double cost = 0;
    states[0]=x.p;
    states[1]=x.v;
    for (int i=0;i<n;i++) {
        double z=tanh(v[i]-(gain[0]*x.p+gain[1]*x.v)/4);
        double u=4*z;
        actions[i]=u;
        cost += dt*(2*(x.p*x.p+x.v*x.v)+u*u);
        x=step(x,u,dt,mu);
        states[2*i+2]=x.p;
        states[2*i+3]=x.v;
    }

    const double eps=1e-5;
    state lambda={0,0};
    for (int i=n-1;i>=0;i--) {
        x=(state){states[2*i],states[2*i+1]};
        double u=actions[i];
        state plus=step(x,u+eps,dt,mu);
        state minus=step(x,u-eps,dt,mu);
        double du=2*dt*u+(lambda.p*(plus.p-minus.p)+lambda.v*(plus.v-minus.v))/(2*eps);
        g[i]=du*4*(1-u*u/16);
        plus=step(add(x,eps,(state){1,0}),u,dt,mu);
        minus=step(add(x,-eps,(state){1,0}),u,dt,mu);
        double p=4*dt*x.p+(lambda.p*(plus.p-minus.p)+lambda.v*(plus.v-minus.v))/(2*eps);
        plus=step(add(x,eps,(state){0,1}),u,dt,mu);
        minus=step(add(x,-eps,(state){0,1}),u,dt,mu);
        double velocity=4*dt*x.v+(lambda.p*(plus.p-minus.p)+lambda.v*(plus.v-minus.v))/(2*eps);
        lambda=(state){p-g[i]*gain[0]/4, velocity-g[i]*gain[1]/4};
    }
    return cost;
}
