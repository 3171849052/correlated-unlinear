#include <cuda_runtime.h>

// One independent optimizer per (configuration, coordinate).
__global__ void replay(const double *G, const double *M, const double *I,
                       const double *P, double *Y, int N, bool trace) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (j >= N) return;
    const int starts[] = {0, 10, 50, 235, 470};
    double m=0, v=0, h=0, r[5]={};
    int stride = (2760 + (trace ? 3*705 : 0))*N;
    Y += b*stride;
    for (int t=0; t<705; ++t) {
        int i=t*N+j;
        double z=(b%2 ? M : I)[i];
        if (b>=4) z *= h + P[1410+b/2-2];
        m=.9*m+(1.-.9)*z;
        double w=m/P[t];
        if (b>=2) {
            double u=G[i]+z;
            v=.999*v+(1.-.999)*u*u;
            h=sqrt(v/P[705+t]);
            w/=h+1e-8;
        }
        int offset=0;
        #pragma unroll
        for (int k=0; k<5; ++k) {
            if (t>=starts[k]) {
                r[k]+=w;
                Y[(offset+t-starts[k])*N+j]=r[k];
            }
            offset+=705-starts[k];
        }
        if (trace) {
            Y[2760*N+i]=z;
            Y[3465*N+i]=m;
            Y[4170*N+i]=v;
        }
    }
}
extern "C" int launch(double*g,double*x,double*y,double*p,double*out,int N,int trace,cudaStream_t stream){
    replay<<<dim3((N+63)/64,14),64,0,stream>>>(g,x,y,p,out,N,trace);
    return cudaGetLastError();
}
