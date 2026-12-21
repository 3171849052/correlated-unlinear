#include <cuda_runtime.h>
// One thread per coordinate. Output order 3,5,4,6,11,2,1 or 7,9,8,10,12.
__global__ void replay(const double *G,const double *M,const double *I,const double *P,double *Y,int T,int N,bool trace){
 int j=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.y;
 if(j>=N)return;
 double d=P[2*T+b],v[3]={},h[3]={},m[5]={},r[7]={};
 Y+=(b?7+5*(b-1):0)*N*T;
 for(int t=0;t<T;t++){
  int i=t*N+j;
  double x=M[i],y=I[i],g=G[i],a=P[t],c=P[T+t];
  double z[5]={x,y,x,y,x};
  if(b){
   z[0]*=h[0]+d; z[1]*=h[0]+d;
   z[2]*=h[1]+d; z[3]*=h[2]+d; z[4]*=h[2]+d;
  }
  double u[3]={g,g+z[2],g+z[3]};
  #pragma unroll
  for(int k=0;k<3;k++){
   v[k]=.999*v[k]+(1.-.999)*u[k]*u[k];
   h[k]=sqrt(v[k]/c);
  }
  #pragma unroll
  for(int k=0;k<5;k++){
   int l=k<2?0:k==2?1:2;
   m[k]=.9*m[k]+(1.-.9)*z[k];
   double w=b?m[k]:m[k%2];
   if(!b&&k==4)w=m[0];
   r[k]+=w/a/(h[l]+1e-8);
   Y[k*N*T+i]=r[k];
   if(trace){
    Y[(27+k)*N*T+i]=z[k];
    Y[(54+k)*N*T+i]=w;
    Y[(81+k)*N*T+i]=v[l];
   }
  }
  if(!b){
   r[5]+=m[0]/a;r[6]+=m[1]/a;
   Y[5*N*T+i]=r[5];Y[6*N*T+i]=r[6];
  }
 }
}
extern "C" void launch(double*g,double*x,double*y,double*p,double*out,int T,int N,int trace,cudaStream_t stream){
 replay<<<dim3((N+63)/64,5),64,0,stream>>>(g,x,y,p,out,T,N,trace);
}
