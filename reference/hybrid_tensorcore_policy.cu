// Hybrid rollout: CUDA-core sim megakernel + tensor-core policy GEMM (cuBLAS / cuBLASLt).
// Policy: MLP  OBS -> H -> H -> ACT (2 hidden layers; the H->H GEMM is the tensor-core workhorse).
// One shared policy over N worlds. Per control step: GEMMs (tensor cores) -> sim_kernel runs
// ctrl_every physics substeps on CUDA cores. State/obs/act live in global between control steps.
// Measures rollout throughput (env-steps/s) vs the fused-in-kernel es_h* approach.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#ifndef OBS
#define OBS 12
#endif
#ifndef ACT
#define ACT 4
#endif
#ifndef HID
#define HID 256
#endif

__constant__ float kR[3]={70000.f,70000.f,60000.f}, kw[3]={20000.f,20000.f,12000.f};
__constant__ float ki_m[3]={0.f,0.f,500.f}, kd_om[3]={200.f,200.f,0.f};
__constant__ float ierr_max[3]={1.f,1.f,1500.f}, tpwm_max[3]={32000.f,32000.f,32000.f};
__constant__ float L_ARM=0.03253f, THRUST_MAX=0.12f, THRUST_MIN=0.01281758f;
__constant__ float PWM_MAX=65535.f, PWM_MIN=7000.f, T2TQ=0.00735086f;
__constant__ float MASS=0.0319f, PROP_I=3.452e-8f, GZ=-9.81f;
__constant__ float Jx=1.68e-5f,Jy=1.68e-5f,Jz=2.98e-5f, Jix=59523.81f,Jiy=59523.81f,Jiz=33557.047f;
__constant__ float A_T=0.f,B_T=-5.3821964e-7f,C_T=2.4582930e-10f;
__constant__ float A_Q=0.f,B_Q=1.4104541e-9f,C_Q=1.4592584e-12f;
__constant__ float DRAGx=-0.01471782f,DRAGy=-0.01471782f,DRAGz=-0.01277641f;
__constant__ float RD0=7.3556237f,RD1=0.f,RD2=0.f,RD3=2.4443862e-4f, RPM2RAD=0.10471976f;
#define HOVER_RV 18958.0f
#define HOVER_TH 0.31294f

__device__ __forceinline__ float clampf(float v,float lo,float hi){return fminf(fmaxf(v,lo),hi);}
__device__ __forceinline__ void quat2mat(float x,float y,float z,float w,float R[3][3]){
    R[0][0]=1-2*(y*y+z*z);R[0][1]=2*(x*y-z*w);  R[0][2]=2*(x*z+y*w);
    R[1][0]=2*(x*y+z*w);  R[1][1]=1-2*(x*x+z*z);R[1][2]=2*(y*z-x*w);
    R[2][0]=2*(x*z-y*w);  R[2][1]=2*(y*z+x*w);  R[2][2]=1-2*(x*x+y*y);
}
__device__ __forceinline__ void euler2mat(float a,float b,float c,float R[3][3]){
    float ca=cosf(a),sa=sinf(a),cb=cosf(b),sb=sinf(b),cc=cosf(c),sc=sinf(c);
    R[0][0]=cc*cb;R[0][1]=cc*sb*sa-sc*ca;R[0][2]=cc*sb*ca+sc*sa;
    R[1][0]=sc*cb;R[1][1]=sc*sb*sa+cc*ca;R[1][2]=sc*sb*ca-cc*sa;
    R[2][0]=-sb; R[2][1]=cb*sa;          R[2][2]=cb*ca;
}
struct St{float px,py,pz,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz,r0,r1,r2,r3,ie0,ie1,ie2,la0,la1,la2;};
__device__ void step_world(St& s,float cr,float cp,float cyaw,float cth){
    constexpr float M[3][4]={{-1.f,-1.f,1.f,1.f},{-1.f,1.f,1.f,-1.f},{-1.f,1.f,-1.f,1.f}};
    const float dt=1.0f/500.0f;
    float Ra[3][3],Rd[3][3];
    float qn=rsqrtf(s.qx*s.qx+s.qy*s.qy+s.qz*s.qz+s.qw*s.qw);
    s.qx*=qn;s.qy*=qn;s.qz*=qn;s.qw*=qn;
    quat2mat(s.qx,s.qy,s.qz,s.qw,Ra); euler2mat(cr,cp,cyaw,Rd);
    float Rdl[3][3];
    for(int a=0;a<3;a++)for(int b=0;b<3;b++){float ac=0;for(int t=0;t<3;t++)ac+=Rd[t][a]*Ra[t][b];Rdl[a][b]=ac;}
    float eR0=Rdl[2][1]-Rdl[1][2],eR1=Rdl[0][2]-Rdl[2][0],eR2=Rdl[1][0]-Rdl[0][1];
    float dd0=-(s.wx-s.la0)/dt,dd1=-(s.wy-s.la1)/dt;
    s.ie0=clampf(s.ie0-eR0*dt,-ierr_max[0],ierr_max[0]);s.ie1=clampf(s.ie1-eR1*dt,-ierr_max[1],ierr_max[1]);s.ie2=clampf(s.ie2-eR2*dt,-ierr_max[2],ierr_max[2]);
    float tp0=clampf(-kR[0]*eR0+kw[0]*(-s.wx)+ki_m[0]*s.ie0+kd_om[0]*dd0,-tpwm_max[0],tpwm_max[0]);
    float tp1=clampf(-kR[1]*eR1+kw[1]*(-s.wy)+ki_m[1]*s.ie1+kd_om[1]*dd1,-tpwm_max[1],tpwm_max[1]);
    float tp2=clampf(-kR[2]*eR2+kw[2]*(-s.wz)+ki_m[2]*s.ie2,-tpwm_max[2],tpwm_max[2]);
    if(!(cth>0.f)){tp0=tp1=tp2=0.f;}
    float fpwm=(cth/4.f)/THRUST_MAX*PWM_MAX, tpp0=tp0*0.5f,tpp1=tp1*0.5f,tpp2=tp2;
    float mf[4];
    for(int m=0;m<4;m++){float v=clampf(fpwm+tpp0*M[0][m]+tpp1*M[1][m]+tpp2*M[2][m],PWM_MIN,PWM_MAX);mf[m]=v/PWM_MAX*THRUST_MAX;}
    float td0=(M[0][0]*mf[0]+M[0][1]*mf[1]+M[0][2]*mf[2]+M[0][3]*mf[3])*L_ARM;
    float td1=(M[1][0]*mf[0]+M[1][1]*mf[1]+M[1][2]*mf[2]+M[1][3]*mf[3])*L_ARM;
    float td2=(M[2][0]*mf[0]+M[2][1]*mf[1]+M[2][2]*mf[2]+M[2][3]*mf[3])*T2TQ;
    float fdes=mf[0]+mf[1]+mf[2]+mf[3], tfi0=td0/L_ARM,tfi1=td1/L_ARM,tfi2=td2/T2TQ;
    float cmdrv[4];
    for(int m=0;m<4;m++){float tf=tfi0*M[0][m]+tfi1*M[1][m]+tfi2*M[2][m];float mfo=clampf((tf+fdes)/4.f,THRUST_MIN,THRUST_MAX);cmdrv[m]=(-B_T+sqrtf(B_T*B_T-4.f*C_T*(A_T-mfo)))/(2.f*C_T);}
    float rv[4]={s.r0,s.r1,s.r2,s.r3},rvd[4];
    for(int m=0;m<4;m++){float d=cmdrv[m]-rv[m],d2=cmdrv[m]*cmdrv[m]-rv[m]*rv[m];rvd[m]=(cmdrv[m]>rv[m])?(RD0*d+RD1*d2):(RD2*d+RD3*d2);}
    float fm[4],tm[4];
    for(int m=0;m<4;m++){fm[m]=A_T+B_T*rv[m]+C_T*rv[m]*rv[m];tm[m]=A_Q+B_Q*rv[m]+C_Q*rv[m]*rv[m];}
    float Ftot=fm[0]+fm[1]+fm[2]+fm[3];
    #define Rbw Ra
    float fwx=Rbw[0][2]*Ftot,fwy=Rbw[1][2]*Ftot,fwz=Rbw[2][2]*Ftot;
    float vbx=Rbw[0][0]*s.vx+Rbw[1][0]*s.vy+Rbw[2][0]*s.vz,vby=Rbw[0][1]*s.vx+Rbw[1][1]*s.vy+Rbw[2][1]*s.vz,vbz=Rbw[0][2]*s.vx+Rbw[1][2]*s.vy+Rbw[2][2]*s.vz;
    float dbx=DRAGx*vbx,dby=DRAGy*vby,dbz=DRAGz*vbz;
    float fdx=Rbw[0][0]*dbx+Rbw[0][1]*dby+Rbw[0][2]*dbz,fdy=Rbw[1][0]*dbx+Rbw[1][1]*dby+Rbw[1][2]*dbz,fdz=Rbw[2][0]*dbx+Rbw[2][1]*dby+Rbw[2][2]*dbz;
    float tt0=(M[0][0]*fm[0]+M[0][1]*fm[1]+M[0][2]*fm[2]+M[0][3]*fm[3])*L_ARM;
    float tt1=(M[1][0]*fm[0]+M[1][1]*fm[1]+M[1][2]*fm[2]+M[1][3]*fm[3])*L_ARM;
    float tdz=(M[2][0]*tm[0]+M[2][1]*tm[1]+M[2][2]*tm[2]+M[2][3]*tm[3]);
    float s_rv=0,s_rvd=0;for(int m=0;m<4;m++){s_rv+=M[2][m]*rv[m]*RPM2RAD;s_rvd+=M[2][m]*rvd[m]*RPM2RAD;}
    float tx=tt0+PROP_I*(-s.wy*s_rv),ty=tt1+PROP_I*(-s.wx*s_rv),tz=tdz+PROP_I*s_rvd;
    float ax=(fwx+fdx)/MASS,ay=(fwy+fdy)/MASS,az=(fwz+fdz+GZ*MASS)/MASS;
    float Jwx=Jx*s.wx,Jwy=Jy*s.wy,Jwz=Jz*s.wz;
    tx-=s.wy*Jwz-s.wz*Jwy;ty-=s.wz*Jwx-s.wx*Jwz;tz-=s.wx*Jwy-s.wy*Jwx;
    float awx=Jix*tx,awy=Jiy*ty,awz=Jiz*tz;
    float nla0=s.wx,nla1=s.wy,nla2=s.wz;
    s.px+=s.vx*dt;s.py+=s.vy*dt;s.pz+=s.vz*dt;
    float vqx=s.wx*dt,vqy=s.wy*dt,vqz=s.wz*dt,n2=vqx*vqx+vqy*vqy+vqz*vqz;
    float sc=0.5f-n2*(1.f/48.f),dw=1.f-n2*0.125f;
    float dqx=vqx*sc,dqy=vqy*sc,dqz=vqz*sc;
    float nqw=s.qw*dw-s.qx*dqx-s.qy*dqy-s.qz*dqz,nqx=s.qw*dqx+s.qx*dw+s.qy*dqz-s.qz*dqy,nqy=s.qw*dqy-s.qx*dqz+s.qy*dw+s.qz*dqx,nqz=s.qw*dqz+s.qx*dqy-s.qy*dqx+s.qz*dw;
    s.qx=nqx;s.qy=nqy;s.qz=nqz;s.qw=nqw;
    s.vx+=ax*dt;s.vy+=ay*dt;s.vz+=az*dt;s.wx+=awx*dt;s.wy+=awy*dt;s.wz+=awz*dt;
    s.r0+=rvd[0]*dt;s.r1+=rvd[1]*dt;s.r2+=rvd[2]*dt;s.r3+=rvd[3]*dt;s.la0=nla0;s.la1=nla1;s.la2=nla2;
    if(s.pz<-0.001f){s.pz=-0.001f;s.vx=0.f;s.vy=0.f;s.vz=0.f;}
    #undef Rbw
}
__device__ __forceinline__ float hashf(unsigned x){x=(x^61u)^(x>>16);x*=9u;x^=x>>4;x*=0x27d4eb2du;x^=x>>15;return (x&0xffffff)/16777215.0f;}

__global__ void init_kernel(St* S,float* tgt,int N){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return;
    St s; s.px=0;s.py=0;s.pz=1.f;s.qx=s.qy=s.qz=0;s.qw=1;s.vx=s.vy=s.vz=0;s.wx=s.wy=s.wz=0;
    s.r0=s.r1=s.r2=s.r3=HOVER_RV;s.ie0=s.ie1=s.ie2=0;s.la0=s.la1=s.la2=0; S[i]=s;
    tgt[i*3+0]=(hashf(i*131u+1u)-0.5f)*1.2f; tgt[i*3+1]=(hashf(i*131u+2u)-0.5f)*1.2f; tgt[i*3+2]=1.f+(hashf(i*131u+3u)-0.5f);
}
// compute obs from state, write to obs[N][OBS]
__global__ void obs_kernel(const St* S,const float* tgt,float* obs,int N){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return; St s=S[i];
    float R[3][3];quat2mat(s.qx,s.qy,s.qz,s.qw,R); float* o=obs+(size_t)i*OBS;
    o[0]=tgt[i*3+0]-s.px;o[1]=tgt[i*3+1]-s.py;o[2]=tgt[i*3+2]-s.pz;
    o[3]=s.vx*0.5f;o[4]=s.vy*0.5f;o[5]=s.vz*0.5f;o[6]=R[0][2];o[7]=R[1][2];o[8]=R[2][2];
    o[9]=s.wx*0.2f;o[10]=s.wy*0.2f;o[11]=s.wz*0.2f;
}
// bias + tanh in place on M[N][D] (row-major), bias[D]
__global__ void bias_tanh(float* X,const float* b,int N,int D){
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x; if(i>=(size_t)N*D)return;
    X[i]=tanhf(b?(X[i]+b[i%D]):X[i]);
}
// sim: run ctrl_every substeps with held action act[N][ACT], accumulate reward, write new obs
__global__ void sim_kernel(St* S,const float* act,const float* tgt,float* rew,float* obs,int N,int ce){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N)return; St s=S[i];
    const float* a=act+(size_t)i*ACT;
    float cr=tanhf(a[0])*0.4f,cp=tanhf(a[1])*0.4f,cyaw=(ACT>2?tanhf(a[2])*0.2f:0.f),cth=HOVER_TH+(ACT>3?tanhf(a[3]):0.f)*0.25f;
    if(cth<0.01f)cth=0.01f;
    float tx=tgt[i*3+0],ty=tgt[i*3+1],tz=tgt[i*3+2],r=0;
    for(int k=0;k<ce;k++){step_world(s,cr,cp,cyaw,cth);float dx=tx-s.px,dy=ty-s.py,dz=tz-s.pz;r+=-sqrtf(dx*dx+dy*dy+dz*dz);}
    rew[i]+=r; S[i]=s;
    float R[3][3];quat2mat(s.qx,s.qy,s.qz,s.qw,R);float* o=obs+(size_t)i*OBS;
    o[0]=tx-s.px;o[1]=ty-s.py;o[2]=tz-s.pz;o[3]=s.vx*0.5f;o[4]=s.vy*0.5f;o[5]=s.vz*0.5f;
    o[6]=R[0][2];o[7]=R[1][2];o[8]=R[2][2];o[9]=s.wx*0.2f;o[10]=s.wy*0.2f;o[11]=s.wz*0.2f;
}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define CK(x) do{cudaError_t e=(x); if(e){printf("cuda err %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CB(x) do{cublasStatus_t e=(x); if(e){printf("cublas err %s:%d %d\n",__FILE__,__LINE__,(int)e);exit(1);}}while(0)

// row-major C[m x n] = A[m x k] @ B[k x n] via cublas (col-major): swap operands, compute C^T.
static cublasHandle_t H;
void gemm_rm(const float* A,const float* B,float* C,int m,int n,int k){
    float al=1,be=0;
    CB(cublasGemmEx(H,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&al,B,CUDA_R_32F,n,A,CUDA_R_32F,k,&be,C,CUDA_R_32F,n,
                    CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ---- cuBLASLt path: persistent plan per GEMM shape; col-major D[n x m]=W[n x k]@Act[k x m] ----
static cublasLtHandle_t LT; static void* LTWS=nullptr; static size_t LTWS_SZ=64*1024*1024;
static cudaStream_t STREAM;
struct LtPlan{cublasLtMatmulDesc_t op;cublasLtMatrixLayout_t Ad,Bd,Dd;cublasLtMatmulAlgo_t algo;bool have_algo;};
LtPlan lt_make(int m,int n,int k,const float* bias){
    LtPlan p{}; cublasLtMatmulDescCreate(&p.op,CUBLAS_COMPUTE_32F_FAST_TF32,CUDA_R_32F);
    cublasOperation_t OPN=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&OPN,sizeof(OPN));
    cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSB,&OPN,sizeof(OPN));
    if(bias){cublasLtEpilogue_t ep=CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep));
        cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias));}
    cublasLtMatrixLayoutCreate(&p.Ad,CUDA_R_32F,n,k,n);
    cublasLtMatrixLayoutCreate(&p.Bd,CUDA_R_32F,k,m,k);
    cublasLtMatrixLayoutCreate(&p.Dd,CUDA_R_32F,n,m,n);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&LTWS_SZ,sizeof(LTWS_SZ));
    cublasLtMatmulHeuristicResult_t hr{}; int ret=0;
    cublasLtMatmulAlgoGetHeuristic(LT,p.op,p.Ad,p.Bd,p.Dd,p.Dd,pref,1,&hr,&ret);
    if(ret>0){p.algo=hr.algo;p.have_algo=true;} cublasLtMatmulPreferenceDestroy(pref);
    return p;
}
void gemm_lt(LtPlan& p,const float* W,const float* Act,float* D){
    float al=1,be=0;
    cublasLtMatmul(LT,p.op,&al,W,p.Ad,Act,p.Bd,&be,D,p.Dd,D,p.Dd,p.have_algo?&p.algo:nullptr,LTWS,LTWS_SZ,STREAM);
}

int main(int argc,char**argv){
    int N  = argc>1?atoi(argv[1]):262144;
    int T  = argc>2?atoi(argv[2]):300;
    int ce = argc>3?atoi(argv[3]):10;
    int reps=argc>4?atoi(argv[4]):20;
    int mode=argc>5?atoi(argv[5]):0;
    int usegraph=argc>6?atoi(argv[6]):0;
    int H1=HID,H2=HID;
    printf("HYBRID %s: N=%d HID=%d (OBS->%d->%d->ACT) ctrl_every=%d T=%d\n",mode?"cuBLASLt":"cuBLAS",N,HID,H1,H2,ce,T);
    St* dS; float *dtgt,*drew,*dobs,*dh1,*dh2,*dact;
    CK(cudaMalloc(&dS,(size_t)N*sizeof(St))); CK(cudaMalloc(&dtgt,(size_t)N*3*4));
    CK(cudaMalloc(&drew,(size_t)N*4)); CK(cudaMalloc(&dobs,(size_t)N*OBS*4));
    CK(cudaMalloc(&dh1,(size_t)N*H1*4)); CK(cudaMalloc(&dh2,(size_t)N*H2*4)); CK(cudaMalloc(&dact,(size_t)N*ACT*4));
    // weights (random)
    std::mt19937 rng(0); std::normal_distribution<float> nd(0,0.1f);
    auto mkw=[&](int rows,int cols){std::vector<float> w((size_t)rows*cols);for(auto&x:w)x=nd(rng);return w;};
    auto W1=mkw(OBS,H1),b1v=mkw(1,H1),W2=mkw(H1,H2),b2v=mkw(1,H2),W3=mkw(H2,ACT),b3v=mkw(1,ACT);
    float *dW1,*db1,*dW2,*db2,*dW3,*db3;
    CK(cudaMalloc(&dW1,W1.size()*4));CK(cudaMalloc(&db1,b1v.size()*4));CK(cudaMalloc(&dW2,W2.size()*4));
    CK(cudaMalloc(&db2,b2v.size()*4));CK(cudaMalloc(&dW3,W3.size()*4));CK(cudaMalloc(&db3,b3v.size()*4));
    CK(cudaMemcpy(dW1,W1.data(),W1.size()*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(db1,b1v.data(),b1v.size()*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW2,W2.data(),W2.size()*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(db2,b2v.data(),b2v.size()*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW3,W3.data(),W3.size()*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(db3,b3v.data(),b3v.size()*4,cudaMemcpyHostToDevice));
    CB(cublasCreate(&H)); CB(cublasSetMathMode(H,CUBLAS_TF32_TENSOR_OP_MATH));
    cublasLtCreate(&LT); CK(cudaMalloc(&LTWS,LTWS_SZ));
    CK(cudaStreamCreate(&STREAM)); CB(cublasSetStream(H,STREAM));
    LtPlan p1=lt_make(N,H1,OBS,db1), p2=lt_make(N,H2,H1,db2), p3=lt_make(N,ACT,H2,nullptr);
    int TB=256,GR=(N+TB-1)/TB;
    // one episode (T/ce control steps) on STREAM; obs must be primed before first call
    auto control_loop=[&](){
        for(int t=0;t<T;t+=ce){
            if(mode==0){
                gemm_rm(dobs,dW1,dh1,N,H1,OBS); bias_tanh<<<(N*H1+255)/256,256,0,STREAM>>>(dh1,db1,N,H1);
                gemm_rm(dh1,dW2,dh2,N,H2,H1);   bias_tanh<<<(N*H2+255)/256,256,0,STREAM>>>(dh2,db2,N,H2);
                gemm_rm(dh2,dW3,dact,N,ACT,H2);
            } else {
                gemm_lt(p1,dW1,dobs,dh1); bias_tanh<<<(N*H1+255)/256,256,0,STREAM>>>(dh1,nullptr,N,H1);
                gemm_lt(p2,dW2,dh1,dh2);  bias_tanh<<<(N*H2+255)/256,256,0,STREAM>>>(dh2,nullptr,N,H2);
                gemm_lt(p3,dW3,dh2,dact);
            }
            sim_kernel<<<GR,TB,0,STREAM>>>(dS,dact,dtgt,drew,dobs,N,ce);
        }
    };
    init_kernel<<<GR,TB,0,STREAM>>>(dS,dtgt,N); CK(cudaMemsetAsync(drew,0,(size_t)N*4,STREAM));
    obs_kernel<<<GR,TB,0,STREAM>>>(dS,dtgt,dobs,N);
    control_loop(); CK(cudaStreamSynchronize(STREAM)); // warm (lets cuBLAS pick algos/alloc)
    cudaGraphExec_t gexec=nullptr;
    if(usegraph){
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(STREAM,cudaStreamCaptureModeThreadLocal));
        control_loop();
        CK(cudaStreamEndCapture(STREAM,&g));
        CK(cudaGraphInstantiate(&gexec,g,0));
    }
    double t0=now();
    for(int r=0;r<reps;r++){ if(usegraph) CK(cudaGraphLaunch(gexec,STREAM)); else control_loop(); }
    CK(cudaStreamSynchronize(STREAM));
    double el=now()-t0;
    double steps=(double)reps*N*T;
    printf("  throughput: %.3e env-steps/s (%.2f G/s) | %d rollouts of %d worlds x %d steps in %.3fs\n",
           steps/el, steps/el/1e9, reps, N, T, el);
    std::vector<float> hr(N); CK(cudaMemcpy(hr.data(),drew,N*4,cudaMemcpyDeviceToHost));
    double mr=0;for(int i=0;i<N;i++)mr+=hr[i]; printf("  mean return (random policy): %.3f (sanity, finite)\n",mr/N/T);
    return 0;
}
