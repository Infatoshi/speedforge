// Fused Evolution Strategies on the crazyflow megakernel.
// Goal: DroneReachPos -- fly from hover to a random target, reward = -mean distance.
// One block = one policy (perturbed params in shared mem); one thread = one episode.
// Each thread runs the whole episode in registers: policy(obs)->attitude cmd held for
// CTRL_EVERY physics steps -> Mellinger+first-principles step -> accumulate reward.
// OpenAI-ES (antithetic, rank-normalized) update on the host.
//
// Compile-time policy:  -DOBS=12 -DACT=4 -DHID=H   (HID=0 -> linear)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <time.h>
#include <cuda_runtime.h>

#ifndef OBS
#define OBS 12
#endif
#ifndef ACT
#define ACT 4
#endif
#ifndef HID
#define HID 0
#endif
#if HID>0
#define NPARAM (HID*OBS + HID + ACT*HID + ACT)
#else
#define NPARAM (ACT*OBS + ACT)
#endif

// ---- cf2x_L250 constants ----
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

// one physics step with held attitude cmd (cr,cp,cyaw,cth). Mellinger ctrl + first-principles.
__device__ void step_world(St& s,float cr,float cp,float cyaw,float cth){
    constexpr float M[3][4]={{-1.f,-1.f,1.f,1.f},{-1.f,1.f,1.f,-1.f},{-1.f,1.f,-1.f,1.f}};
    const float dt=1.0f/500.0f;
    float Ra[3][3],Rd[3][3];
    float qn=rsqrtf(s.qx*s.qx+s.qy*s.qy+s.qz*s.qz+s.qw*s.qw);
    s.qx*=qn;s.qy*=qn;s.qz*=qn;s.qw*=qn;
    quat2mat(s.qx,s.qy,s.qz,s.qw,Ra);
    euler2mat(cr,cp,cyaw,Rd);
    float Rdl[3][3];
    for(int a=0;a<3;a++)for(int b=0;b<3;b++){float acc=0;for(int t=0;t<3;t++)acc+=Rd[t][a]*Ra[t][b];Rdl[a][b]=acc;}
    float eR0=Rdl[2][1]-Rdl[1][2],eR1=Rdl[0][2]-Rdl[2][0],eR2=Rdl[1][0]-Rdl[0][1];
    float ew0=-s.wx,ew1=-s.wy,ew2=-s.wz;
    float dd0=-(s.wx-s.la0)/dt,dd1=-(s.wy-s.la1)/dt;
    s.ie0=clampf(s.ie0-eR0*dt,-ierr_max[0],ierr_max[0]);
    s.ie1=clampf(s.ie1-eR1*dt,-ierr_max[1],ierr_max[1]);
    s.ie2=clampf(s.ie2-eR2*dt,-ierr_max[2],ierr_max[2]);
    float tp0=-kR[0]*eR0+kw[0]*ew0+ki_m[0]*s.ie0+kd_om[0]*dd0;
    float tp1=-kR[1]*eR1+kw[1]*ew1+ki_m[1]*s.ie1+kd_om[1]*dd1;
    float tp2=-kR[2]*eR2+kw[2]*ew2+ki_m[2]*s.ie2;
    tp0=clampf(tp0,-tpwm_max[0],tpwm_max[0]);tp1=clampf(tp1,-tpwm_max[1],tpwm_max[1]);tp2=clampf(tp2,-tpwm_max[2],tpwm_max[2]);
    if(!(cth>0.f)){tp0=tp1=tp2=0.f;}
    float fpwm=(cth/4.f)/THRUST_MAX*PWM_MAX;
    float tpp0=tp0*0.5f,tpp1=tp1*0.5f,tpp2=tp2;
    float mf[4];
    for(int m=0;m<4;m++){float v=fpwm+tpp0*M[0][m]+tpp1*M[1][m]+tpp2*M[2][m];v=clampf(v,PWM_MIN,PWM_MAX);mf[m]=v/PWM_MAX*THRUST_MAX;}
    float td0=(M[0][0]*mf[0]+M[0][1]*mf[1]+M[0][2]*mf[2]+M[0][3]*mf[3])*L_ARM;
    float td1=(M[1][0]*mf[0]+M[1][1]*mf[1]+M[1][2]*mf[2]+M[1][3]*mf[3])*L_ARM;
    float td2=(M[2][0]*mf[0]+M[2][1]*mf[1]+M[2][2]*mf[2]+M[2][3]*mf[3])*T2TQ;
    float fdes=mf[0]+mf[1]+mf[2]+mf[3];
    float tfi0=td0/L_ARM,tfi1=td1/L_ARM,tfi2=td2/T2TQ;
    float cmdrv[4];
    for(int m=0;m<4;m++){float tf=tfi0*M[0][m]+tfi1*M[1][m]+tfi2*M[2][m];float mforce=clampf((tf+fdes)/4.f,THRUST_MIN,THRUST_MAX);
        cmdrv[m]=(-B_T+sqrtf(B_T*B_T-4.f*C_T*(A_T-mforce)))/(2.f*C_T);}
    float rv[4]={s.r0,s.r1,s.r2,s.r3},rvd[4];
    for(int m=0;m<4;m++){float d=cmdrv[m]-rv[m],d2=cmdrv[m]*cmdrv[m]-rv[m]*rv[m];rvd[m]=(cmdrv[m]>rv[m])?(RD0*d+RD1*d2):(RD2*d+RD3*d2);}
    float fm[4],tm[4];
    for(int m=0;m<4;m++){fm[m]=A_T+B_T*rv[m]+C_T*rv[m]*rv[m];tm[m]=A_Q+B_Q*rv[m]+C_Q*rv[m]*rv[m];}
    float Ftot=fm[0]+fm[1]+fm[2]+fm[3];
    #define Rbw Ra
    float fwx=Rbw[0][2]*Ftot,fwy=Rbw[1][2]*Ftot,fwz=Rbw[2][2]*Ftot;
    float vbx=Rbw[0][0]*s.vx+Rbw[1][0]*s.vy+Rbw[2][0]*s.vz;
    float vby=Rbw[0][1]*s.vx+Rbw[1][1]*s.vy+Rbw[2][1]*s.vz;
    float vbz=Rbw[0][2]*s.vx+Rbw[1][2]*s.vy+Rbw[2][2]*s.vz;
    float dbx=DRAGx*vbx,dby=DRAGy*vby,dbz=DRAGz*vbz;
    float fdx=Rbw[0][0]*dbx+Rbw[0][1]*dby+Rbw[0][2]*dbz;
    float fdy=Rbw[1][0]*dbx+Rbw[1][1]*dby+Rbw[1][2]*dbz;
    float fdz=Rbw[2][0]*dbx+Rbw[2][1]*dby+Rbw[2][2]*dbz;
    float tt0=(M[0][0]*fm[0]+M[0][1]*fm[1]+M[0][2]*fm[2]+M[0][3]*fm[3])*L_ARM;
    float tt1=(M[1][0]*fm[0]+M[1][1]*fm[1]+M[1][2]*fm[2]+M[1][3]*fm[3])*L_ARM;
    float tdz=(M[2][0]*tm[0]+M[2][1]*tm[1]+M[2][2]*tm[2]+M[2][3]*tm[3]);
    float s_rv=0,s_rvd=0;for(int m=0;m<4;m++){s_rv+=M[2][m]*rv[m]*RPM2RAD;s_rvd+=M[2][m]*rvd[m]*RPM2RAD;}
    float tx=tt0+PROP_I*(-s.wy*s_rv),ty=tt1+PROP_I*(-s.wx*s_rv),tz=tdz+PROP_I*s_rvd;
    float Fx=fwx+fdx,Fy=fwy+fdy,Fz=fwz+fdz+GZ*MASS;
    float ax=Fx/MASS,ay=Fy/MASS,az=Fz/MASS;
    float Jwx=Jx*s.wx,Jwy=Jy*s.wy,Jwz=Jz*s.wz;
    tx-=s.wy*Jwz-s.wz*Jwy;ty-=s.wz*Jwx-s.wx*Jwz;tz-=s.wx*Jwy-s.wy*Jwx;
    float awx=Jix*tx,awy=Jiy*ty,awz=Jiz*tz;
    float nla0=s.wx,nla1=s.wy,nla2=s.wz;
    s.px+=s.vx*dt;s.py+=s.vy*dt;s.pz+=s.vz*dt;
    // small-angle quaternion update (|w*dt| tiny)
    float vqx=s.wx*dt,vqy=s.wy*dt,vqz=s.wz*dt;
    float n2=vqx*vqx+vqy*vqy+vqz*vqz;
    float sc=0.5f-n2*(1.f/48.f);float dw=1.f-n2*0.125f;
    float dqx=vqx*sc,dqy=vqy*sc,dqz=vqz*sc;
    float nqw=s.qw*dw-s.qx*dqx-s.qy*dqy-s.qz*dqz;
    float nqx=s.qw*dqx+s.qx*dw+s.qy*dqz-s.qz*dqy;
    float nqy=s.qw*dqy-s.qx*dqz+s.qy*dw+s.qz*dqx;
    float nqz=s.qw*dqz+s.qx*dqy-s.qy*dqx+s.qz*dw;
    s.qx=nqx;s.qy=nqy;s.qz=nqz;s.qw=nqw;
    s.vx+=ax*dt;s.vy+=ay*dt;s.vz+=az*dt;
    s.wx+=awx*dt;s.wy+=awy*dt;s.wz+=awz*dt;
    s.r0+=rvd[0]*dt;s.r1+=rvd[1]*dt;s.r2+=rvd[2]*dt;s.r3+=rvd[3]*dt;
    s.la0=nla0;s.la1=nla1;s.la2=nla2;
    if(s.pz<-0.001f){s.pz=-0.001f;s.vx=0.f;s.vy=0.f;s.vz=0.f;}
    #undef Rbw
}

// deterministic per-(gen,episode) target so all policies face the same tasks (common random numbers)
__device__ __forceinline__ float hashf(unsigned x){x=(x^61u)^(x>>16);x*=9u;x^=x>>4;x*=0x27d4eb2du;x^=x>>15;return (x&0xffffff)/16777215.0f;}
__device__ __forceinline__ unsigned hashu(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}
__device__ __forceinline__ float randn(unsigned s){
    unsigned a=hashu(s), b=hashu(s^0x9e3779b9u);
    float u1=(a>>8)*(1.0f/16777216.0f)+1e-7f, u2=(b>>8)*(1.0f/16777216.0f);
    return sqrtf(-2.0f*logf(u1))*cosf(6.2831853f*u2);
}
// eps(gen,j,k): same value regenerated in eval (perturb) and updatek (gradient) -> no storage
__device__ __forceinline__ float es_eps(unsigned gen,int j,int k){
    unsigned s=gen*0x9e3779b1u; s=(s^(unsigned)j)*0x85ebca77u; s=(s^(unsigned)k)*0xc2b2ae3du; return randn(s);
}

// policy forward: obs -> action in [-1,1]^ACT
__device__ void policy(const float* __restrict__ th, const float* obs, float* act){
#if HID>0
    float hid[HID];
    const float* W1=th; const float* b1=th+HID*OBS; const float* W2=b1+HID; const float* b2=W2+ACT*HID;
    for(int h=0;h<HID;h++){float a=b1[h];const float* w=W1+h*OBS;for(int o=0;o<OBS;o++)a+=w[o]*obs[o];hid[h]=tanhf(a);}
    for(int k=0;k<ACT;k++){float a=b2[k];const float* w=W2+k*HID;for(int h=0;h<HID;h++)a+=w[h]*hid[h];act[k]=tanhf(a);}
#else
    const float* W=th; const float* b=th+ACT*OBS;
    for(int k=0;k<ACT;k++){float a=b[k];const float* w=W+k*OBS;for(int o=0;o<OBS;o++)a+=w[o]*obs[o];act[k]=tanhf(a);}
#endif
}

// eval: grid=P policies, block=E episodes. shared = policy params. writes fitness[P*E].
// GPU-resident ES eval: block=policy p; perturb base theta on-the-fly into shared; reduce -> fitness[p]
__global__ void eval(const float* __restrict__ theta, float* __restrict__ fitness,
                     int P,int E,int T,int ctrl_every,float sigma,unsigned gen){
    extern __shared__ float sh[];          // [NPARAM] perturbed params + [E] reduction
    int p=blockIdx.x; int e=threadIdx.x;
    int jj=p>>1; float sgn=(p&1)?-1.f:1.f;  // antithetic pair
    for(int k=e;k<NPARAM;k+=blockDim.x) sh[k]=theta[k]+sigma*sgn*es_eps(gen,jj,k);
    __syncthreads();
    float tgx=(hashf(e*131u+1u)-0.5f)*1.2f;
    float tgy=(hashf(e*131u+2u)-0.5f)*1.2f;
    float tgz=1.0f+(hashf(e*131u+3u)-0.5f)*1.0f;
    St s; s.px=0;s.py=0;s.pz=1.0f; s.qx=s.qy=s.qz=0;s.qw=1;
    s.vx=s.vy=s.vz=0; s.wx=s.wy=s.wz=0;
    s.r0=s.r1=s.r2=s.r3=HOVER_RV; s.ie0=s.ie1=s.ie2=0; s.la0=s.la1=s.la2=0;
    float ret=0.f; float cr=0,cp=0,cyaw=0,cth=HOVER_TH;
    for(int t=0;t<T;t++){
        if(t%ctrl_every==0){
            float R[3][3]; quat2mat(s.qx,s.qy,s.qz,s.qw,R);
            float obs[OBS];
            obs[0]=tgx-s.px; obs[1]=tgy-s.py; obs[2]=tgz-s.pz;
            obs[3]=s.vx*0.5f; obs[4]=s.vy*0.5f; obs[5]=s.vz*0.5f;
            obs[6]=R[0][2]; obs[7]=R[1][2]; obs[8]=R[2][2];
            obs[9]=s.wx*0.2f; obs[10]=s.wy*0.2f; obs[11]=s.wz*0.2f;
            float act[ACT]; policy(sh,obs,act);
            cr=act[0]*0.4f; cp=act[1]*0.4f; cyaw=(ACT>2?act[2]*0.2f:0.f);
            cth=HOVER_TH+(ACT>3?act[3]:0.f)*0.25f; if(cth<0.01f)cth=0.01f;
        }
        step_world(s,cr,cp,cyaw,cth);
        float dx=tgx-s.px,dy=tgy-s.py,dz=tgz-s.pz;
        ret += -sqrtf(dx*dx+dy*dy+dz*dz);
        if(s.pz<=-0.0005f) ret += -2.0f;
    }
    float* red=sh+NPARAM; red[e]=ret/T; __syncthreads();
    if(e==0){ float sm=0; for(int q=0;q<E;q++) sm+=red[q]; fitness[p]=sm/E; }
}
// centered-rank normalize fitness, on GPU (O(P^2) count, P moderate)
__global__ void rankk(const float* __restrict__ fit, float* __restrict__ rank, int P){
    int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=P) return;
    float fp=fit[p]; int c=0; for(int j=0;j<P;j++) c += (fit[j]<fp)?1:0;
    rank[p]=(float)c/(P-1)-0.5f;
}
// ES gradient + Adam, on GPU. One thread per param dim; regenerate eps(gen,j,k) to form the sum.
__global__ void updatek(float* __restrict__ theta, float* __restrict__ mm, float* __restrict__ vv,
                        const float* __restrict__ rank, int P, float sigma, float lr, unsigned gen){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=NPARAM) return;
    double g=0;
    for(int p=0;p<P;p++){ int jj=p>>1; float sgn=(p&1)?-1.f:1.f; g += (double)rank[p]*sgn*es_eps(gen,jj,k); }
    g/=((double)P*sigma);
    float b1=0.9f,b2=0.999f;
    float mk=b1*mm[k]+(1-b1)*(float)g, vk=b2*vv[k]+(1-b2)*(float)(g*g); mm[k]=mk; vv[k]=vk;
    float mh=mk/(1.f-powf(b1,(float)gen)), vh=vk/(1.f-powf(b2,(float)gen));
    theta[k]+=lr*mh/(sqrtf(vh)+1e-8f);
}

static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}

int main(int argc,char**argv){
    int P  = argc>1?atoi(argv[1]):256;    // population (even, antithetic)
    int E  = argc>2?atoi(argv[2]):64;     // episodes/policy
    int T  = argc>3?atoi(argv[3]):300;    // steps/episode
    int CE = argc>4?atoi(argv[4]):10;     // control every N physics steps
    int GEN= argc>5?atoi(argv[5]):200;    // generations
    float sigma=argc>6?atof(argv[6]):0.05f;
    float lr=argc>7?atof(argv[7]):0.03f;
    int seed=argc>8?atoi(argv[8]):0;
    P&=~1; // even
    int D=NPARAM;
    printf("ES policy: OBS=%d HID=%d ACT=%d  D=%d params | P=%d E=%d T=%d ctrl_every=%d worlds=%d\n",
           OBS,HID,ACT,D,P,E,T,CE,P*E);
    // GPU-resident ES: theta/m/v and fitness/rank all live on device; host only launches 3 kernels/gen.
    float *dtheta,*dm,*dv,*drank,*dfit;
    cudaMalloc(&dtheta,(size_t)D*4); cudaMalloc(&dm,(size_t)D*4); cudaMalloc(&dv,(size_t)D*4);
    cudaMalloc(&drank,(size_t)P*4); cudaMalloc(&dfit,(size_t)P*4);
    cudaMemset(dtheta,0,(size_t)D*4); cudaMemset(dm,0,(size_t)D*4); cudaMemset(dv,0,(size_t)D*4);
    size_t shmem=((size_t)D+E)*sizeof(float);
    std::vector<float> hfit(P);
    double t0=now(); long long total_steps=0;
    for(int g=0; g<GEN; g++){
        float sig = sigma * (float)pow(0.999, g);
        eval<<<P,E,shmem>>>(dtheta,dfit,P,E,T,CE,sig,(unsigned)g+1);
        rankk<<<(P+255)/256,256>>>(dfit,drank,P);
        updatek<<<(D+127)/128,128>>>(dtheta,dm,dv,drank,P,sig,lr,(unsigned)g+1);
        cudaError_t er=cudaGetLastError(); if(er){printf("kernel err: %s\n",cudaGetErrorString(er));return 1;}
        total_steps += (long long)P*E*T;
        if(g%10==0||g==GEN-1){
            cudaMemcpy(hfit.data(),dfit,(size_t)P*4,cudaMemcpyDeviceToHost);
            double mean=0; float mF=-1e30f;
            for(int p=0;p<P;p++){mean+=hfit[p]; if(hfit[p]>mF)mF=hfit[p];}
            mean/=P; double el=now()-t0;
            printf("gen %3d  mean_ret %+.4f  best_ret %+.4f  | %.1fs  %.3e env-steps/s\n",
                   g, mean, mF, el, total_steps/el);
        }
    }
    double el=now()-t0;
    printf("DONE %d gens in %.1fs | total %.3e env-steps | %.3e steps/s sustained-training\n",
           GEN, el, (double)total_steps, total_steps/el);
    return 0;
}
