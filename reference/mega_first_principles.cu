// Fused CUDA megakernel for crazyflow first_principles + Mellinger attitude control.
// One thread per world. Loads state once, runs K steps in registers, writes once.
// Replicates the JAX pipeline: attitude2force_torque -> force_torque2rotor_vel
//                              -> first_principles dynamics -> euler integrate.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// ---- cf2x_L250 constants (identical across all worlds in default config) ----
__constant__ float DT = 1.0f / 500.0f;
// mixing matrix M (3x4), row-major
// controller
__constant__ float kR[3]   = {70000.f,70000.f,60000.f};
__constant__ float kw[3]   = {20000.f,20000.f,12000.f};
__constant__ float ki_m[3] = {0.f,0.f,500.f};
__constant__ float kd_om[3]= {200.f,200.f,0.f};
__constant__ float ierr_max[3] = {1.f,1.f,1500.f};
__constant__ float tpwm_max[3] = {32000.f,32000.f,32000.f};
__constant__ float L_ARM = 0.03253f;
__constant__ float THRUST_MAX = 0.12f;
__constant__ float THRUST_MIN = 0.01281758f;
__constant__ float PWM_MAX = 65535.f;
__constant__ float PWM_MIN = 7000.f;
__constant__ float T2TQ = 0.00735086f;
// physics
__constant__ float MASS = 0.0319f;
__constant__ float PROP_I = 3.452e-8f;
__constant__ float GZ = -9.81f;
__constant__ float Jx = 1.68e-5f, Jy = 1.68e-5f, Jz = 2.98e-5f;
__constant__ float Jix = 59523.81f, Jiy = 59523.81f, Jiz = 33557.047f;
__constant__ float A_T = 0.0f, B_T = -5.3821964e-7f, C_T = 2.4582930e-10f;   // rpm2thrust
__constant__ float A_Q = 0.0f, B_Q = 1.4104541e-9f, C_Q = 1.4592584e-12f;    // rpm2torque
__constant__ float DRAGx = -0.01471782f, DRAGy = -0.01471782f, DRAGz = -0.01277641f;
__constant__ float RD0 = 7.3556237f, RD1 = 0.f, RD2 = 0.f, RD3 = 2.4443862e-4f; // rotor_dyn_coef
__constant__ float RPM2RAD = 6.283185307f / 60.f;

__device__ __forceinline__ float clampf(float v, float lo, float hi){ return fminf(fmaxf(v,lo),hi); }

// scipy R.from_quat([x,y,z,w]).as_matrix() (body->world), assumes normalized
__device__ __forceinline__ void quat2mat(float x,float y,float z,float w,float Rm[3][3]){
    Rm[0][0]=1-2*(y*y+z*z); Rm[0][1]=2*(x*y-z*w);   Rm[0][2]=2*(x*z+y*w);
    Rm[1][0]=2*(x*y+z*w);   Rm[1][1]=1-2*(x*x+z*z); Rm[1][2]=2*(y*z-x*w);
    Rm[2][0]=2*(x*z-y*w);   Rm[2][1]=2*(y*z+x*w);   Rm[2][2]=1-2*(x*x+y*y);
}
// extrinsic xyz euler -> matrix  R = Rz(c) Ry(b) Rx(a)
__device__ __forceinline__ void euler2mat(float a,float b,float c,float Rm[3][3]){
    float ca=cosf(a),sa=sinf(a),cb=cosf(b),sb=sinf(b),cc=cosf(c),sc=sinf(c);
    // Rz(c)*Ry(b)*Rx(a)
    Rm[0][0]=cc*cb;           Rm[0][1]=cc*sb*sa - sc*ca; Rm[0][2]=cc*sb*ca + sc*sa;
    Rm[1][0]=sc*cb;           Rm[1][1]=sc*sb*sa + cc*ca; Rm[1][2]=sc*sb*ca - cc*sa;
    Rm[2][0]=-sb;             Rm[2][1]=cb*sa;            Rm[2][2]=cb*ca;
}
// scipy from_rotvec -> quaternion xyzw (with small-angle series matching scipy)
__device__ __forceinline__ void rotvec2quat(float vx,float vy,float vz,float* qx,float* qy,float* qz,float* qw){
    float n2 = vx*vx+vy*vy+vz*vz; float n = sqrtf(n2);
    float scale;
    if (n < 1e-3f) scale = 0.5f - n2/48.0f + n2*n2/3840.0f; // scipy series
    else scale = sinf(0.5f*n)/n;
    *qx=vx*scale; *qy=vy*scale; *qz=vz*scale; *qw=cosf(0.5f*n);
}
// Hamilton product r = p (x) q, scalar-last xyzw
__device__ __forceinline__ void quat_mul(float px,float py,float pz,float pw,
        float qx,float qy,float qz,float qw,float* rx,float* ry,float* rz,float* rw){
    *rw = pw*qw - px*qx - py*qy - pz*qz;
    *rx = pw*qx + px*qw + py*qz - pz*qy;
    *ry = pw*qy - px*qz + py*qw + pz*qx;
    *rz = pw*qz + px*qy - py*qx + pz*qw;
}

// One thread per world; separate cmd array (W x 4)
__global__ void mega(float* __restrict__ S, const float* __restrict__ CMD, int W, int K){
    constexpr float M[3][4] = {{-1.f,-1.f,1.f,1.f},{-1.f,1.f,1.f,-1.f},{-1.f,1.f,-1.f,1.f}};
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= W) return;
    float* s = S + (size_t)i*23;
    const float* c = CMD + (size_t)i*4;
    float px=s[0],py=s[1],pz=s[2];
    float qx=s[3],qy=s[4],qz=s[5],qw=s[6];
    float vx=s[7],vy=s[8],vz=s[9];
    float wx=s[10],wy=s[11],wz=s[12];
    float r0=s[13],r1=s[14],r2=s[15],r3=s[16];
    float ie0=s[17],ie1=s[18],ie2=s[19];
    float la0=s[20],la1=s[21],la2=s[22];
    float cr=c[0],cp=c[1],cyaw=c[2],cth=c[3];
    const float dt = 1.0f/500.0f;
    // HOIST: command (rpy_des) is constant across the rollout -> R_des computed once,
    // saving 6 transcendentals (3 sin + 3 cos) per step.
    float Rd[3][3]; euler2mat(cr,cp,cyaw,Rd);

    for (int k=0;k<K;k++){
        // ---------- attitude2force_torque ----------
        float Ra[3][3];
        // normalize quat (scipy from_quat normalizes)
        float qn = rsqrtf(qx*qx+qy*qy+qz*qz+qw*qw);
        qx*=qn; qy*=qn; qz*=qn; qw*=qn;
        quat2mat(qx,qy,qz,qw,Ra);
        // R_delta = Rd^T @ Ra
        float Rdl[3][3];
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            float acc=0; for(int t=0;t<3;t++) acc+=Rd[t][a]*Ra[t][b]; Rdl[a][b]=acc;
        }
        float eR0=Rdl[2][1]-Rdl[1][2];
        float eR1=Rdl[0][2]-Rdl[2][0];
        float eR2=Rdl[1][0]-Rdl[0][1];
        float ew0=-wx, ew1=-wy, ew2=-wz;
        float dd0=-(wx-la0)/dt, dd1=-(wy-la1)/dt, dd2=0.f;
        ie0=clampf(ie0-eR0*dt,-ierr_max[0],ierr_max[0]);
        ie1=clampf(ie1-eR1*dt,-ierr_max[1],ierr_max[1]);
        ie2=clampf(ie2-eR2*dt,-ierr_max[2],ierr_max[2]);
        float tp0=-kR[0]*eR0+kw[0]*ew0+ki_m[0]*ie0+kd_om[0]*dd0;
        float tp1=-kR[1]*eR1+kw[1]*ew1+ki_m[1]*ie1+kd_om[1]*dd1;
        float tp2=-kR[2]*eR2+kw[2]*ew2+ki_m[2]*ie2+kd_om[2]*dd2;
        tp0=clampf(tp0,-tpwm_max[0],tpwm_max[0]);
        tp1=clampf(tp1,-tpwm_max[1],tpwm_max[1]);
        tp2=clampf(tp2,-tpwm_max[2],tpwm_max[2]);
        if(!(cth>0.f)){tp0=tp1=tp2=0.f;}
        float fpwm=(cth/4.f)/THRUST_MAX*PWM_MAX;
        float tpp0=tp0*0.5f, tpp1=tp1*0.5f, tpp2=tp2; // xy /2
        float pwms[4], mf[4];
        for(int m=0;m<4;m++){
            float v=fpwm + tpp0*M[0][m]+tpp1*M[1][m]+tpp2*M[2][m];
            pwms[m]=clampf(v,PWM_MIN,PWM_MAX);
            mf[m]=pwms[m]/PWM_MAX*THRUST_MAX;
        }
        // torque_des = (M @ mf)*[L,L,t2t] ; force = sum mf
        float td0=(M[0][0]*mf[0]+M[0][1]*mf[1]+M[0][2]*mf[2]+M[0][3]*mf[3])*L_ARM;
        float td1=(M[1][0]*mf[0]+M[1][1]*mf[1]+M[1][2]*mf[2]+M[1][3]*mf[3])*L_ARM;
        float td2=(M[2][0]*mf[0]+M[2][1]*mf[1]+M[2][2]*mf[2]+M[2][3]*mf[3])*T2TQ;
        float fdes=mf[0]+mf[1]+mf[2]+mf[3];

        // ---------- force_torque2rotor_vel ----------
        float tfi0=td0/L_ARM, tfi1=td1/L_ARM, tfi2=td2/T2TQ;
        float cmdrv[4];
        for(int m=0;m<4;m++){
            float tf=tfi0*M[0][m]+tfi1*M[1][m]+tfi2*M[2][m];
            float mforce=(tf+fdes)/4.f;
            mforce=clampf(mforce,THRUST_MIN,THRUST_MAX);
            // motor_force2rotor_vel: (-b + sqrt(b^2 -4c(a-mf)))/(2c)
            cmdrv[m]=(-B_T+sqrtf(B_T*B_T-4.f*C_T*(A_T-mforce)))/(2.f*C_T);
        }

        // ---------- first_principles dynamics (rotor dynamics ON) ----------
        float rv[4]={r0,r1,r2,r3}; float rvd[4];
        for(int m=0;m<4;m++){
            float d=cmdrv[m]-rv[m]; float d2=cmdrv[m]*cmdrv[m]-rv[m]*rv[m];
            rvd[m]=(cmdrv[m]>rv[m])?(RD0*d+RD1*d2):(RD2*d+RD3*d2);
        }
        float fm[4], tm[4];
        for(int m=0;m<4;m++){ fm[m]=A_T+B_T*rv[m]+C_T*rv[m]*rv[m]; tm[m]=A_Q+B_Q*rv[m]+C_Q*rv[m]*rv[m]; }
        float Ftot=fm[0]+fm[1]+fm[2]+fm[3];
        // REUSE: Ra is already quat->matrix for this (normalized) quaternion. No second conversion.
        #define Rbw Ra
        // f_world = Rbw @ [0,0,Ftot]
        float fwx=Rbw[0][2]*Ftot, fwy=Rbw[1][2]*Ftot, fwz=Rbw[2][2]*Ftot;
        // drag: v_body = Rbw^T @ vel ; f_drag_body = D @ v_body ; f_drag_world = Rbw @ f_drag_body
        float vbx=Rbw[0][0]*vx+Rbw[1][0]*vy+Rbw[2][0]*vz;
        float vby=Rbw[0][1]*vx+Rbw[1][1]*vy+Rbw[2][1]*vz;
        float vbz=Rbw[0][2]*vx+Rbw[1][2]*vy+Rbw[2][2]*vz;
        float dbx=DRAGx*vbx, dby=DRAGy*vby, dbz=DRAGz*vbz;
        float fdx=Rbw[0][0]*dbx+Rbw[0][1]*dby+Rbw[0][2]*dbz;
        float fdy=Rbw[1][0]*dbx+Rbw[1][1]*dby+Rbw[1][2]*dbz;
        float fdz=Rbw[2][0]*dbx+Rbw[2][1]*dby+Rbw[2][2]*dbz;
        // torques
        float tt0=(M[0][0]*fm[0]+M[0][1]*fm[1]+M[0][2]*fm[2]+M[0][3]*fm[3])*L_ARM;
        float tt1=(M[1][0]*fm[0]+M[1][1]*fm[1]+M[1][2]*fm[2]+M[1][3]*fm[3])*L_ARM;
        float tdz=(M[2][0]*tm[0]+M[2][1]*tm[1]+M[2][2]*tm[2]+M[2][3]*tm[3]); // *1
        // gyroscopic / inertia, mz = M[2]
        float s_rv=0,s_rvd=0;
        for(int m=0;m<4;m++){ s_rv+=M[2][m]*rv[m]*RPM2RAD; s_rvd+=M[2][m]*rvd[m]*RPM2RAD; }
        float ti0=PROP_I*(-wy*s_rv), ti1=PROP_I*(-wx*s_rv), ti2=PROP_I*(s_rvd);
        float tx=tt0+ti0, ty=tt1+ti1, tz=tdz+ti2;
        // forces sum
        float Fx=fwx+fdx, Fy=fwy+fdy, Fz=fwz+fdz+GZ*MASS;
        float ax=Fx/MASS, ay=Fy/MASS, az=Fz/MASS;
        // torque -= w x (J w)
        float Jwx=Jx*wx, Jwy=Jy*wy, Jwz=Jz*wz;
        float cx=wy*Jwz-wz*Jwy, cy=wz*Jwx-wx*Jwz, cz=wx*Jwy-wy*Jwx;
        tx-=cx; ty-=cy; tz-=cz;
        float awx=Jix*tx, awy=Jiy*ty, awz=Jiz*tz;

        // ---------- euler integrate ----------
        float nla0=wx,nla1=wy,nla2=wz; // last_ang_vel = current ang_vel (updated at control)
        px+=vx*dt; py+=vy*dt; pz+=vz*dt;
        float dqx,dqy,dqz,dqw;
        rotvec2quat(wx*dt,wy*dt,wz*dt,&dqx,&dqy,&dqz,&dqw);
        float nqx,nqy,nqz,nqw; quat_mul(qx,qy,qz,qw,dqx,dqy,dqz,dqw,&nqx,&nqy,&nqz,&nqw);
        qx=nqx;qy=nqy;qz=nqz;qw=nqw;
        vx+=ax*dt; vy+=ay*dt; vz+=az*dt;
        wx+=awx*dt; wy+=awy*dt; wz+=awz*dt;
        r0+=rvd[0]*dt; r1+=rvd[1]*dt; r2+=rvd[2]*dt; r3+=rvd[3]*dt;
        la0=nla0; la1=nla1; la2=nla2;
        // ---------- clip_floor_pos (floor at z=-0.001, zero velocity) ----------
        if(pz < -0.001f){ pz=-0.001f; vx=0.f; vy=0.f; vz=0.f; }
    }
    s[0]=px;s[1]=py;s[2]=pz; s[3]=qx;s[4]=qy;s[5]=qz;s[6]=qw;
    s[7]=vx;s[8]=vy;s[9]=vz; s[10]=wx;s[11]=wy;s[12]=wz;
    s[13]=r0;s[14]=r1;s[15]=r2;s[16]=r3; s[17]=ie0;s[18]=ie1;s[19]=ie2;
    s[20]=la0;s[21]=la1;s[22]=la2;
}

static float* readbin(const char* path,size_t n){
    FILE* f=fopen(path,"rb"); if(!f){fprintf(stderr,"open %s failed\n",path);exit(1);}
    float* b=(float*)malloc(n*4); if(fread(b,4,n,f)!=n){fprintf(stderr,"read %s short\n",path);exit(1);} fclose(f); return b;
}

int main(int argc,char**argv){
    int W = argc>1?atoi(argv[1]):8192;
    int K = argc>2?atoi(argv[2]):200;
    const char* pre = argc>3?argv[3]:"/tmp/oracle";
    int mode = argc>4?atoi(argv[4]):0; // 0=validate,1=benchmark
    char p[512];
    snprintf(p,512,"%s_cmd.bin",pre); float* cmd=readbin(p,(size_t)W*4);
    snprintf(p,512,"%s_init.bin",pre); float* init=readbin(p,(size_t)W*23);
    float *dS,*dC; cudaMalloc(&dS,(size_t)W*23*4); cudaMalloc(&dC,(size_t)W*4*4);
    cudaMemcpy(dS,init,(size_t)W*23*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dC,cmd,(size_t)W*4*4,cudaMemcpyHostToDevice);
    int TB=256, GR=(W+TB-1)/TB;
    if(mode==0){
        mega<<<GR,TB>>>(dS,dC,W,K);
        cudaDeviceSynchronize();
        cudaError_t e=cudaGetLastError(); if(e){fprintf(stderr,"kernel err %s\n",cudaGetErrorString(e));return 1;}
        float* out=(float*)malloc((size_t)W*23*4);
        cudaMemcpy(out,dS,(size_t)W*23*4,cudaMemcpyDeviceToHost);
        snprintf(p,512,"%s_ref.bin",pre); float* ref=readbin(p,(size_t)W*23);
        // compare
        const char* names[23]={"px","py","pz","qx","qy","qz","qw","vx","vy","vz","wx","wy","wz","r0","r1","r2","r3","ie0","ie1","ie2","la0","la1","la2"};
        double fmaxabs[23]={0}; long worlds_bad=0;
        for(int w=0;w<W;w++){
            int bad=0;
            for(int c=0;c<23;c++){
                double a=out[(size_t)w*23+c],b=ref[(size_t)w*23+c];
                double ae=fabs(a-b); if(ae>fmaxabs[c])fmaxabs[c]=ae;
                // "bad" = significant relative drift on a non-tiny quantity
                if(ae>1e-3 && ae>1e-3*fabs(b)) bad=1;
            }
            worlds_bad+=bad;
        }
        printf("VALIDATE W=%d K=%d  worlds_with_drift(>1e-3rel&abs)=%ld/%d (%.2f%%)\n",
               W,K,worlds_bad,W,100.0*worlds_bad/W);
        printf("per-field max_abs_err:\n");
        for(int c=0;c<23;c++) printf("  %-4s %.3e%s",names[c],fmaxabs[c],(c%6==5)?"\n":"");
        printf("\n");
        printf("CUDA  w0: vel=[%.6f %.6f %.6f] rv=[%.3f %.3f %.3f %.3f]\n",out[7],out[8],out[9],out[13],out[14],out[15],out[16]);
        printf("JAX   w0: vel=[%.6f %.6f %.6f] rv=[%.3f %.3f %.3f %.3f]\n",ref[7],ref[8],ref[9],ref[13],ref[14],ref[15],ref[16]);
        printf("CUDA  w0: pos=[%.6f %.6f %.6f]\n",out[0],out[1],out[2]);
        printf("JAX   w0: pos=[%.6f %.6f %.6f]\n",ref[0],ref[1],ref[2]);
    } else {
        // benchmark: time K-step rollout
        cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
        mega<<<GR,TB>>>(dS,dC,W,K); cudaDeviceSynchronize(); // warm
        cudaMemcpy(dS,init,(size_t)W*23*4,cudaMemcpyHostToDevice);
        int reps=5; cudaEventRecord(a);
        for(int r=0;r<reps;r++) mega<<<GR,TB>>>(dS,dC,W,K);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms=0; cudaEventElapsedTime(&ms,a,b);
        double per_rollout=ms/reps/1000.0; double per_step=per_rollout/K;
        double sps=(double)W/per_step;
        printf("BENCH W=%8d K=%d  per_step=%.3e s  steps/s=%.3e\n",W,K,per_step,sps);
    }
    return 0;
}
