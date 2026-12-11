/* Spacing simulation with a three-trace cascade memory (Figure 3b, c).
   One association is shown in four 10-step presentations separated by a gap, then tested
   RI steps after the last presentation. Traces forget with time constants 300, 3000 and
   30000 steps; trace i learns from the error left by traces 1..i. The FitzHugh-Nagumo
   trigger is driven by retrieval failure, s = 3(1 - m).
   Usage: multiscale_memory GAP RI MODE SEED I0 g a b phi speed nsub vth lam_b cap [LAMFIX]
   MODE: 0 no resource, 1 circuit with its resource (recovery 100 steps), 2 plus slow
   resources on the slower traces (recovery 300, 3000), 3 events at fixed rate LAMFIX.
   Prints: retention at test, number of plasticity events. */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s_;
static double ur(void){ s_ ^= s_<<13; s_ ^= s_>>7; s_ ^= s_<<17; return (s_>>11)*(1.0/9007199254740992.0); }
static int pois(double lam){ if(lam<=0) return 0; double L=exp(-lam), p=1; int k=0; do{k++; p*=ur();}while(p>L); return k-1; }
/* args: gap RI mode seed ; mode 0=none 1=fast_only 2=multi */
int main(int argc,char**argv){
  double gap=atof(argv[1]); double RI=atof(argv[2]); int mode=atoi(argv[3]); s_=88172645463325252ULL ^ (uint64_t)(atoi(argv[4])*2654435761ULL+1);
  for(int i=0;i<20;i++) ur();
  const int K=3; double tm[3]={300,3000,30000}, eta[3]={0.30,0.10,0.04};
  double tr[3]={100,300,3000}, kap[3]={0.04,0.03,0.03};
  double I0=atof(argv[5]), g=atof(argv[6]), a=atof(argv[7]), b=atof(argv[8]), phi=atof(argv[9]), speed=atof(argv[10]);
  int nsub=atoi(argv[11]); double vth=atof(argv[12]), lamb=atof(argv[13]); int cap=atoi(argv[14]); double kd=3.0; double lamfix = argc>15? atof(argv[15]):0; long nev=0;
  int npres=4, plen=10; long st[4]; for(int k=0;k<npres;k++) st[k]=(long)(k*(plen+gap));
  long tend=st[npres-1]+plen; long T=tend+(long)RI;
  double m[3]={0,0,0}, r[3]={1,1,1}, v=-1.2,u=-0.62, dt=1.0/nsub;
  for(long t=0;t<=T;t++){
    int on=0; for(int k=0;k<npres;k++) if(t>=st[k] && t<st[k]+plen) on=1;
    double M=m[0]+m[1]+m[2]; if(M>1)M=1;
    double s= on? kd*(1-M):0;
    double a1 = (mode==1||mode==2)? r[0]:1.0;
    double I=I0+g*a1*s, sf=0;
    for(int q=0;q<nsub;q++){ double dv=v-v*v*v/3-u+I, du=phi*(v+a-b*u); v+=speed*dt*dv; u+=speed*dt*du; if(v>vth) sf+=dt; }
    int n = on? pois(lamb*sf*a1):0; if(mode==3) n = on? pois(lamfix):0; if(n>cap) n=cap; nev+=n;
    for(int j=0;j<n;j++){ double cum=0; for(int i=0;i<K;i++){ cum+=m[i]; double e=1-(cum>1?1:cum); if(e<0)e=0;
        double gi = (i==0)?1.0:((mode==2)? r[i]:1.0); m[i]+=eta[i]*gi*e; }
      if(mode==2){ for(int i=1;i<K;i++) r[i]-=kap[i]*r[i]; } }
    if(mode==1||mode==2){ r[0]+= (1-r[0])/tr[0] - kap[0]*lamb*sf*r[0]; if(r[0]<0)r[0]=0; if(r[0]>1)r[0]=1; }
    if(mode==2){ for(int i=1;i<K;i++){ r[i]+=(1-r[i])/tr[i]; if(r[i]>1)r[i]=1; } }
    for(int i=0;i<K;i++) m[i]-=m[i]/tm[i];
  }
  double M=m[0]+m[1]+m[2]; if(M>1)M=1; printf("%.6f %ld\n",M,nev); return 0; }
