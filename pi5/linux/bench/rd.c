// Read bandwidth: N threads stream NEON loads over a 1 GiB buffer, either contiguous quarters
// (like /bench "read 4 cores") or interleaved blocks of B bytes. Best of 5 runs.
#include <arm_neon.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static size_t SZ = 1ul << 30, BLK; static int NT; static unsigned char *buf;
static pthread_barrier_t bar; static volatile unsigned sink;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void rd(const unsigned char *p, size_t n){uint8x16_t a=vdupq_n_u8(0);
  for(size_t i=0;i<n;i+=64){a=veorq_u8(a,vld1q_u8(p+i));a=veorq_u8(a,vld1q_u8(p+i+16));
    a=veorq_u8(a,vld1q_u8(p+i+32));a=veorq_u8(a,vld1q_u8(p+i+48));} sink+=vgetq_lane_u8(a,0);}
static void *w(void *arg){long c=(long)arg; pthread_barrier_wait(&bar);
  if(!BLK){size_t q=SZ/NT; rd(buf+c*q,q);} else for(size_t o=c*BLK;o<SZ;o+=NT*BLK) rd(buf+o,BLK);
  pthread_barrier_wait(&bar); return 0;}
int main(int ac,char**av){NT=atoi(av[1]);BLK=ac>2?strtoul(av[2],0,0):0;
  buf=aligned_alloc(1<<21,SZ);memset(buf,1,SZ);double best=0;
  for(int r=0;r<5;r++){pthread_t t[8];pthread_barrier_init(&bar,0,NT+1);
    for(long c=0;c<NT;c++)pthread_create(&t[c],0,w,(void*)c);
    pthread_barrier_wait(&bar);double t0=now();pthread_barrier_wait(&bar);double dt=now()-t0;
    for(int c=0;c<NT;c++)pthread_join(t[c],0);pthread_barrier_destroy(&bar);
    double g=SZ/dt/1e9;if(g>best)best=g;}
  printf("threads %d block %-7zu %.2f GB/s\n",NT,BLK,best);return 0;}
