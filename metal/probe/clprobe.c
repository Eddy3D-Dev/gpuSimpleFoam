#include <OpenCL/opencl.h>
#include <stdio.h>
int main(){cl_platform_id p;cl_device_id d[8];cl_uint n=0;char b[4096];cl_device_fp_config f=0;cl_ulong m=0,a=0;
clGetPlatformIDs(1,&p,NULL);clGetDeviceIDs(p,CL_DEVICE_TYPE_ALL,8,d,&n);
for(cl_uint i=0;i<n;i++){clGetDeviceInfo(d[i],CL_DEVICE_NAME,sizeof b,b,NULL);printf("device: %s\n",b);
clGetDeviceInfo(d[i],CL_DEVICE_VERSION,sizeof b,b,NULL);printf(" version: %s\n",b);
clGetDeviceInfo(d[i],CL_DEVICE_DOUBLE_FP_CONFIG,sizeof f,&f,NULL);printf(" double_fp_config: %llu\n",(unsigned long long)f);
clGetDeviceInfo(d[i],CL_DEVICE_GLOBAL_MEM_SIZE,sizeof m,&m,NULL);clGetDeviceInfo(d[i],CL_DEVICE_MAX_MEM_ALLOC_SIZE,sizeof a,&a,NULL);printf(" global_mem: %llu MB, max_alloc: %llu MB\n",m>>20,a>>20);
clGetDeviceInfo(d[i],CL_DEVICE_EXTENSIONS,sizeof b,b,NULL);printf(" ext: %s\n",b);}return 0;}
