#!/usr/bin/env bash
set -euo pipefail

: "${VAST_API_KEY:?Ustaw zmienną VAST_API_KEY}"

echo "[1/4] sprawdzenie konta"
vastai show user

echo "[2/4] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[3/4] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image nvidia/cuda:12.4.1-devel-ubuntu22.04 --disk 25 --label rag-notebook-3-cuda-basic --onstart-cmd 'bash -lc '"'"'set -u
mkdir -p /workspace
apt-get update >/workspace/apt.log 2>&1 || true
apt-get install -y --no-install-recommends g++ >/workspace/apt_install.log 2>&1 || true
cat >/workspace/v.cu <<'"'"'"'"'"'"'"'"'CU'"'"'"'"'"'"'"'"'
#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(float*x){x[0]+=2.5f;}
int main(){int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||n<1)return 2;cudaDeviceProp p{};if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return 3;float h=1.25f,*d=nullptr;if(cudaMalloc(&d,sizeof(float))!=cudaSuccess)return 4;if(cudaMemcpy(d,&h,sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess)return 5;k<<<1,1>>>(d);if(cudaDeviceSynchronize()!=cudaSuccess)return 6;if(cudaMemcpy(&h,d,sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess)return 7;cudaFree(d);int ok=(h>3.749f&&h<3.751f)?1:0;std::printf("DEVICE_COUNT=%d\nVECTOR_ADD_OK=%d\n",n,ok);return ok?0:8;}
CU
C=0
nvcc -O2 -o /workspace/vadd /workspace/v.cu >/workspace/compile.log 2>&1 || C=$?
printf '"'"'"'"'"'"'"'"'%s\n'"'"'"'"'"'"'"'"' "$C" >/workspace/compile.rc
R=0
if [ "$C" -eq 0 ]; then /workspace/vadd >/workspace/cuda.out 2>/workspace/cuda.err || R=$?; else echo compile_failed >/workspace/cuda.err; R=90; fi
printf '"'"'"'"'"'"'"'"'%s\n'"'"'"'"'"'"'"'"' "$R" >/workspace/run.rc
nvidia-smi -L >/workspace/smi.txt 2>/workspace/smi.err || true
D=$(grep '"'"'"'"'"'"'"'"'^DEVICE_COUNT='"'"'"'"'"'"'"'"' /workspace/cuda.out 2>/dev/null | head -1 | cut -d= -f2- | tr -dc '"'"'"'"'"'"'"'"'0-9'"'"'"'"'"'"'"'"' || true)
V=$(grep '"'"'"'"'"'"'"'"'^VECTOR_ADD_OK='"'"'"'"'"'"'"'"' /workspace/cuda.out 2>/dev/null | head -1 | cut -d= -f2- | tr -dc '"'"'"'"'"'"'"'"'0-9'"'"'"'"'"'"'"'"' || true)
[ -n "$D" ] || D=null
CO=false; [ "$C" -eq 0 ] && CO=true
RO=false; [ "$R" -eq 0 ] && RO=true
VO=false; [ "$V" = 1 ] && VO=true
SO=false; [ -s /workspace/smi.txt ] && SO=true
OK=false; [ "$CO" = true ] && [ "$RO" = true ] && [ "$VO" = true ] && [ "$SO" = true ] && OK=true
printf '"'"'"'"'"'"'"'"'{"test":"cuda-vector-add","ok":%s,"token":"CUDA_GPU_OK_7a799112eec6","instance_label":"rag-notebook-3-cuda-basic","container_image":"nvidia/cuda:12.4.1-devel-ubuntu22.04","compile_ok":%s,"compile_rc":%s,"run_ok":%s,"run_rc":%s,"vector_add_ok":%s,"nvidia_smi_ok":%s,"device_count":%s}\n'"'"'"'"'"'"'"'"' "$OK" "$CO" "$C" "$RO" "$R" "$VO" "$SO" "$D" > /workspace/gpu_probe_result.json
ST=ERROR; [ "$OK" = true ] && ST=OK; printf '"'"'"'"'"'"'"'"'%s\n'"'"'"'"'"'"'"'"' "$ST" > /workspace/gpu_probe_status.txt
sync'"'"'' --ssh --direct --raw

echo "[4/4] zniszczenie instancji po teście"
echo vastai destroy instance INSTANCE_ID --raw
