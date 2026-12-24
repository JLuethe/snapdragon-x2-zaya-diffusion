// One Q, K or V projection. Original flat GGUF rows, FP32 input and output.
// Eight tokens share each dequantized row. No DDR activation or product temporary.
#include "hvx-quant.h"
#include "work-queue.h"

enum { Z_WIDTH=2048, Z_BATCH=8, Z_WORK=92160 };

static inline void zaya_grid(float * x) {
    const HVX_Vector bias=hvx_vec_splat_f32(12582912.f);
    for (int i=0;i<Z_WIDTH;i+=256) {
        HVX_Vector * v=(HVX_Vector *)(x+i);
        HVX_Vector peak=Q6_V_vzero();
        for (int j=0;j<8;++j) {
            HVX_Vector mag=Q6_V_vand_VV(v[j],Q6_V_vsplat_R(0x7fffffff));
            peak=Q6_Vsf_vmax_VsfVsf(peak,mag);
        }
        peak=hvx_vec_reduce_max_f32(peak);
        float m;
        memcpy(&m,&peak,sizeof m);
        if (m==0) continue;
        const float factor=127.f/m;
        const HVX_Vector inv=hvx_vec_splat_f32(factor);
        const HVX_Vector step=hvx_vec_splat_f32(1.f/factor);
        for (int j=0;j<8;++j) {
            const HVX_Vector units=Q6_Vsf_vmpy_VsfVsf(v[j],inv);
            const HVX_Vector code=Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vadd_VsfVsf(units,bias),bias);
            v[j]=Q6_Vsf_vmpy_VsfVsf(code,step);
        }
    }
}

static inline float zaya_dot(const HVX_Vector * restrict w,const HVX_Vector * restrict x) {
    HVX_Vector sums[8];
    for (int i=0;i<8;++i) {
        const int a=i*8;
#define ZPAIR(j) Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(w[a+j],x[a+j]), Q6_Vsf_vmpy_VsfVsf(w[a+j+1],x[a+j+1]))
        sums[i]=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(ZPAIR(0),ZPAIR(2)),
                                    Q6_Vsf_vadd_VsfVsf(ZPAIR(4),ZPAIR(6)));
#undef ZPAIR
    }
    for (int n=4;n;n/=2)
        for (int j=0;j<n;++j) sums[j]=Q6_Vsf_vadd_VsfVsf(sums[2*j],sums[2*j+1]);
    HVX_Vector total=sums[0];
    for (int b=64;b>=4;b/=2) total=Q6_Vsf_vadd_VsfVsf(total,Q6_V_vror_VR(total,b));
    float result;
    memcpy(&result,&total,sizeof result);
    return result;
}

static void zaya_worker(const htp_thread_t * th,unsigned nth,unsigned ith,void * opaque) {
    (void)th;
    struct htp_ops_context * o=opaque;
    const struct htp_tensor * w=o->src[0], * x=o->src[1], * y=o->dst;
    uint8_t * base=(uint8_t *)o->ctx->vtcm_base+ith*Z_WORK;
    float * grid=(float *)base;
    float * decoded=(float *)(base+65536);
    uint8_t * raw=base+73728; // 8 x 1680 bytes plus padding for unaligned HVX reads
    float * out=(float *)(base+88064);
    const unsigned count=w->ne[1]/nth, start=ith*count;
    for (unsigned t=0;t<x->ne[1];t+=Z_BATCH) {
        const unsigned n=MIN(Z_BATCH,x->ne[1]-t);
        dma_sync_read(o->ctx->dma[ith],grid,x->data+t*x->nb[1],8192*n);
        for (unsigned j=0;j<n;++j) zaya_grid(grid+j*Z_WIDTH);
        for (unsigned i=0;i<count;i+=8) {
            dma_sync_read(o->ctx->dma[ith],raw,w->data+(start+i)*w->nb[1],8*w->nb[1]);
            for (unsigned r=0;r<8;++r) {
                const uint8_t * row=raw+r*w->nb[1];
                if (w->type==HTP_TYPE_Q4_K) hvx_dequantize_row_flat_q4_k_f32(decoded,row,Z_WIDTH);
                else hvx_dequantize_row_flat_q6_k_f32(decoded,row,Z_WIDTH);
                for (unsigned j=0;j<n;++j)
                    out[j*count+i+r]=zaya_dot((HVX_Vector *)decoded,(HVX_Vector *)(grid+j*Z_WIDTH));
            }
        }
        for (unsigned j=0;j<n;++j)
            dma_sync_write(o->ctx->dma[ith],y->data+(t+j)*y->nb[1]+start*4,out+j*count,count*4);
    }
}

static int zaya_project(struct htp_ops_context * o) {
    const struct htp_tensor * w=o->src[0], * x=o->src[1], * y=o->dst;
    if (!w || !x || !y || o->op!=HTP_OP_MUL_MAT || (w->flags & HTP_TENSOR_TILED) ||
        (w->type!=HTP_TYPE_Q4_K && w->type!=HTP_TYPE_Q6_K) ||
        w->nb[1]!=(w->type==HTP_TYPE_Q4_K?1152:1680) || w->ne[0]!=Z_WIDTH ||
        (w->ne[1]!=1024 && w->ne[1]!=256) || w->ne[2]!=1 || w->ne[3]!=1 ||
        x->ne[0]!=Z_WIDTH || x->type!=HTP_TYPE_F32 || x->nb[0]!=4 || x->nb[1]!=8192 ||
        x->ne[2]!=1 || x->ne[3]!=1 || x->ne[1]==0 || x->ne[1]>128 ||
        y->ne[0]!=w->ne[1] || y->ne[1]!=x->ne[1] || y->type!=HTP_TYPE_F32 ||
        y->nb[0]!=4 || y->nb[1]!=4*w->ne[1] || y->ne[2]!=1 || y->ne[3]!=1 ||
        w->size<w->nb[1]*w->ne[1] || x->size<x->nb[1]*x->ne[1] || y->size<y->nb[1]*y->ne[1] ||
        !htp_ops_context_set_n_hvx(o,8)) return HTP_STATUS_INVAL_PARAMS;
    if (o->ctx->vtcm_size<8*Z_WORK) return HTP_STATUS_VTCM_TOO_SMALL;
    work_queue_run(o->ctx->hvx_queue,zaya_worker,o,8);
    return HTP_STATUS_OK;
}
