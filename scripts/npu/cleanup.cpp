// CPU only. Exercise the generated destructor with the backend already gone.
#include "ggml-backend.cpp"
#include "ggml-cpu.h"

int main() {
    ggml_backend_t cpu=ggml_backend_cpu_init();
    GGML_ASSERT(cpu);
    auto * sched=ggml_backend_sched_new(&cpu,nullptr,1,128,false,false);
    GGML_ASSERT(sched);
    sched->zaya_ctx=ggml_init({1u<<20,nullptr,true});
    GGML_ASSERT(sched->zaya_ctx);
    sched->zaya_table=ggml_new_tensor_2d(sched->zaya_ctx,GGML_TYPE_Q6_K,2048,16);
    sched->zaya_buf=ggml_backend_alloc_ctx_tensors(sched->zaya_ctx,cpu);
    GGML_ASSERT(sched->zaya_buf);
    ggml_backend_synchronize(cpu);
    ggml_backend_free(cpu);
    sched->backends[0]=nullptr;
    ggml_backend_sched_free(sched);
    puts("CPU scheduler cleanup passed without a live backend");
}
