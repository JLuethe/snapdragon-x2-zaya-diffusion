// ZAYA layer-zero width. Reduce 64 vectors as a balanced tree instead of
// serially accumulating the 64 products in each lane. Keep partial sums qf32.
if (num_elems == 2048 && VLEN_FP32 == 32) {
    const HVX_Vector * rows = (const HVX_Vector *) src;
    HVX_Vector groups[8];
    for (int group = 0; group < 8; ++group) {
        const HVX_Vector * p = rows + group*8;
        const HVX_Vector a = Q6_Vqf32_vadd_VsfVsf(p[0],p[1]);
        const HVX_Vector b = Q6_Vqf32_vadd_VsfVsf(p[2],p[3]);
        const HVX_Vector c = Q6_Vqf32_vadd_VsfVsf(p[4],p[5]);
        const HVX_Vector d = Q6_Vqf32_vadd_VsfVsf(p[6],p[7]);
        groups[group] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(a,b),Q6_Vqf32_vadd_Vqf32Vqf32(c,d));
    }
    for (int n = 4; n; n /= 2) {
        for (int j = 0; j < n; ++j) {
            groups[j] = Q6_Vqf32_vadd_Vqf32Vqf32(groups[2*j],groups[2*j+1]);
        }
    }
    return Q6_Vsf_equals_Vqf32(hvx_vec_reduce_sum_qf32(groups[0]));
}
