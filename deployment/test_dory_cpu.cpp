#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

static void check(bool ok, const char * reason) {
    if (!ok) { std::fprintf(stderr, "%s\n", reason); std::exit(1); }
}

static void test(int sk, int sv, int hk, int h, int nt, int ns, int m, int threads) {
    ggml_context * ctx = ggml_init({64u*1024u*1024u, nullptr, false});
    check(ctx != nullptr, "context allocation failed");
    auto make = [&](int a, int b, int c, int d) { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a,b,c,d); };
    auto at = [](ggml_tensor * x, int i, int j, int t, int s) -> float & {
        return *(float *)((char *)x->data+i*x->nb[0]+j*x->nb[1]+t*x->nb[2]+s*x->nb[3]);
    };
    auto * q = make(sk,hk,nt,ns), * k = make(sk,hk,nt*m,ns), * v = make(sv,h,nt*m,ns);
    auto * g = make(1,h,nt,ns), * b = make(1,h,nt*m,ns), * state = make(sk,sv,h,ns);
    auto * qr = make(sk,h,nt*m,ns), * kr = make(sk,h,nt*m,ns), * gr = make(1,h,nt*m,ns);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-0.15f,0.15f);
    for (auto * x : {q,k,v,g,b,state}) {
        float * p = (float *)x->data;
        for (int64_t i=0; i<ggml_nelements(x); ++i) p[i] = random(rng);
    }
    for (int s=0; s<ns; ++s) for (int t=0; t<nt; ++t) for (int u=0; u<m; ++u)
        for (int j=0; j<h; ++j) {
            at(gr,0,j,t*m+u,s) = u==0 ? at(g,0,j,t,s) : 0.f;
            for (int i=0; i<sk; ++i) {
                at(qr,i,j,t*m+u,s) = at(q,i,j/(h/hk),t,s);
                at(kr,i,j,t*m+u,s) = at(k,i,j/(h/hk),t*m+u,s);
            }
        }
    auto * baseline = ggml_gated_delta_net_ext(ctx,qr,kr,v,gr,b,state,nullptr,nullptr,nullptr,nullptr,false);
    auto * compact = ggml_gated_delta_net_gdp_cpu(ctx,q,k,v,g,b,state,m,false);
    auto * fused = ggml_gated_delta_net_gdp_cpu(ctx,q,k,v,g,b,state,m,true);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,baseline);
    ggml_build_forward_expand(graph,compact);
    ggml_build_forward_expand(graph,fused);
    check(ggml_graph_compute_with_ctx(ctx,graph,threads)==GGML_STATUS_SUCCESS,"graph compute failed");
    const float * base=(float *)baseline->data;
    const size_t stride=sv*h;
    const size_t state_elems=(size_t)sk*sv*h*ns;
    for (auto * opt : {compact,fused}) {
        const float * result=(float *)opt->data;
        check(ggml_nelements(opt)==(int64_t)(stride*nt*ns+state_elems),"incorrect compact shape");
        for (int s=0;s<ns;++s) for(int t=0;t<nt;++t)
            check(!std::memcmp(base+(s*nt*m+t*m+m-1)*stride,result+(s*nt+t)*stride,stride*sizeof(float)),
                  "readout differs bitwise");
        check(!std::memcmp(base+stride*nt*m*ns,result+stride*nt*ns,state_elems*sizeof(float)),
              "recurrent state differs bitwise");
    }
    std::printf("PASS sk=%d sv=%d heads=%d/%d tokens=%d seqs=%d steps=%d threads=%d packed=%zu -> %zu bytes\n",
                sk,sv,hk,h,nt,ns,m,threads,ggml_nbytes(baseline),ggml_nbytes(compact));
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();
    for (int threads : {1,8}) {
        test(64,32,2,6,1,1,3,threads);
        test(128,64,4,8,17,2,3,threads);
        test(64,48,2,4,32,1,3,threads);
        test(32,16,2,2,7,1,1,threads);
        test(17,19,1,3,5,2,2,threads);
    }
    std::puts("All compact/fused GDP comparisons passed bitwise.");
}
