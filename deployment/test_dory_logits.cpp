#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool ok, const char *reason) {
    if (!ok) { std::fprintf(stderr, "%s\n", reason); std::exit(1); }
}

static std::vector<std::vector<float>> run(llama_model *model, int mode, int threads) {
    const char flag[] = {char('0'+mode), '\0'};
    require(setenv("FINEDGE_GDP_CPU",flag,1)==0,"setenv failed");
    auto cp=llama_context_default_params();
    cp.n_ctx=4096; cp.n_batch=512; cp.n_ubatch=512; cp.n_seq_max=1;
    cp.n_threads=threads; cp.n_threads_batch=threads;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx!=nullptr,"context failed");
    const auto *vocab=llama_model_get_vocab(model);
    const int n_vocab=llama_vocab_n_tokens(vocab);
    const char prompt[]="Explain the difference between operating income and net income. "
        "A firm has revenue of $120 million and operating expenses of $90 million. "
        "Calculate its operating margin and explain what that figure means.";
    std::vector<llama_token> tokens(512);
    int count=llama_tokenize(vocab,prompt,sizeof(prompt)-1,tokens.data(),tokens.size(),true,false);
    require(count>1 && count<=512,"tokenization failed");
    require(llama_decode(ctx,llama_batch_get_one(tokens.data(),count))==0,"prefill failed");
    std::vector<std::vector<float>> logits;
    for(int i=0;i<17;++i) {
        llama_synchronize(ctx);
        const float *r=llama_get_logits_ith(ctx,-1);
        require(r!=nullptr,"missing logits");
        logits.emplace_back(r,r+n_vocab);
        if(i==16) break;
        llama_token next=std::max_element(r,r+n_vocab)-r;
        require(llama_decode(ctx,llama_batch_get_one(&next,1))==0,"decode failed");
    }
    llama_free(ctx);
    return logits;
}

int main(int argc,char **argv) {
    require(argc>=2 && argc<=3,"Usage: test_dory_logits MODEL.gguf [threads]");
    const int threads=argc==3?std::atoi(argv[2]):8;
    require(threads>0,"invalid threads");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0; mp.use_extra_bufts=false;
    llama_model_kv_override kv[2]={};
    kv[0].tag=LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(kv[0].key,"dory2.num_loops"); kv[0].val_i64=2;
    mp.kv_overrides=kv;
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model!=nullptr,"model load failed");
    const auto base=run(model,0,threads);
    for(int mode : {1,2}) {
        const auto opt=run(model,mode,threads);
        require(base.size()==opt.size(),"logit count differs");
        for(size_t i=0;i<base.size();++i) {
            if(base[i].size()!=opt[i].size() ||
                std::memcmp(base[i].data(),opt[i].data(),base[i].size()*sizeof(float))) {
                std::fprintf(stderr,"FAIL mode %d at step %zu: full-vocabulary logits differ\n",mode,i);
                return 1;
            }
        }
        std::printf("PASS mode %d: prefill + 16 decode steps, all vocabulary logits bitwise equal\n",mode);
    }
    llama_model_free(model);
    llama_backend_free();
}
